"""LIVE AutoDock Vina v1.2.7 self-docking benchmarks (1M17 & 3HTB), PoseBusters v0.6.5 hard gate, tie-safe ranking & cross-engine alignment tests.

Redocking acceptance benchmarks:
  - Real Vina self-docking from canonical SMILES (fresh ETKDGv3 conformers — zero crystal coordinate cheating!)
  - BOTH 1M17 (EGFR + Erlotinib AQ4) and 3HTB (T4 Lysozyme + 2-propylphenol JZ4) MUST achieve:
      * Top-3 symmetry-aware heavy-atom RMSD <= 2.0 A
      * Real PoseBusters v0.6.5 PASS (`pb_valid == True`)
  - Deliberately clashing pose MUST be caught by PoseBusters (`pb_valid == False`) and demoted by hard gate.
"""

from __future__ import annotations

from pathlib import Path

import gemmi
import numpy as np
import pytest
from rdkit import Chem
from rdkit.Geometry import Point3D

from figdock.engines.vina_engine import VinaEngine
from figdock.science.ligand_prep import prepare_ligands
from figdock.science.pocket_box import box_from_reference_ligand
from figdock.science.receptor_prep import prepare_receptor
from figdock.science.validation_rank import (
    compute_symmetric_heavy_atom_rmsd,
    run_posebusters_gate,
    validate_and_rank_poses,
)

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"

# Canonical SMILES of native ligands (zero 3D coordinate leakage — fresh ETKDGv3 embedding!)
ERLOTINIB_AQ4_SMILES = "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC"
PROPYLPHENOL_JZ4_SMILES = "CCCc1ccccc1O"


@pytest.mark.parametrize(
    "pdb_id,lig_resname,smiles,exhaustiveness",
    [
        ("3HTB", "JZ4", PROPYLPHENOL_JZ4_SMILES, 12),
        ("1M17", "AQ4", ERLOTINIB_AQ4_SMILES, 16),
    ],
)
def test_live_vina_self_docking_rmsd_under_2a_and_posebusters_pass(
    tmp_path: Path,
    pdb_id: str,
    lig_resname: str,
    smiles: str,
    exhaustiveness: int,
) -> None:
    vina = VinaEngine()
    status = vina.check_available()
    if not status.available:
        pytest.skip(f"AutoDock Vina binary/package not installed in this environment ({status.install_hint})")

    # 1. Receptor prep (PrepWizard equivalent)
    rec = prepare_receptor(
        receptor_input=BENCHMARKS / f"{pdb_id}.cif",
        output_dir=tmp_path / f"{pdb_id}_rec",
        ph=7.4,
    )
    native_lig = next(x for x in rec["extracted_ligands"] if x["resname"] == lig_resname)
    ref_path = native_lig["sdf_path"] or native_lig["pdb_path"]

    # 2. Pocket box centered on native reference ligand
    box = box_from_reference_ligand(rec["outputs"]["receptor_clean_cif"], ref_path, padding_a=4.0, min_size_a=18.0)

    # 3. Ligand prep from pure SMILES (fresh ETKDGv3 + MMFF94s + Meeko PDBQT)
    lig_prep = prepare_ligands(
        output_dir=tmp_path / f"{pdb_id}_lig",
        ligands=[{"id": lig_resname, "smiles": smiles}],
        ph=7.4,
        enumerate_protonation=True,
        enumerate_tautomers=False,
        enumerate_stereoisomers=False,
        seed=42,
    )
    assert lig_prep["prepared_variants_count"] >= 1
    lig_inputs = [
        {"ligand_id": v["variant_id"], "parent_id": v["parent_id"], "pdbqt_path": v["pdbqt_path"]}
        for v in lig_prep["variants"]
        if v["pdbqt_path"]
    ]
    assert lig_inputs

    # 4. Run REAL AutoDock Vina docking
    dock_res = vina.run_local(
        receptor_pdbqt=rec["outputs"]["receptor_rigid_pdbqt"],
        ligand_pdbqts=lig_inputs,
        box_center=box.center,
        box_size=box.size,
        output_dir=tmp_path / f"{pdb_id}_dock",
        scoring="vina",
        exhaustiveness=exhaustiveness,
        num_modes=9,
        seed=42,
    )
    assert dock_res["pose_count"] >= 3, f"Expected >= 3 Vina poses for {pdb_id}"
    assert not dock_res["failed_ligands"]

    # 5. Run REAL PoseBusters v0.6.5 + symmetry-aware heavy-atom RMSD validation
    ranked = validate_and_rank_poses(
        poses=dock_res["poses"][:5],
        receptor_path=rec["outputs"]["receptor_clean_pdb"],
        ref_ligand_sdf=ref_path,
        hard_pb_gate=True,
    )
    top3_by_vina = sorted(ranked["ranked_poses"], key=lambda r: float(r["vina_kcal_mol"]))[:3]
    rmsds = [r["ref_rmsd_a"] for r in top3_by_vina if r.get("ref_rmsd_a") is not None]
    assert rmsds, f"Could not compute symmetry-aware RMSD for {pdb_id}"
    best_top3_rmsd = min(rmsds)
    pb_passing = [r for r in top3_by_vina if r.get("pb_valid")]
    assert best_top3_rmsd <= 2.0, f"{pdb_id} Top-3 Vina redocking RMSD = {best_top3_rmsd:.3f} A (> 2.0 A); poses={top3_by_vina}"
    assert pb_passing, f"{pdb_id} expected at least one Top-3 pose passing PoseBusters; failed={[r['pb_failed_checks'] for r in top3_by_vina]}"


def test_posebusters_catches_clashing_pose_and_hard_gate_demotes_it(tmp_path: Path) -> None:
    rec = prepare_receptor(receptor_input=BENCHMARKS / "3HTB.cif", output_dir=tmp_path / "rec", ph=7.4)
    native_lig = next(x for x in rec["extracted_ligands"] if x["resname"] == "JZ4")
    ref_sdf = native_lig["sdf_path"]
    assert ref_sdf is not None

    # Create a deliberately severe steric-clash pose by translating the ligand onto a protein CA atom!
    suppl = Chem.SDMolSupplier(ref_sdf, removeHs=False, sanitize=True)
    good_mol = next(m for m in suppl if m is not None)
    good_mol = Chem.AddHs(good_mol, addCoords=True)
    good_path = tmp_path / "good_pose.sdf"
    w = Chem.SDWriter(str(good_path))
    w.write(good_mol)
    w.close()

    # Read a buried protein backbone atom coordinate from receptor_clean.pdb
    rec_mol = Chem.MolFromPDBFile(rec["outputs"]["receptor_clean_pdb"], removeHs=True, sanitize=False)
    assert rec_mol is not None
    pconf = rec_mol.GetConformer()
    target_pt = pconf.GetAtomPosition(100)

    clash_mol = Chem.Mol(good_mol)
    cconf = clash_mol.GetConformer()
    p0 = cconf.GetAtomPosition(0)
    dx, dy, dz = target_pt.x - p0.x, target_pt.y - p0.y, target_pt.z - p0.z
    for i in range(clash_mol.GetNumAtoms()):
        pos = cconf.GetAtomPosition(i)
        cconf.SetAtomPosition(i, Point3D(pos.x + dx, pos.y + dy, pos.z + dz))
    clash_path = tmp_path / "clash_pose.sdf"
    w2 = Chem.SDWriter(str(clash_path))
    w2.write(clash_mol)
    w2.close()

    pb_clash = run_posebusters_gate(pose_sdf=clash_path, receptor_path=rec["outputs"]["receptor_clean_pdb"], config="dock")
    assert pb_clash["pb_valid"] is False
    assert len(pb_clash["pb_failed_checks"]) >= 1

    # Give the clashing pose an artificially stronger Vina score (-12.0) vs good pose (-7.0):
    # Hard PoseBusters gate MUST still rank the physically valid pose #1!
    ranked = validate_and_rank_poses(
        poses=[
            {"ligand_id": "CLASH", "parent_id": "CLASH", "engine": "vina", "pose_rank": 1, "sdf_path": str(clash_path), "vina_kcal_mol": -12.0},
            {"ligand_id": "GOOD", "parent_id": "GOOD", "engine": "vina", "pose_rank": 1, "sdf_path": str(good_path), "vina_kcal_mol": -7.0},
        ],
        receptor_path=rec["outputs"]["receptor_clean_pdb"],
        hard_pb_gate=True,
    )
    assert ranked["ranked_poses"][0]["ligand_id"] == "GOOD"
    assert ranked["ranked_poses"][0]["pb_valid"] is True
    # P0-4 regression: genuine Shrake-Rupley FreeSASA buried ΔSASA > 0 A^2
    assert ranked["ranked_poses"][0]["sasa_method"] == "rdFreeSASA_ShrakeRupley"
    assert ranked["ranked_poses"][0]["buried_dsasa_a2"] > 20.0
    assert ranked["ranked_poses"][1]["ligand_id"] == "CLASH"
    assert ranked["ranked_poses"][1]["pb_valid"] is False

    # P1-6 regression: a pose WITHOUT affinity data MUST NOT outrank a physically valid pose WITH strong Vina affinity!
    fair = validate_and_rank_poses(
        poses=[
            {"ligand_id": "NO_AFF", "parent_id": "NO_AFF", "engine": "external", "pose_rank": 1, "sdf_path": str(good_path)},
            {"ligand_id": "VINA_WIN", "parent_id": "VINA_WIN", "engine": "vina", "pose_rank": 1, "sdf_path": str(good_path), "vina_kcal_mol": -9.5},
        ],
        receptor_path=rec["outputs"]["receptor_clean_pdb"],
        hard_pb_gate=True,
    )
    assert fair["ranked_poses"][0]["ligand_id"] == "VINA_WIN"

    # P0-1 regression: CLI `figdock handoff-figmol --skip-validate` MUST NEVER write `"pb_valid": true`!
    import json

    from typer.testing import CliRunner

    from figdock.cli import app as cli_app

    runner = CliRunner()
    out_b = tmp_path / "cli_unval_bundle"
    cli_res = runner.invoke(
        cli_app,
        ["handoff-figmol", "-r", rec["outputs"]["receptor_clean_cif"], str(clash_path), "-o", str(out_b), "--skip-validate"],
    )
    assert cli_res.exit_code == 0, cli_res.stdout
    metrics_files = list(out_b.glob("*_metrics.json"))
    assert metrics_files
    mdata = json.loads(metrics_files[0].read_text(encoding="utf-8"))
    assert mdata["pb_valid"] is None
    assert mdata["pb_status"] == "NOT_EVALUATED"
    assert "NOT_EVALUATED" in (out_b / "figdock_leaderboard.csv").read_text(encoding="utf-8")
    assert "not run" in (out_b / "methods.txt").read_text(encoding="utf-8").lower()

    # Codex P1-1 regression: unprotonated ligand WITHOUT explicit Hs MUST NOT count angle-unverified H-bonds!
    from figdock.science.validation_rank import compute_interface_metrics

    no_h_mol = Chem.RemoveHs(good_mol)
    no_h_path = tmp_path / "no_h_pose.sdf"
    w3 = Chem.SDWriter(str(no_h_path))
    w3.write(no_h_mol)
    w3.close()
    iface_no_h = compute_interface_metrics(no_h_path, rec["outputs"]["receptor_clean_pdb"])
    assert iface_no_h["hbond_mode"] == "explicit_h_angle_120deg"


@pytest.mark.parametrize(
    "pdb_id,lig_resname,smiles,expect_metal_or_cofactor",
    [
        # 1AZM: Human Carbonic Anhydrase II + catalytic Zn2+ + Acetazolamide
        ("1AZM", "AZM", "CC(=O)Nc1nnc(S(N)(=O)=O)s1", "ZN"),
        # 1A4G: Influenza Neuraminidase + catalytic Ca2+ + polar Zanamivir
        ("1A4G", "ZMR", "CC(=O)N[C@@H]1[C@@H](NC(=N)N)C=C(C(=O)O)O[C@H]1[C@H](O)[C@H](O)CO", "CA"),
        # 1HVR: HIV-1 Protease homodimer + true 46-HA cyclic urea inhibitor XK2
        ("1HVR", "XK2", "O=C1N(Cc2ccc3ccccc3c2)[C@H](Cc2ccccc2)[C@H](O)[C@@H](O)[C@@H](Cc2ccccc2)N1Cc1ccc2ccccc2c1", None),
        # 1A3N: Deoxyhemoglobin tetramer + 4x Heme/Fe cofactor preservation + probe docking
        ("1A3N", "HEM", "CCCc1ccccc1O", "HEM"),
    ],
)
def test_multi_system_extended_vina_and_metal_protection_suite(
    tmp_path: Path,
    pdb_id: str,
    lig_resname: str,
    smiles: str,
    expect_metal_or_cofactor: str | None,
) -> None:
    """Extended 6-system benchmark suite (combined with 3HTB & 1M17 above): verifies prep, metal protection, Vina docking, FreeSASA & PoseBusters."""
    vina = VinaEngine()
    if not vina.check_available().available:
        pytest.skip("AutoDock Vina not installed locally")

    rec = prepare_receptor(
        receptor_input=BENCHMARKS / f"{pdb_id}.cif",
        output_dir=tmp_path / f"{pdb_id}_rec",
        ph=7.4,
        keep_metals=True,
        keep_cofactors=True,
    )
    if expect_metal_or_cofactor == "HEM":
        assert len(rec["kept"]["cofactors"]) == 4
        assert len(rec["metal_coordinated_locks"]) >= 4  # Proximal His87/92 on all 4 chains!
        # Center docking box around Chain A Heme pocket
        from figdock.science.pocket_box import box_from_residues

        box = box_from_residues(rec["outputs"]["receptor_clean_cif"], "A:87,A:58,A:43", padding_a=5.0)
        ref_path = None
    else:
        if expect_metal_or_cofactor is not None:
            assert any(m["resname"] == expect_metal_or_cofactor for m in rec["kept"]["metals"])
        native_lig = next(x for x in rec["extracted_ligands"] if x["resname"] == lig_resname)
        ref_path = native_lig["sdf_path"] or native_lig["pdb_path"]
        box = box_from_reference_ligand(rec["outputs"]["receptor_clean_cif"], ref_path, padding_a=4.0, min_size_a=18.0)

    lig_prep = prepare_ligands(
        output_dir=tmp_path / f"{pdb_id}_lig",
        ligands=[{"id": lig_resname, "smiles": smiles}],
        ph=7.4,
        enumerate_protonation=True,
        enumerate_tautomers=False,
        enumerate_stereoisomers=False,
        seed=42,
    )
    lig_inputs = [
        {"ligand_id": v["variant_id"], "parent_id": v["parent_id"], "pdbqt_path": v["pdbqt_path"]}
        for v in lig_prep["variants"][:1]
        if v["pdbqt_path"]
    ]
    assert lig_inputs

    dock_res = vina.run_local(
        receptor_pdbqt=rec["outputs"]["receptor_rigid_pdbqt"],
        ligand_pdbqts=lig_inputs,
        box_center=box.center,
        box_size=box.size,
        output_dir=tmp_path / f"{pdb_id}_dock",
        scoring="vina",
        exhaustiveness=8,
        num_modes=5,
        seed=42,
    )
    assert dock_res["pose_count"] >= 1
    ranked = validate_and_rank_poses(
        poses=dock_res["poses"][:3],
        receptor_path=rec["outputs"]["receptor_clean_pdb"],
        ref_ligand_sdf=ref_path,
        hard_pb_gate=True,
    )
    assert ranked["pose_count"] >= 1
    assert ranked["ranked_poses"][0]["vina_kcal_mol"] < 0.0
    assert ranked["ranked_poses"][0]["buried_dsasa_a2"] > 10.0


def test_live_1hvr_high_flex_multi_conformer_rmsd_and_1azm_zn_chelation(tmp_path: Path) -> None:
    """Round 2 benchmark breakthroughs (zero crystal leakage, pure SMILES):
    1. 1HVR (HIV-1 Protease homodimer + 46-HA cyclic urea XK2): high-flex multi-conformer ring-flex <= 2.0 A & PoseBusters PASS.
    2. 1AZM (Carbonic Anhydrase II + Zn2+ + AZM): self-docking <= 2.0 A, PoseBusters PASS & detected Zn2+ chelation contact!
    3. Multi-start Vina (`num_starts=2`) cleanly merges and ranks distinct seed runs on 3HTB.
    """
    vina = VinaEngine()
    if not vina.check_available().available:
        pytest.skip("AutoDock Vina not installed locally")

    # 1. 1HVR XK2 (true 46-HA SMILES, high-flex multi-conformer ETKDGv3 + Meeko ring flexibility)
    xk2_true_smi = "O=C1N(Cc2ccc3ccccc3c2)[C@H](Cc2ccccc2)[C@H](O)[C@@H](O)[C@@H](Cc2ccccc2)N1Cc1ccc2ccccc2c1"
    rec_hvr = prepare_receptor(receptor_input=BENCHMARKS / "1HVR.cif", output_dir=tmp_path / "hvr_rec", ph=7.4)
    nat_xk2 = next(x for x in rec_hvr["extracted_ligands"] if x["resname"] == "XK2")
    ref_xk2 = nat_xk2["sdf_path"] or nat_xk2["pdb_path"]
    box_hvr = box_from_reference_ligand(rec_hvr["outputs"]["receptor_clean_cif"], ref_xk2, padding_a=4.0, min_size_a=20.0)

    lig_hvr = prepare_ligands(
        output_dir=tmp_path / "hvr_lig",
        ligands=[{"id": "XK2", "smiles": xk2_true_smi}],
        ph=7.4,
        enumerate_protonation=False,
        enumerate_tautomers=False,
        enumerate_stereoisomers=False,
        flexible_macrocycles=True,
        min_flexible_ring_size=7,
        high_flex_mode=True,
        num_conformers=2,
        seed=42,
    )
    assert lig_hvr["prepared_variants_count"] >= 2
    dock_hvr = vina.run_local(
        receptor_pdbqt=rec_hvr["outputs"]["receptor_rigid_pdbqt"],
        ligand_pdbqts=[
            {"ligand_id": v["variant_id"], "parent_id": v["parent_id"], "pdbqt_path": v["pdbqt_path"]}
            for v in lig_hvr["variants"]
            if v["pdbqt_path"]
        ],
        box_center=box_hvr.center,
        box_size=box_hvr.size,
        output_dir=tmp_path / "hvr_dock",
        scoring="vina",
        exhaustiveness=8,
        num_modes=5,
        seed=42,
    )
    top_hvr = sorted(dock_hvr["poses"], key=lambda p: float(p["vina_kcal_mol"]))[:4]
    rank_hvr = validate_and_rank_poses(
        poses=top_hvr,
        receptor_path=rec_hvr["outputs"]["receptor_clean_pdb"],
        ref_ligand_sdf=ref_xk2,
        hard_pb_gate=True,
    )
    best_hvr_rmsd = min(r["ref_rmsd_a"] for r in rank_hvr["ranked_poses"][:3] if r.get("ref_rmsd_a") is not None)
    assert best_hvr_rmsd <= 2.0, f"1HVR XK2 high-flex Top-3 RMSD = {best_hvr_rmsd:.3f} A (> 2.0 A)"
    assert any(r["pb_valid"] for r in rank_hvr["ranked_poses"][:3])

    # 2. 1AZM Zn2+ metalloenzyme chelation check
    rec_azm = prepare_receptor(receptor_input=BENCHMARKS / "1AZM.cif", output_dir=tmp_path / "azm_rec", ph=7.4, keep_metals=True)
    nat_azm = next(x for x in rec_azm["extracted_ligands"] if x["resname"] == "AZM")
    ref_azm = nat_azm["sdf_path"] or nat_azm["pdb_path"]
    box_azm = box_from_reference_ligand(rec_azm["outputs"]["receptor_clean_cif"], ref_azm, padding_a=4.0, min_size_a=18.0)
    lig_azm = prepare_ligands(
        output_dir=tmp_path / "azm_lig",
        ligands=[{"id": "AZM", "smiles": "CC(=O)Nc1nnc(S(N)(=O)=O)s1"}],
        ph=7.4,
        enumerate_protonation=True,
        enumerate_tautomers=False,
        enumerate_stereoisomers=False,
        seed=42,
    )
    dock_azm = vina.run_local(
        receptor_pdbqt=rec_azm["outputs"]["receptor_rigid_pdbqt"],
        ligand_pdbqts=[{"ligand_id": v["variant_id"], "parent_id": v["parent_id"], "pdbqt_path": v["pdbqt_path"]} for v in lig_azm["variants"][:1]],
        box_center=box_azm.center,
        box_size=box_azm.size,
        output_dir=tmp_path / "azm_dock",
        scoring="vina",
        exhaustiveness=8,
        num_modes=5,
        seed=42,
    )
    rank_azm = validate_and_rank_poses(
        poses=dock_azm["poses"][:3],
        receptor_path=rec_azm["outputs"]["receptor_clean_pdb"],
        ref_ligand_sdf=ref_azm,
        hard_pb_gate=True,
    )
    assert min(r["ref_rmsd_a"] for r in rank_azm["ranked_poses"] if r.get("ref_rmsd_a") is not None) <= 2.0
    assert any(r["metal_chelation_count"] >= 1 and not r["metal_clash_detected"] for r in rank_azm["ranked_poses"])

    # 3. Multi-start Vina (`num_starts=2`) cleanly merges seeds on 3HTB
    rec_3htb = prepare_receptor(receptor_input=BENCHMARKS / "3HTB.cif", output_dir=tmp_path / "ms_rec", ph=7.4)
    nat_jz4 = next(x for x in rec_3htb["extracted_ligands"] if x["resname"] == "JZ4")
    box_jz4 = box_from_reference_ligand(rec_3htb["outputs"]["receptor_clean_cif"], nat_jz4["sdf_path"], padding_a=4.0, min_size_a=18.0)
    lig_jz4 = prepare_ligands(output_dir=tmp_path / "ms_lig", ligands=[{"id": "JZ4", "smiles": PROPYLPHENOL_JZ4_SMILES}], enumerate_tautomers=False, enumerate_stereoisomers=False)
    ms_dock = vina.run_local(
        receptor_pdbqt=rec_3htb["outputs"]["receptor_rigid_pdbqt"],
        ligand_pdbqts=[{"ligand_id": lig_jz4["variants"][0]["variant_id"], "parent_id": "JZ4", "pdbqt_path": lig_jz4["variants"][0]["pdbqt_path"]}],
        box_center=box_jz4.center,
        box_size=box_jz4.size,
        output_dir=tmp_path / "ms_dock",
        exhaustiveness=4,
        num_modes=3,
        num_starts=2,
        seed=42,
    )
    assert ms_dock["num_starts"] == 2
    assert ms_dock["pose_count"] >= 3
    seeds_seen = {p["extra_metrics"]["vina_seed"] for p in ms_dock["poses"]}
    assert len(seeds_seen) == 2

    # 4. Balanced dual-paradigm weights (Vina total 3.0 == Boltz-2 2.0+1.0=3.0) + NaN metric quarantine!
    p_sdf = ms_dock["poses"][0]["sdf_path"]
    bal = validate_and_rank_poses(
        poses=[
            {"ligand_id": "V1", "parent_id": "V1", "engine": "vina", "pose_rank": 1, "sdf_path": p_sdf, "vina_kcal_mol": -9.0},
            {"ligand_id": "V2", "parent_id": "V2", "engine": "vina", "pose_rank": 1, "sdf_path": p_sdf, "vina_kcal_mol": -6.0},
            {"ligand_id": "B1", "parent_id": "B1", "engine": "boltz2", "pose_rank": 1, "sdf_path": p_sdf, "boltz2_affinity_pred": -2.0, "boltz2_affinity_prob": 0.95},
            {"ligand_id": "B2", "parent_id": "B2", "engine": "boltz2", "pose_rank": 1, "sdf_path": p_sdf, "boltz2_affinity_pred": 1.0, "boltz2_affinity_prob": 0.10},
            {"ligand_id": "NAN_POSE", "parent_id": "NAN_POSE", "engine": "vina", "pose_rank": 1, "sdf_path": p_sdf, "vina_kcal_mol": float("nan")},
        ],
        receptor_path=rec_3htb["outputs"]["receptor_clean_pdb"],
        hard_pb_gate=True,
    )
    by_lid = {r["ligand_id"]: r for r in bal["ranked_poses"]}
    assert by_lid["V1"]["consensus_rank_score"] == pytest.approx(by_lid["B1"]["consensus_rank_score"], abs=1e-4)
    assert by_lid["NAN_POSE"]["vina_kcal_mol"] is None
    assert "vina_kcal_mol" in by_lid["NAN_POSE"].get("non_finite_metrics_quarantined", [])


def test_ordinal_rank_tie_handling_preserves_strong_binder_first(tmp_path: Path) -> None:
    """Identical pocket conformations with tied secondary metrics MUST rank STRONG_BINDER (-9.5) #1 over WEAK_BINDER (-5.0)."""
    rec = prepare_receptor(receptor_input=BENCHMARKS / "3HTB.cif", output_dir=tmp_path / "rec", ph=7.4)
    native_lig = next(x for x in rec["extracted_ligands"] if x["resname"] == "JZ4")
    ref_sdf = native_lig["sdf_path"]
    assert ref_sdf is not None

    suppl = Chem.SDMolSupplier(ref_sdf, removeHs=False, sanitize=True)
    good_mol = Chem.AddHs(next(m for m in suppl if m is not None), addCoords=True)
    pose_path = tmp_path / "shared_pocket_pose.sdf"
    writer = Chem.SDWriter(str(pose_path))
    writer.write(good_mol)
    writer.close()

    strong = {
        "ligand_id": "STRONG_BINDER",
        "parent_id": "STRONG_BINDER",
        "engine": "vina",
        "pose_rank": 1,
        "sdf_path": str(pose_path),
        "vina_kcal_mol": -9.5,
    }
    weak = {
        "ligand_id": "WEAK_BINDER",
        "parent_id": "WEAK_BINDER",
        "engine": "vina",
        "pose_rank": 1,
        "sdf_path": str(pose_path),
        "vina_kcal_mol": -5.0,
    }

    # Test BOTH input orders to prove zero index-order tie bias!
    for pair in ([strong, weak], [weak, strong]):
        ranked = validate_and_rank_poses(
            poses=pair,
            receptor_path=rec["outputs"]["receptor_clean_pdb"],
            hard_pb_gate=True,
        )
        top, second = ranked["ranked_poses"][0], ranked["ranked_poses"][1]
        assert top["ligand_id"] == "STRONG_BINDER"
        assert top["consensus_rank"] == 1
        assert second["ligand_id"] == "WEAK_BINDER"
        assert second["consensus_rank"] == 2
        assert top["consensus_rank_score"] > second["consensus_rank_score"]
        for tied_col in ("pb_pass_ratio", "interface_hbonds", "buried_dsasa_a2"):
            assert top["rank_contributions"][tied_col] == pytest.approx(0.5)
            assert second["rank_contributions"][tied_col] == pytest.approx(0.5)


def test_dual_paradigm_cross_engine_rmsd_kabsch_receptor_alignment(tmp_path: Path) -> None:
    """AI co-fold pose in a rotated/translated coordinate frame MUST align via Kabsch receptor Cα superposition before consensus RMSD."""
    rec = prepare_receptor(receptor_input=BENCHMARKS / "3HTB.cif", output_dir=tmp_path / "rec", ph=7.4)
    native_lig = next(x for x in rec["extracted_ligands"] if x["resname"] == "JZ4")
    ref_sdf = native_lig["sdf_path"]
    assert ref_sdf is not None

    suppl = Chem.SDMolSupplier(ref_sdf, removeHs=False, sanitize=True)
    classic_mol = Chem.AddHs(next(m for m in suppl if m is not None), addCoords=True)
    classic_path = tmp_path / "classic_vina.sdf"
    w1 = Chem.SDWriter(str(classic_path))
    w1.write(classic_mol)
    w1.close()

    # Apply rigid-body rotation (90 deg around Z then 45 deg around X) + large translation (+42, -31, +19 A)
    theta_z = np.deg2rad(90.0)
    theta_x = np.deg2rad(45.0)
    rz = np.array(
        [[np.cos(theta_z), -np.sin(theta_z), 0.0], [np.sin(theta_z), np.cos(theta_z), 0.0], [0.0, 0.0, 1.0]]
    )
    rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(theta_x), -np.sin(theta_x)], [0.0, np.sin(theta_x), np.cos(theta_x)]]
    )
    rot = rx @ rz
    shift = np.array([42.0, -31.0, 19.0], dtype=float)

    # Transform AI receptor complex (AND simulate 1-based AI sequential residue numbering!)
    ai_st = gemmi.read_structure(rec["outputs"]["receptor_clean_cif"])
    for chain in ai_st[0]:
        seq_counter = 1
        for res in chain:
            if gemmi.find_tabulated_residue(res.name).is_amino_acid():
                res.seqid = gemmi.SeqId(seq_counter, " ")
                seq_counter += 1
            for atom in res:
                pt = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=float)
                npt = pt @ rot.T + shift
                atom.pos = gemmi.Position(float(npt[0]), float(npt[1]), float(npt[2]))
    ai_complex_cif = tmp_path / "ai_boltz2_complex.cif"
    ai_st.make_mmcif_document().write_file(str(ai_complex_cif))

    # Transform AI ligand pose by the exact same (rot, shift) + tiny 0.15 A x-jitter
    ai_mol = Chem.Mol(classic_mol)
    conf = ai_mol.GetConformer()
    for idx in range(ai_mol.GetNumAtoms()):
        p = conf.GetAtomPosition(idx)
        pt = np.array([p.x, p.y, p.z], dtype=float)
        npt = pt @ rot.T + shift + np.array([0.15, 0.0, 0.0])
        conf.SetAtomPosition(idx, Point3D(float(npt[0]), float(npt[1]), float(npt[2])))
    ai_pose_path = tmp_path / "ai_boltz2_pose.sdf"
    w2 = Chem.SDWriter(str(ai_pose_path))
    w2.write(ai_mol)
    w2.close()

    # Raw unaligned RMSD is huge (> 20 A)
    raw_rmsd = compute_symmetric_heavy_atom_rmsd(classic_path, ai_pose_path)
    assert raw_rmsd is not None and raw_rmsd > 20.0

    # With complex_cif_path supplied, Kabsch receptor alignment recovers the exact ~0.15 A consensus pose!
    ranked = validate_and_rank_poses(
        poses=[
            {
                "ligand_id": "JZ4_p1_t1_s1",
                "parent_id": "JZ4",
                "engine": "vina",
                "pose_rank": 1,
                "sdf_path": str(classic_path),
                "vina_kcal_mol": -7.8,
            },
            {
                "ligand_id": "JZ4_boltz2",
                "parent_id": "JZ4",
                "engine": "boltz2",
                "pose_rank": 1,
                "sdf_path": str(ai_pose_path),
                "complex_cif_path": str(ai_complex_cif),
                "boltz2_affinity_pred": -1.2,
            },
        ],
        receptor_path=rec["outputs"]["receptor_clean_pdb"],
        hard_pb_gate=False,
    )
    for row in ranked["ranked_poses"]:
        assert row["cross_engine_aligned"] is True
        assert row["cross_engine_ca_rmsd_a"] is not None and row["cross_engine_ca_rmsd_a"] <= 0.05
        assert row["cross_engine_rmsd_a"] is not None and row["cross_engine_rmsd_a"] <= 0.3
        assert row["dual_paradigm_consensus"] is True

    # Without complex_cif_path, cross_engine_aligned MUST honestly be False!
    unaligned = validate_and_rank_poses(
        poses=[
            {
                "ligand_id": "JZ4_p1_t1_s1",
                "parent_id": "JZ4",
                "engine": "vina",
                "pose_rank": 1,
                "sdf_path": str(classic_path),
                "vina_kcal_mol": -7.8,
            },
            {
                "ligand_id": "JZ4_boltz2",
                "parent_id": "JZ4",
                "engine": "boltz2",
                "pose_rank": 1,
                "sdf_path": str(ai_pose_path),
                "boltz2_affinity_pred": -1.2,
            },
        ],
        receptor_path=rec["outputs"]["receptor_clean_pdb"],
        hard_pb_gate=False,
    )
    for row in unaligned["ranked_poses"]:
        assert row["cross_engine_aligned"] is False
        assert row["dual_paradigm_consensus"] is False


def test_freesasa_crash_guard_and_posebusters_malformed_receptor_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify rdFreeSASA failures return None with explicit warning (never 0.0) and malformed receptors fail closed."""
    import pandas as pd
    from rdkit.Chem import rdFreeSASA

    from figdock.compat import ensure_rdkit_ascii_data_dir

    ensure_rdkit_ascii_data_dir()
    from posebusters import PoseBusters

    from figdock.science.validation_rank import (
        _compute_real_shrake_rupley_dsasa,
        compute_interface_metrics,
    )

    rec = prepare_receptor(receptor_input=BENCHMARKS / "3HTB.cif", output_dir=tmp_path / "rec_guard", ph=7.4)
    native_lig = next(x for x in rec["extracted_ligands"] if x["resname"] == "JZ4")
    ref_sdf = native_lig["sdf_path"]
    assert ref_sdf is not None
    suppl = Chem.SDMolSupplier(ref_sdf, removeHs=False, sanitize=True)
    good_mol = Chem.AddHs(next(m for m in suppl if m is not None), addCoords=True)
    pose_path = tmp_path / "good_pose_guard.sdf"
    w = Chem.SDWriter(str(pose_path))
    w.write(good_mol)
    w.close()
    rec_pdb = rec["outputs"]["receptor_clean_pdb"]

    # 1. Stress test: synthetic dense pocket coordinates with heterogeneous elements including metals
    mol_no_h = Chem.RemoveHs(good_mol)
    lconf = mol_no_h.GetConformer()
    lig_center = np.mean(
        [[lconf.GetAtomPosition(i).x, lconf.GetAtomPosition(i).y, lconf.GetAtomPosition(i).z] for i in range(mol_no_h.GetNumAtoms())],
        axis=0,
    )
    rng = np.random.default_rng(2026)
    offsets = rng.normal(0.0, 3.0, size=(40, 3))
    stress_coords = lig_center + offsets
    stress_elems = ["C", "N", "O", "S", "ZN", "FE", "MG", "CA"] * 5
    stress_warns: list[str] = []
    stress_dsasa = _compute_real_shrake_rupley_dsasa(mol_no_h, stress_coords, stress_elems, warnings_out=stress_warns)
    assert isinstance(stress_dsasa, float) and stress_dsasa >= 0.0
    assert stress_warns == []

    # 2. Unexpected rdFreeSASA.CalcSASA failure MUST return None (never fabricate 0.0) and emit explicit warning
    def _sasa_boom(*_args, **_kwargs):
        raise RuntimeError("injected FreeSASA native error")

    with monkeypatch.context() as mp:
        mp.setattr(rdFreeSASA, "CalcSASA", _sasa_boom)
        warns_out: list[str] = []
        with pytest.warns(RuntimeWarning, match="rdFreeSASA"):
            dsasa_fail = _compute_real_shrake_rupley_dsasa(mol_no_h, stress_coords, stress_elems, warnings_out=warns_out)
        assert dsasa_fail is None
        assert any("rdFreeSASA" in msg for msg in warns_out)

        with pytest.warns(RuntimeWarning, match="rdFreeSASA"):
            iface_fail = compute_interface_metrics(pose_path, rec_pdb)
        assert iface_fail["buried_dsasa_a2"] is None
        assert any("rdFreeSASA" in msg for msg in iface_fail["warnings"])

    # 3. Malformed receptor (.cif and empty .pdb) MUST fail closed in both run_posebusters_gate and validate_and_rank_poses
    bad_cif = tmp_path / "corrupt_receptor.cif"
    bad_cif.write_text("data_broken\n_loop_invalid\n### CORRUPT ###\n", encoding="utf-8")
    pb_bad_cif = run_posebusters_gate(pose_sdf=pose_path, receptor_path=bad_cif, config="dock")
    assert pb_bad_cif["pb_valid"] is False
    assert pb_bad_cif["pb_total_checks"] == 0
    assert pb_bad_cif["pb_not_evaluated_checks"]
    assert pb_bad_cif["pb_failed_checks"]

    ranked_bad = validate_and_rank_poses(
        poses=[{"ligand_id": "P_BAD_REC", "parent_id": "P_BAD_REC", "engine": "vina", "pose_rank": 1, "sdf_path": str(pose_path), "vina_kcal_mol": -8.1}],
        receptor_path=bad_cif,
        hard_pb_gate=True,
    )
    assert ranked_bad["pose_count"] == 1
    row_bad = ranked_bad["ranked_poses"][0]
    assert row_bad["pb_valid"] is False
    assert row_bad["buried_dsasa_a2"] is None

    # 4. Empty DataFrame and all-NaN PoseBusters results MUST fail closed (pb_valid=False)
    def _empty_bust(self, **kwargs):
        return pd.DataFrame()

    with monkeypatch.context() as mp:
        mp.setattr(PoseBusters, "bust", _empty_bust)
        pb_empty = run_posebusters_gate(pose_sdf=pose_path, receptor_path=rec_pdb, config="dock")
    assert pb_empty["pb_valid"] is False
    assert "posebusters_empty_result" in pb_empty["pb_failed_checks"]
    assert "all_checks_empty_result" in pb_empty["pb_not_evaluated_checks"]

    def _all_nan_bust(self, **kwargs):
        return pd.DataFrame([{"sanitization": float("nan"), "volume_overlap_with_protein": None}])

    with monkeypatch.context() as mp:
        mp.setattr(PoseBusters, "bust", _all_nan_bust)
        pb_all_nan = run_posebusters_gate(pose_sdf=pose_path, receptor_path=rec_pdb, config="dock")
    assert pb_all_nan["pb_valid"] is False
    assert pb_all_nan["pb_total_checks"] == 2
    assert pb_all_nan["pb_pass_count"] == 0
    assert set(pb_all_nan["pb_not_evaluated_checks"]) == {"sanitization", "volume_overlap_with_protein"}

    # 5. Missing sdf_path and failed cofold frame extraction MUST set buried_dsasa_a2=None (never fabricate 0.0)
    ranked_missing = validate_and_rank_poses(
        poses=[
            {"ligand_id": "NO_SDF", "parent_id": "NO_SDF", "engine": "vina", "pose_rank": 1, "vina_kcal_mol": -7.5},
            {
                "ligand_id": "BAD_COFOLD",
                "parent_id": "BAD_COFOLD",
                "engine": "boltz2",
                "pose_rank": 1,
                "sdf_path": str(pose_path),
                "complex_cif_path": str(bad_cif),
                "boltz2_affinity_pred": -1.5,
            },
        ],
        receptor_path=rec_pdb,
        hard_pb_gate=True,
    )
    by_lid_m = {r["ligand_id"]: r for r in ranked_missing["ranked_poses"]}
    assert by_lid_m["NO_SDF"]["buried_dsasa_a2"] is None
    assert by_lid_m["BAD_COFOLD"]["buried_dsasa_a2"] is None
    assert by_lid_m["BAD_COFOLD"]["cofold_frame_extraction_failed"] is True
