"""Real-chemistry regression tests for receptor_prep, ligand_prep, and pocket_box across 5 CC0 RCSB benchmarks."""

from __future__ import annotations

from pathlib import Path

import gemmi
import pytest

from figdock.science.ligand_prep import prepare_ligands
from figdock.science.pocket_box import box_from_reference_ligand, box_from_residues, detect_pockets_blind
from figdock.science.receptor_prep import prepare_receptor

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"


def test_prepare_receptor_all_five_cc0_benchmarks_zero_metal_loss(tmp_path: Path) -> None:
    # 1. 1M17: EGFR kinase + AQ4 (Erlotinib) + explicit protonation override
    r_1m17 = prepare_receptor(
        receptor_input=BENCHMARKS / "1M17.cif",
        output_dir=tmp_path / "1m17",
        ph=7.4,
        protonation_overrides={"A:811": "HIP"},
    )
    assert r_1m17["meeko_valid_monomers"] >= 300
    assert Path(r_1m17["outputs"]["receptor_rigid_pdbqt"]).stat().st_size > 50_000
    assert any(lig["resname"] == "AQ4" for lig in r_1m17["extracted_ligands"])
    assert any(ov["res_id"] == "A:811" and ov["to"] == "HIP" for ov in r_1m17["applied_protonation_overrides"])
    # P1-8 regression: verify A:811 is GENUINELY HIP with BOTH HD1 and HE2 in final receptor_clean.pdb (not overwritten by PROPKA!)
    clean_1m17 = gemmi.read_structure(r_1m17["outputs"]["receptor_clean_pdb"])
    his_811 = next(res for ch in clean_1m17[0] if ch.name == "A" for res in ch if int(res.seqid.num) == 811)
    assert his_811.name == "HIP"
    h_names_811 = {a.name.strip() for a in his_811 if a.element.name == "H"}
    assert {"HD1", "HE2"}.issubset(h_names_811)
    assert len(r_1m17["protonation_table"]) >= 20

    # 2. 3HTB: T4 Lysozyme + JZ4 ligand + PO4/BME buffers filtered cleanly
    r_3htb = prepare_receptor(
        receptor_input=BENCHMARKS / "3HTB.cif",
        output_dir=tmp_path / "3htb",
        ph=7.4,
    )
    removed_bufs = {b["resname"] for b in r_3htb["removed"]["buffers"]}
    assert "PO4" in removed_bufs
    assert "BME" in removed_bufs
    assert any(lig["resname"] == "JZ4" for lig in r_3htb["extracted_ligands"])

    # 3. 1A3N: Hemoglobin tetramer + 4x HEM cofactors with FE — ZERO silent cofactor/metal stripping!
    r_1a3n = prepare_receptor(
        receptor_input=BENCHMARKS / "1A3N.cif",
        output_dir=tmp_path / "1a3n",
        ph=7.4,
        keep_cofactors=True,
        keep_metals=True,
    )
    assert len(r_1a3n["kept"]["cofactors"]) == 4
    assert all(c["resname"] == "HEM" for c in r_1a3n["kept"]["cofactors"])
    clean_cif_1a3n = gemmi.read_structure(r_1a3n["outputs"]["receptor_clean_cif"])
    hem_in_cif = sum(1 for ch in clean_cif_1a3n[0] for res in ch if res.name == "HEM")
    assert hem_in_cif == 4
    pdbqt_1a3n = Path(r_1a3n["outputs"]["receptor_rigid_pdbqt"]).read_text(encoding="utf-8")
    assert "HEM" in pdbqt_1a3n and " Fe" in pdbqt_1a3n
    # P1-7 regression: porphyrin ring carbons typed as aromatic 'A' (not plain 'C')
    assert any("HEM" in ln and ln.rstrip().endswith(" A") for ln in pdbqt_1a3n.splitlines())
    # P1-4 regression: pocket heavy-atom extraction includes preserved HEM cofactors
    from figdock.science.pocket_box import _extract_receptor_heavy_atoms

    _, meta_1a3n = _extract_receptor_heavy_atoms(clean_cif_1a3n, include_hetero=True)
    assert any(m["resname"] == "HEM" for m in meta_1a3n)

    # 4. 1A4G: Influenza Neuraminidase + catalytic CA metals preserved + ZMR extracted
    r_1a4g = prepare_receptor(
        receptor_input=BENCHMARKS / "1A4G.cif",
        output_dir=tmp_path / "1a4g",
        ph=7.4,
        keep_metals=True,
    )
    assert len(r_1a4g["kept"]["metals"]) >= 2
    assert all(m["resname"] == "CA" for m in r_1a4g["kept"]["metals"])
    assert any(lig["resname"] == "ZMR" for lig in r_1a4g["extracted_ligands"])
    pdbqt_1a4g = Path(r_1a4g["outputs"]["receptor_rigid_pdbqt"]).read_text(encoding="utf-8")
    assert "CA" in pdbqt_1a4g and " Ca" in pdbqt_1a4g

    # 5. 1HVR: HIV-1 Protease homodimer (A+B chains) + XK2 cyclic urea ligand
    r_1hvr = prepare_receptor(
        receptor_input=BENCHMARKS / "1HVR.cif",
        output_dir=tmp_path / "1hvr",
        ph=7.4,
    )
    kept_chains = {c["chain"] for c in r_1hvr["kept"]["chains"]}
    assert {"A", "B"}.issubset(kept_chains)
    assert any(lig["resname"] == "XK2" for lig in r_1hvr["extracted_ligands"])


def test_ligand_prep_desalting_ph74_chirality_pains_macrocycle_and_rejections(tmp_path: Path) -> None:
    ligs = [
        # 1. Aspirin sodium salt -> desalt Na+ & carboxylate at pH 7.4 (formal_charge == -1)
        {"id": "aspirin_salt", "smiles": "CC(=O)Oc1ccccc1C(=O)O.[Na+]"},
        # 2. Aliphatic primary amine HCl salt -> desalt Cl- & protonated ammonium at pH 7.4 (+1)
        {"id": "phenethylamine_hcl", "smiles": "NCCc1ccccc1.Cl"},
        # 3. Racemic ibuprofen (unspecified chiral center) -> enumerates R & S enantiomers
        {"id": "ibuprofen_rac", "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1"},
        # 4. Covalent acrylamide warhead + quinone/rhodanine PAINS alert
        {"id": "covalent_warhead", "smiles": "C=CC(=O)Nc1cccc(Oc2ccccc2)c1"},
        {"id": "pains_rhodanine", "smiles": "O=C1NC(=S)SC1=Cc2ccccc2"},
        # 4b. Unspecified E/Z double bond (2-butene derivative) -> enumerates E & Z isomers
        {"id": "ez_alkene", "smiles": "CC=CC(=O)O"},
        # 5. 14-membered macrocycle
        {"id": "macrocycle_14", "smiles": "O=C1CCCCCCCCCCCCO1"},
        # 6. Invalid SMILES -> MUST appear in rejected_ligands[], never silently dropped!
        {"id": "broken_mol", "smiles": "C1(C)(C)(C)(C)C"},
    ]

    res = prepare_ligands(
        output_dir=tmp_path / "ligs",
        ligands=ligs,
        ph=7.4,
        ph_window=0.5,
        enumerate_protonation=True,
        enumerate_tautomers=True,
        enumerate_stereoisomers=True,
    )
    assert res["backends"]["protonation"]["engine"] == "dimorphite-dl"
    assert res["backends"]["protonation"]["invoked"] is True
    assert res["rejected_count"] == 1
    assert res["rejected_ligands"][0]["input_id"] == "broken_mol"

    by_parent: dict[str, list[dict]] = {}
    for v in res["variants"]:
        by_parent.setdefault(v["parent_id"], []).append(v)

    # Aspirin desalted and deprotonated (-1) at pH 7.4
    asp = by_parent["aspirin_salt"]
    assert all(v["desalted"] for v in asp)
    assert any(v["formal_charge"] == -1 for v in asp)
    assert all(v["pdbqt_path"] and Path(v["pdbqt_path"]).exists() for v in asp)

    # Phenethylamine desalted and protonated (+1) at pH 7.4
    pea = by_parent["phenethylamine_hcl"]
    assert all(v["desalted"] for v in pea)
    assert any(v["formal_charge"] == 1 for v in pea)

    # Racemic ibuprofen enumerated into >= 2 verified stereoisomers
    ibu = by_parent["ibuprofen_rac"]
    assert len(ibu) >= 2
    assert all(v["chirality_verified"] for v in ibu)

    # Covalent acrylamide warhead detected
    cov = by_parent["covalent_warhead"]
    assert any(any(w["warhead"] == "acrylamide" for w in v["covalent_warheads"]) for v in cov)

    # P1-5 regression: PAINS alert accurately hits dedicated PAINS catalog (NOT misclassified solely into Brenk!)
    pains = by_parent["pains_rhodanine"]
    assert len(pains) >= 1
    assert any(len(v["pains_alerts"]) > 0 for v in pains)

    # E/Z double-bond stereoisomer enumeration produces >= 2 distinct E/Z isomers
    ez = by_parent["ez_alkene"]
    assert len(ez) >= 2

    # Macrocycle detected and prepared with PDBQT
    mac = by_parent["macrocycle_14"]
    assert all(v["is_macrocycle"] and v["max_ring_size"] == 14 for v in mac)
    assert all(v["pdbqt_path"] and Path(v["pdbqt_path"]).exists() for v in mac)


def test_pocket_box_all_three_modes(tmp_path: Path) -> None:
    rec = prepare_receptor(receptor_input=BENCHMARKS / "1M17.cif", output_dir=tmp_path / "rec_1m17", ph=7.4)
    clean_cif = rec["outputs"]["receptor_clean_cif"]
    aq4 = next(lig for lig in rec["extracted_ligands"] if lig["resname"] == "AQ4")

    # Mode 1: reference ligand AABB
    b_ref = box_from_reference_ligand(clean_cif, aq4["sdf_path"] or aq4["pdb_path"], padding_a=4.0)
    assert all(s >= 18.0 for s in b_ref.size)
    assert len(b_ref.pocket_residues) >= 15

    # Mode 2: explicit residue selection (EGFR hinge Met769 + Thr766 + Asp831)
    b_res = box_from_residues(clean_cif, "A:766,A:769,A:831", padding_a=5.0)
    assert b_res.method == "residue_selection"
    assert all(s >= 18.0 for s in b_res.size)

    # Mode 3: blind geometric cavity detector
    blind = detect_pockets_blind(clean_cif, top_k=3)
    assert blind["backend"] == "geometric_cavity_fallback"
    assert blind["pocket_count"] >= 1
    assert blind["pockets"][0]["cavity_volume_a3"] >= 60.0
    assert 0.0 <= blind["pockets"][0]["druggability_score"] <= 1.0

    # Invalid residue selector raises cleanly
    with pytest.raises(ValueError, match="Invalid residue selector"):
        box_from_residues(clean_cif, "INVALID_FORMAT")


def test_receptor_protonation_overrides_honest_ash_and_lyn(tmp_path: Path) -> None:
    """`ASH`/`GLH` unadjusted under hydride MUST honestly report `renamed_only_proton_not_adjusted`; `LYN` MUST strip `HZ3`."""
    st = gemmi.read_structure(str(BENCHMARKS / "3HTB.cif"))
    asp_res = next(res for ch in st[0] for res in ch if res.name == "ASP")
    lys_res = next(res for ch in st[0] for res in ch if res.name == "LYS")
    asp_chain = next(ch.name for ch in st[0] for res in ch if res is asp_res)
    lys_chain = next(ch.name for ch in st[0] for res in ch if res is lys_res)
    asp_rid = f"{asp_chain}:{int(asp_res.seqid.num)}"
    lys_rid = f"{lys_chain}:{int(lys_res.seqid.num)}"

    res = prepare_receptor(
        receptor_input=BENCHMARKS / "3HTB.cif",
        output_dir=tmp_path / "honest_ov",
        ph=7.4,
        protonation_method="hydride",
        protonation_overrides={asp_rid: "ASH", lys_rid: "LYN"},
    )
    by_rid = {ov["res_id"]: ov for ov in res["applied_protonation_overrides"]}
    assert by_rid[asp_rid]["to"] == "ASH"
    assert by_rid[asp_rid]["status"] == "renamed_only_proton_not_adjusted"
    assert by_rid[asp_rid]["enforced_post_propka"] == "false"
    assert any("renamed_only_proton_not_adjusted" in w and asp_rid in w for w in res["warnings"])

    assert by_rid[lys_rid]["to"] == "LYN"
    assert by_rid[lys_rid]["status"] == "enforced"
    assert by_rid[lys_rid]["enforced_post_propka"] == "true"
    clean_st = gemmi.read_structure(res["outputs"]["receptor_clean_pdb"])
    lyn_out = next(
        r
        for ch in clean_st[0]
        if ch.name == lys_chain
        for r in ch
        if int(r.seqid.num) == int(lys_res.seqid.num)
    )
    assert lyn_out.name == "LYN"
    hz_atoms = [a.name.strip() for a in lyn_out if a.element.name == "H" and a.name.strip().upper().startswith(("HZ", "HNZ"))]
    assert len(hz_atoms) == 2
