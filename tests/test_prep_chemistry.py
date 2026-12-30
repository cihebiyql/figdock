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

    # 6. 1AZM: Carbonic Anhydrase II + catalytic ZN2+ + automatic Zn-coordinating HIS locks (Codex P1-2!)
    r_1azm = prepare_receptor(
        receptor_input=BENCHMARKS / "1AZM.cif",
        output_dir=tmp_path / "1azm",
        ph=7.4,
        keep_metals=True,
        keep_bridge_waters=True,
    )
    assert any(m["resname"] == "ZN" for m in r_1azm["kept"]["metals"])
    assert any(lig["resname"] == "AZM" for lig in r_1azm["extracted_ligands"])
    assert len(r_1azm["metal_coordinated_locks"]) >= 3  # Classic Zn(His94)(His96)(His119) triad!
    assert all(lk["locked_state"] in ("HID", "HIE") for lk in r_1azm["metal_coordinated_locks"])
    pdbqt_1azm = Path(r_1azm["outputs"]["receptor_rigid_pdbqt"]).read_text(encoding="utf-8")
    assert "ZN" in pdbqt_1azm and " Zn" in pdbqt_1azm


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


def test_dimorphite_failure_surfaced_honestly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import dimorphite_dl

    def _boom(*_args, **_kwargs):
        raise RuntimeError("injected dimorphite failure")

    monkeypatch.setattr(dimorphite_dl, "protonate_smiles", _boom)
    res = prepare_ligands(
        output_dir=tmp_path / "dim_fail",
        ligands=[{"id": "phenol", "smiles": "Oc1ccccc1"}],
        enumerate_protonation=True,
    )
    assert res["backends"]["protonation"]["invoked"] is False
    assert res["backends"]["protonation"]["failed_parents"] == 1
    assert any("Dimorphite-DL protonation failed" in w for w in res["warnings"])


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


def test_metalloenzyme_coordination_geometry_qc_real_and_synthetic_clash(tmp_path: Path) -> None:
    """General-purpose metal QC (zero PDB ID hardcoding): verifies real 1AZM Zn, 1A3N Heme-Fe, 1A4G Ca & catches synthetic clash/orphan."""
    from figdock.science.receptor_prep import audit_metal_coordination

    # 1. 1AZM: Carbonic Anhydrase II Zn2+ after AZM extraction -> 3 protein His donors (open tetrahedral active site, ~2.08 A)
    r_1azm = prepare_receptor(receptor_input=BENCHMARKS / "1AZM.cif", output_dir=tmp_path / "m_1azm", ph=7.4, keep_metals=True)
    m_azm = r_1azm["metal_coordination_audit"]
    assert m_azm["metal_center_count"] == 1
    assert m_azm["red_alert_count"] == 0
    zn = m_azm["centers"][0]
    assert zn["element"] == "ZN"
    assert zn["coordination_number"] == 3
    assert zn["geometry"] == "open_tetrahedral_active_site"
    assert zn["mean_distance_a"] is not None and 1.90 <= zn["mean_distance_a"] <= 2.25
    assert zn["status"] == "PASS"

    # 2. 1A3N: 4x Heme Fe -> 5-coord square pyramidal (4 porphyrin N + 1 proximal His NE2), Addison tau5 < 0.35
    r_1a3n = prepare_receptor(receptor_input=BENCHMARKS / "1A3N.cif", output_dir=tmp_path / "m_1a3n", ph=7.4, keep_cofactors=True)
    m_1a3n = r_1a3n["metal_coordination_audit"]
    assert m_1a3n["metal_center_count"] == 4
    assert m_1a3n["red_alert_count"] == 0
    for fe in m_1a3n["centers"]:
        assert fe["element"] == "FE"
        assert fe["in_cofactor"] is True
        assert fe["coordination_number"] == 5
        assert fe["geometry"] == "square_pyramidal"
        assert fe["tau_parameter"] is not None and fe["tau_parameter"] < 0.35
        assert fe["status"] == "PASS"

    # 3. 1A4G: 2 structural Ca2+ ions (CN=5, ~2.49 A, PASS) + 1 symmetry-contact solvent Ca2+ honestly flagged uncoordinated!
    r_1a4g = prepare_receptor(receptor_input=BENCHMARKS / "1A4G.cif", output_dir=tmp_path / "m_1a4g", ph=7.4, keep_metals=True)
    m_1a4g = r_1a4g["metal_coordination_audit"]
    assert m_1a4g["metal_center_count"] >= 2
    structural_ca = [c for c in m_1a4g["centers"] if c["element"] == "CA" and c["coordination_number"] >= 4 and c["status"] == "PASS"]
    assert len(structural_ca) >= 2
    assert all(2.20 <= c["mean_distance_a"] <= 2.75 for c in structural_ca)

    # 4. Synthetic negative tests: abnormally short Zn-O clash (1.20 A) + floating uncoordinated MG ion
    syn = gemmi.Structure()
    syn.add_model(gemmi.Model("1"))
    ch = gemmi.Chain("A")

    r_zn = gemmi.Residue()
    r_zn.name = "ZN"
    r_zn.seqid = gemmi.SeqId(501, " ")
    a_zn = gemmi.Atom()
    a_zn.name = "ZN"
    a_zn.element = gemmi.Element("Zn")
    a_zn.pos = gemmi.Position(0.0, 0.0, 0.0)
    r_zn.add_atom(a_zn)
    ch.add_residue(r_zn)

    r_asp = gemmi.Residue()
    r_asp.name = "ASP"
    r_asp.seqid = gemmi.SeqId(10, " ")
    a_od = gemmi.Atom()
    a_od.name = "OD1"
    a_od.element = gemmi.Element("O")
    a_od.pos = gemmi.Position(1.20, 0.0, 0.0)  # Impossible 1.20 A clash!
    r_asp.add_atom(a_od)
    ch.add_residue(r_asp)

    r_mg = gemmi.Residue()
    r_mg.name = "MG"
    r_mg.seqid = gemmi.SeqId(502, " ")
    a_mg = gemmi.Atom()
    a_mg.name = "MG"
    a_mg.element = gemmi.Element("Mg")
    a_mg.pos = gemmi.Position(25.0, 25.0, 25.0)  # Detached orphan ion!
    r_mg.add_atom(a_mg)
    ch.add_residue(r_mg)

    syn[0].add_chain(ch)
    syn_audit = audit_metal_coordination(syn)
    assert syn_audit["metal_center_count"] == 2
    assert syn_audit["red_alert_count"] == 2
    assert syn_audit["all_ok"] is False
    by_el = {c["element"]: c for c in syn_audit["centers"]}
    assert any(a["code"] == "SHORT_METAL_BOND_CLASH" for a in by_el["ZN"]["alerts"])
    assert any(a["code"] == "MISSING_COORDINATION" for a in by_el["MG"]["alerts"])

    # 5. strict_metal_qc=True fails closed on RED alerts (e.g. 1A4G uncoordinated bulk symmetry-axis CA)
    with pytest.raises(ValueError, match="strict_metal_qc=True rejected receptor"):
        prepare_receptor(
            receptor_input=BENCHMARKS / "1A4G.cif",
            output_dir=tmp_path / "strict_fail",
            ph=7.4,
            keep_metals=True,
            strict_metal_qc=True,
        )


def test_high_flex_multi_conformer_etkdgv3_sampling(tmp_path: Path) -> None:
    """High-flexibility multi-conformer mode generates diverse RMS-pruned ETKDGv3 conformers with verified chirality & PDBQTs."""
    xk2_true_smi = "O=C1N(Cc2ccc3ccccc3c2)[C@H](Cc2ccccc2)[C@H](O)[C@@H](O)[C@@H](Cc2ccccc2)N1Cc1ccc2ccccc2c1"
    res = prepare_ligands(
        output_dir=tmp_path / "high_flex_xk2",
        ligands=[{"id": "XK2", "smiles": xk2_true_smi}],
        ph=7.4,
        enumerate_protonation=False,
        enumerate_tautomers=False,
        enumerate_stereoisomers=False,
        high_flex_mode=True,
        num_conformers=4,
        seed=42,
    )
    assert res["prepared_variants_count"] >= 2
    assert all(v["parent_id"] == "XK2" for v in res["variants"])
    assert all(v["chirality_verified"] is True for v in res["variants"])
    assert all(v["pdbqt_path"] and Path(v["pdbqt_path"]).exists() for v in res["variants"])
    assert {v["conformer_index"] for v in res["variants"]} == set(range(1, res["prepared_variants_count"] + 1))


def test_hetatm_pdbqt_fixed_width_bounds_and_multichar_chain_remapping() -> None:
    """HETATM PDBQT formatting MUST reject fixed-width column overflows and remap colliding multi-char chains deterministically."""
    from figdock.science.receptor_prep import (
        _build_pdbqt_chain_map,
        _het_residues_to_pdbqt_block,
    )

    def _make_metal_res(resname: str, seqnum: int, atom_name: str = "ZN") -> gemmi.Residue:
        res = gemmi.Residue()
        res.name = resname
        res.seqid = gemmi.SeqId(seqnum, " ")
        at = gemmi.Atom()
        at.name = atom_name
        at.element = gemmi.Element("Zn")
        at.pos = gemmi.Position(1.25, 2.50, 3.75)
        at.b_iso = 18.0
        res.add_atom(at)
        return res

    # 1. Fixed-width overflow guards: serial > 99999, seqnum > 9999 / < -999, len(resname) > 3, len(atom_name) > 4
    with pytest.raises(ValueError, match="serial"):
        _het_residues_to_pdbqt_block([("A", _make_metal_res("ZN", 100), "metal")], start_serial=100000)

    with pytest.raises(ValueError, match="sequence number"):
        _het_residues_to_pdbqt_block([("A", _make_metal_res("ZN", 10000), "metal")], start_serial=1)

    with pytest.raises(ValueError, match="sequence number"):
        _het_residues_to_pdbqt_block([("A", _make_metal_res("ZN", -1000), "metal")], start_serial=1)

    with pytest.raises(ValueError, match="residue name"):
        _het_residues_to_pdbqt_block([("A", _make_metal_res("ZN12", 100), "metal")], start_serial=1)

    with pytest.raises(ValueError, match="atom name"):
        _het_residues_to_pdbqt_block([("A", _make_metal_res("ZN", 100, atom_name="ZN123"), "metal")], start_serial=1)

    # 2. Multi-character chain IDs colliding with existing chain 'A' MUST remap deterministically without merging!
    remap_out: dict[str, str] = {}
    block, warns = _het_residues_to_pdbqt_block(
        [
            ("A", _make_metal_res("ZN", 501), "metal"),
            ("AA", _make_metal_res("ZN", 502), "metal"),
            ("AB", _make_metal_res("ZN", 503), "metal"),
        ],
        start_serial=10,
        existing_chains=["A"],
        chain_remap_out=remap_out,
    )
    lines = [ln for ln in block.splitlines() if ln.startswith("HETATM")]
    assert len(lines) == 3
    # Exact PDBQT chain column is index 21 (0-based)
    chain_cols = [ln[21] for ln in lines]
    assert chain_cols[0] == "A"
    assert len(set(chain_cols)) == 3, f"Multi-char chains collided into duplicate PDBQT chain IDs: {chain_cols}"
    assert remap_out == {"AA": chain_cols[1], "AB": chain_cols[2]}
    assert any("Remapped multi-character chain ID" in w for w in warns)

    # Verify strict PDBQT fixed-width column slices on every line
    for ln in lines:
        assert ln[0:6] == "HETATM"
        assert ln[17:20].strip() == "ZN"
        assert int(ln[22:26].strip()) in (501, 502, 503)
        assert float(ln[30:38].strip()) == pytest.approx(1.25)
        assert float(ln[38:46].strip()) == pytest.approx(2.50)
        assert float(ln[46:54].strip()) == pytest.approx(3.75)

    # 3. >62 distinct chains MUST fail cleanly with ValueError
    too_many = [f"C{i}" for i in range(63)]
    with pytest.raises(ValueError, match="at most 62"):
        _build_pdbqt_chain_map(too_many)


def test_prepare_receptor_unified_multichar_chain_remapping_e2e(tmp_path: Path) -> None:
    """End-to-end prepare_receptor() regression for multi-char chains: single 'AA' and colliding 'A'/'AA'/'AB'."""
    src_st = gemmi.read_structure(str(BENCHMARKS / "3HTB.cif"))
    src_chain = src_st[0][0]
    aa_residues = [r.clone() for r in src_chain if gemmi.find_tabulated_residue(r.name).is_amino_acid()][:15]
    assert len(aa_residues) == 15

    def _make_chain_with_zn(chain_name: str, x_shift: float) -> gemmi.Chain:
        ch = gemmi.Chain(chain_name)
        for res in aa_residues:
            rc = res.clone()
            for at in rc:
                at.pos = gemmi.Position(at.pos.x + x_shift, at.pos.y, at.pos.z)
            ch.add_residue(rc)
        # Place a catalytic ZN cleanly near the first residue CA
        ca = ch[0].find_atom("CA", "*")
        assert ca is not None
        zn_res = gemmi.Residue()
        zn_res.name = "ZN"
        zn_res.seqid = gemmi.SeqId(501, " ")
        zn_at = gemmi.Atom()
        zn_at.name = "ZN"
        zn_at.element = gemmi.Element("Zn")
        zn_at.pos = gemmi.Position(ca.pos.x + 2.1, ca.pos.y + 2.1, ca.pos.z)
        zn_at.b_iso = 15.0
        zn_res.add_atom(zn_at)
        ch.add_residue(zn_res)
        return ch

    # Scenario 1: Single multi-char chain 'AA' (15 polymer AAs + catalytic ZN)
    st_single = gemmi.Structure()
    st_single.name = "SYN_AA"
    st_single.cell = src_st.cell
    st_single.add_model(gemmi.Model("1"))
    st_single[0].add_chain(_make_chain_with_zn("AA", 0.0))
    cif_single = tmp_path / "single_aa.cif"
    st_single.make_mmcif_document().write_file(str(cif_single))

    res_single = prepare_receptor(
        receptor_input=cif_single,
        output_dir=tmp_path / "out_single_aa",
        ph=7.4,
        keep_metals=True,
    )
    assert res_single["pdbqt_chain_remap"] == {"AA": "A"}
    pdbqt_single = Path(res_single["outputs"]["receptor_rigid_pdbqt"]).read_text(encoding="utf-8")
    prot_chains_s = {ln[21] for ln in pdbqt_single.splitlines() if ln.startswith("ATOM  ")}
    zn_chains_s = {ln[21] for ln in pdbqt_single.splitlines() if ln.startswith("HETATM") and ln[17:20].strip() == "ZN"}
    assert prot_chains_s == {"A"}
    assert zn_chains_s == {"A"}, f"Protein chain {prot_chains_s} and ZN chain {zn_chains_s} split in PDBQT!"

    clean_cif_s = gemmi.read_structure(res_single["outputs"]["receptor_clean_cif"])
    cif_chains_s = {ch.name for ch in clean_cif_s[0]}
    assert cif_chains_s == {"A"}
    assert any(res.name == "ZN" for res in clean_cif_s[0]["A"])

    # Scenario 2: Colliding polymer chains 'A', 'AA', 'AB' (+ catalytic ZN each) — MUST NOT crash Meeko!
    st_collide = gemmi.Structure()
    st_collide.name = "SYN_COLLIDE"
    st_collide.cell = src_st.cell
    st_collide.add_model(gemmi.Model("1"))
    st_collide[0].add_chain(_make_chain_with_zn("A", 0.0))
    st_collide[0].add_chain(_make_chain_with_zn("AA", 60.0))
    st_collide[0].add_chain(_make_chain_with_zn("AB", 120.0))
    cif_collide = tmp_path / "collide_chains.cif"
    st_collide.make_mmcif_document().write_file(str(cif_collide))

    res_collide = prepare_receptor(
        receptor_input=cif_collide,
        output_dir=tmp_path / "out_collide",
        ph=7.4,
        keep_metals=True,
    )
    assert res_collide["pdbqt_chain_remap"] == {"AA": "B", "AB": "C"}
    pdbqt_col = Path(res_collide["outputs"]["receptor_rigid_pdbqt"]).read_text(encoding="utf-8")
    prot_chains_c = {ln[21] for ln in pdbqt_col.splitlines() if ln.startswith("ATOM  ")}
    zn_chains_c = {ln[21] for ln in pdbqt_col.splitlines() if ln.startswith("HETATM") and ln[17:20].strip() == "ZN"}
    assert prot_chains_c == {"A", "B", "C"}
    assert zn_chains_c == {"A", "B", "C"}

    clean_cif_c = gemmi.read_structure(res_collide["outputs"]["receptor_clean_cif"])
    assert {ch.name for ch in clean_cif_c[0]} == {"A", "B", "C"}
    for ch_id in ("A", "B", "C"):
        assert any(res.name == "ZN" for res in clean_cif_c[0][ch_id])

    # Scenario 3: Flexible sidechains under meeko>=0.9.0 MUST pass mk_prep and emit non-empty receptor_flex.pdbqt
    # on BOTH a normal 1-char chain (3HTB) AND a remapped multi-char chain (AA:3 -> A:3)!
    res_flex_std = prepare_receptor(
        receptor_input=BENCHMARKS / "3HTB.cif",
        output_dir=tmp_path / "out_flex_3htb",
        ph=7.4,
        flex_residues=["A:3"],
    )
    assert res_flex_std["flex_residues_applied"] == ["A:3"]
    flex_std_path = res_flex_std["outputs"]["receptor_flex_pdbqt"]
    assert flex_std_path is not None and Path(flex_std_path).is_file()
    flex_std_txt = Path(flex_std_path).read_text(encoding="utf-8")
    assert "BEGIN_RES" in flex_std_txt and "ROOT" in flex_std_txt and "BRANCH" in flex_std_txt

    res_flex_multi = prepare_receptor(
        receptor_input=cif_single,
        output_dir=tmp_path / "out_flex_aa",
        ph=7.4,
        keep_metals=True,
        flex_residues=["AA:3"],
    )
    assert res_flex_multi["pdbqt_chain_remap"] == {"AA": "A"}
    assert res_flex_multi["flex_residues_applied"] == ["A:3"]
    flex_multi_path = res_flex_multi["outputs"]["receptor_flex_pdbqt"]
    assert flex_multi_path is not None and Path(flex_multi_path).is_file()
    flex_multi_txt = Path(flex_multi_path).read_text(encoding="utf-8")
    assert "BEGIN_RES" in flex_multi_txt and "ROOT" in flex_multi_txt and "BRANCH" in flex_multi_txt
