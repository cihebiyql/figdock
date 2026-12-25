"""Tests for Boltz-2 / Uni-Dock / Chai-1 / GNINA external CLI adapters, OpenFE RBFE bridge & FigMOL handoff."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

from figdock.engines.boltz2_engine import Boltz2Engine, validate_boltz2_yaml_schema
from figdock.engines.chai1_engine import Chai1Engine
from figdock.engines.gnina_ext_cli import GninaExternalCliEngine
from figdock.engines.unidock_engine import UniDockEngine
from figdock.science.figmol_handoff import export_figmol_triage_bundle
from figdock.science.openfe_bridge import export_openfe_project, import_openfe_gather
from figdock.science.receptor_prep import prepare_receptor

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"


def test_boltz2_yaml_compilation_schema_and_output_parsing(tmp_path: Path) -> None:
    eng = Boltz2Engine()
    st = eng.check_available()
    assert st.name == "boltz2"
    assert st.license.startswith("MIT")
    assert st.bundled is False

    # If unavailable locally, run_local MUST raise honestly — NEVER fabricate scores!
    if not st.available:
        with pytest.raises(RuntimeError, match="export_remote_bundle"):
            eng.run_local(output_dir=tmp_path / "fail_local", protein_sequences=[{"chain_id": "A", "sequence": "MKTAYIAK"}], ligands=[{"id": "L1", "smiles": "CCO"}])

    bundle = eng.export_remote_bundle(
        output_dir=tmp_path / "boltz_bundle",
        receptor_path=BENCHMARKS / "3HTB.cif",
        ligands=[{"id": "JZ4", "smiles": "CCCc1ccccc1O"}],
        pocket_contacts=[["A", 99], ["A", 102]],
        predict_affinity=True,
    )
    assert bundle["mode"] == "remote_bundle"
    assert Path(bundle["slurm_script"]).exists()
    yaml_path = Path(bundle["yaml_jobs"][0]["yaml_path"])
    doc = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert validate_boltz2_yaml_schema(doc) == []
    assert doc["properties"][0]["affinity"]["binder"] == bundle["yaml_jobs"][0]["ligand_chain"]
    assert doc["constraints"][0]["pocket"]["contacts"] == [["A", 99], ["A", 102]]

    # P0-5 regression: 1M17 (EGFR, auth_seq 672..995, 312 observed residues) MUST map pocket_residues to 1-based seq indices <= 312!
    rec_1m17 = prepare_receptor(receptor_input=BENCHMARKS / "1M17.cif", output_dir=tmp_path / "rec_1m17", ph=7.4)
    from figdock.science.pocket_box import box_from_residues

    b_1m17 = box_from_residues(rec_1m17["outputs"]["receptor_clean_cif"], "A:766,A:769,A:831", padding_a=4.0)
    bundle_1m17 = eng.export_remote_bundle(
        output_dir=tmp_path / "boltz_1m17",
        receptor_path=rec_1m17["outputs"]["receptor_clean_cif"],
        ligands=[{"id": "AQ4", "smiles": "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC"}],
        pocket_residues=b_1m17.pocket_residues,
        predict_affinity=True,
    )
    doc_1m17 = yaml.safe_load(Path(bundle_1m17["yaml_jobs"][0]["yaml_path"]).read_text(encoding="utf-8"))
    assert validate_boltz2_yaml_schema(doc_1m17) == []
    seq_len_a = len(doc_1m17["sequences"][0]["protein"]["sequence"])
    assert seq_len_a == 312
    contacts_1m17 = doc_1m17["constraints"][0]["pocket"]["contacts"]
    assert contacts_1m17 and all(1 <= c[1] <= seq_len_a for c in contacts_1m17)

    # Test real output parser on a genuine Boltz-2-layout output directory (using real 3HTB.cif + sidecar JSONs)
    pred_dir = tmp_path / "boltz_preds"
    pred_dir.mkdir()
    (pred_dir / "boltz2_Compound_pyridine_p1_t1_s1_model_0.cif").write_bytes((BENCHMARKS / "3HTB.cif").read_bytes())
    (pred_dir / "confidence_boltz2_Compound_pyridine_p1_t1_s1_model_0.json").write_text(
        json.dumps({"iptm": 0.87, "ptm": 0.91, "confidence_score": 0.88, "complex_plddt": 0.92}),
        encoding="utf-8",
    )
    (pred_dir / "affinity_boltz2_Compound_pyridine_p1_t1_s1.json").write_text(
        json.dumps({"affinity_pred_value": -1.42, "affinity_probability_binary": 0.91}),
        encoding="utf-8",
    )
    parsed = eng.parse_outputs(pred_dir)
    assert len(parsed) == 1
    # P1-11 regression: parent_id must NOT truncate at '_p' inside 'Compound_pyridine'!
    assert parsed[0].parent_id == "Compound_pyridine"
    assert parsed[0].boltz2_affinity_pred == pytest.approx(-1.42)
    assert parsed[0].boltz2_affinity_prob == pytest.approx(0.91)
    assert parsed[0].boltz2_iptm == pytest.approx(0.87)
    assert parsed[0].sdf_path and Path(parsed[0].sdf_path).exists()


def test_unidock_chai1_and_gnina_honest_availability_and_protenix_guard(tmp_path: Path) -> None:
    unidock = UniDockEngine()
    u_st = unidock.check_available()
    assert u_st.license == "Apache-2.0"
    assert u_st.bundled is False
    if not u_st.available:
        with pytest.raises(RuntimeError, match="not installed locally"):
            unidock.run_local(
                receptor_pdbqt=tmp_path / "none.pdbqt",
                ligand_files=[],
                box_center=[0, 0, 0],
                box_size=[20, 20, 20],
                output_dir=tmp_path / "u_out",
            )

    chai = Chai1Engine()
    c_st = chai.check_available()
    assert c_st.license.startswith("Apache-2.0")
    assert c_st.supports_local is False
    assert c_st.supports_remote_bundle is True
    # Hard policy block on proprietary Protenix-v2 weights
    with pytest.raises(PermissionError, match="WEIGHTS-PROTENIX-V2"):
        chai.prepare_inputs(
            output_dir=tmp_path / "c_bad",
            protein_sequences=[{"chain_id": "A", "sequence": "MKTAY"}],
            ligands=[{"id": "L1", "smiles": "CCO"}],
            model_tag="protenix-v2",
        )
    c_bundle = chai.export_remote_bundle(
        output_dir=tmp_path / "chai_bundle",
        protein_sequences=[{"chain_id": "A", "sequence": "MKTAYIAKQRQ"}],
        ligands=[{"id": "JZ4", "smiles": "CCCc1ccccc1O"}],
    )
    assert c_bundle["mode"] == "remote_bundle"
    assert Path(c_bundle["fasta_jobs"][0]["fasta_path"]).exists()

    gnina = GninaExternalCliEngine()
    g_st = gnina.check_available()
    assert g_st.bundled is False
    assert "ZERO bundling" in g_st.license
    if not g_st.available:
        with pytest.raises(RuntimeError, match="never bundles gnina"):
            gnina.run_local(
                receptor_path=tmp_path / "r.pdb",
                ligand_sdf=tmp_path / "l.sdf",
                box_center=[0, 0, 0],
                box_size=[20, 20, 20],
                output_dir=tmp_path / "g_out",
            )


def test_openfe_bridge_five_congeneric_ligands_charge_red_light_and_gather_import(tmp_path: Path) -> None:
    # 5 congeneric phenol/benzamide analogs, with 1 positively charged alkylamine variant (Q = +1)
    # MUST trigger RED alert (`NET_CHARGE_CHANGE`) and emit valid XML SVG + openfe_project/ bundle!
    congeneric = [
        {"id": "LEAD_01_neutral", "smiles": "CCCc1ccccc1O"},
        {"id": "LEAD_02_Me", "smiles": "CCCc1ccc(C)cc1O"},
        {"id": "LEAD_03_F", "smiles": "CCCc1ccc(F)cc1O"},
        {"id": "LEAD_04_Cl", "smiles": "CCCc1ccc(Cl)cc1O"},
        {"id": "LEAD_05_charged", "smiles": "CCCc1ccc(C[NH3+])cc1O"},
    ]

    res = export_openfe_project(
        output_dir=tmp_path / "ofe",
        receptor_path=BENCHMARKS / "3HTB.cif",
        ligands=congeneric,
        topology="mst",
    )
    assert res["has_red_light_alerts"] is True
    assert res["red_alert_count"] >= 1
    assert any(a["code"] == "NET_CHARGE_CHANGE" for a in res["red_alerts"])
    assert len(res["nodes"]) == 5
    assert len(res["edges"]) == 4
    # P0-2 regression: honest mapper reporting + real 3D MCS core alignment on SMILES-derived ligands!
    assert res["active_mapper"] in ("kartograf", "rdkit_2d_mcs_fallback")
    if not res["ecosystem"]["kartograf"]["installed"]:
        assert res["active_mapper"] == "rdkit_2d_mcs_fallback"
        assert res["kartograf_invoked"] is False
    assert all(n["aligned_to_reference"] for n in res["nodes"])
    assert all(len(e["componentA_to_componentB"]) >= 6 for e in res["edges"])

    # P0-3 regression: cluster scripts execute FigDock's EXACT planned network via run_openfe_planned.py!
    assert Path(res["runner_script"]).exists()
    slurm_txt = Path(res["slurm_script"]).read_text(encoding="utf-8")
    assert "run_openfe_planned.py" in slurm_txt
    assert "plan-rbfe-network" not in slurm_txt

    # Validate SVG is strictly well-formed XML
    svg_root = ET.fromstring(res["network_svg"])
    assert svg_root.tag.endswith("svg")
    assert Path(res["slurm_script"]).exists()
    assert Path(res["local_script"]).exists()
    assert Path(res["ligands_sdf"]).exists()
    assert Path(res["manifest_path"]).exists()

    # P1-9 regression: real `openfe gather --report dg` header `DG(MLE) (kcal/mol)` parses cleanly, and 0-row table raises!
    gather_tsv = tmp_path / "openfe_gather_dg.tsv"
    gather_tsv.write_text(
        "ligand\tDG(MLE) (kcal/mol)\tuncertainty (kcal/mol)\n"
        "LEAD_01_neutral\t-8.42\t0.21\n"
        "LEAD_03_F\t-9.15\t0.18\n"
        "LEAD_02_Me\t-8.80\t0.24\n",
        encoding="utf-8",
    )
    imp = import_openfe_gather(gather_tsv)
    assert imp["count"] == 3
    assert imp["predictions"][0]["ligand_id"] == "LEAD_03_F"
    assert imp["predictions"][0]["dg_kcal_mol"] == pytest.approx(-9.15)

    bad_tsv = tmp_path / "empty_bad.tsv"
    bad_tsv.write_text("colA\tcolB\nfoo\tbar\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No valid OpenFE gather rows"):
        import_openfe_gather(bad_tsv)


def test_figmol_handoff_bundle_and_csv_formula_neutralization(tmp_path: Path) -> None:
    rec = prepare_receptor(receptor_input=BENCHMARKS / "3HTB.cif", output_dir=tmp_path / "rec", ph=7.4)
    jz4 = next(x for x in rec["extracted_ligands"] if x["resname"] == "JZ4")

    poses = [
        {
            "consensus_rank": 1,
            "ligand_id": "=CMD|' /C calc'!A0",  # Deliberate CSV formula injection payload!
            "parent_id": "JZ4",
            "engine": "vina",
            "sdf_path": jz4["sdf_path"],
            "vina_kcal_mol": -6.85,
            "pb_valid": True,
            "pb_pass_ratio": 1.0,
            "pb_failed_checks": [],
            "interface_hbonds": 2,
            "buried_dsasa_a2": 210.0,
            "is_pareto_front": True,
            "consensus_rank_score": 0.95,
        }
    ]
    bundle = export_figmol_triage_bundle(
        output_dir=tmp_path / "triage_out",
        receptor_path=rec["outputs"]["receptor_clean_cif"],
        ranked_poses=poses,
        recipe_meta={"ph": 7.4, "engine": "vina"},
    )
    assert bundle["exported_count"] == 1
    assert Path(bundle["complexes"][0]["complex_cif"]).exists()
    assert Path(bundle["complexes"][0]["metrics_json"]).exists()
    assert Path(bundle["recipe_yaml"]).exists()
    assert Path(bundle["methods_txt"]).exists()
    ET.fromstring(bundle["sar_svg"])

    # Verify CSV formula injection is neutralized with leading apostrophe while negative float -6.85 stays unquoted
    csv_txt = Path(bundle["leaderboard_csv"]).read_text(encoding="utf-8")
    assert "'=CMD|" in csv_txt
    assert "-6.85" in csv_txt
    assert "'-6.85" not in csv_txt


def test_openfe_sdf_name_sanitization_and_dedup_matches_edges(tmp_path: Path) -> None:
    """SDF `_Name` with spaces/punctuation or duplicates MUST be synced into `ligands_aligned.sdf` so `run_openfe_planned.py` never hits KeyError."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    specs = [
        ("Lead #1", "CCCc1ccccc1O"),
        ("Lead #2 (F)", "CCCc1ccc(F)cc1O"),
        ("Lead #1", "CCCc1ccc(Cl)cc1O"),  # Deliberate duplicate after sanitization!
    ]
    sdf_paths: list[Path] = []
    for idx, (raw_name, smi) in enumerate(specs, start=1):
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        params = AllChem.ETKDGv3()
        params.randomSeed = 100 + idx
        assert AllChem.EmbedMolecule(mol, params) >= 0
        mol.SetProp("_Name", raw_name)
        p = tmp_path / f"input_{idx}.sdf"
        w = Chem.SDWriter(str(p))
        w.write(mol)
        w.close()
        sdf_paths.append(p)

    res = export_openfe_project(
        output_dir=tmp_path / "ofe_sdf_names",
        receptor_path=BENCHMARKS / "3HTB.cif",
        ligand_sdf_paths=sdf_paths,
        topology="mst",
    )
    aligned_mols = [m for m in Chem.SDMolSupplier(res["ligands_sdf"], removeHs=False, sanitize=True) if m is not None]
    sdf_names = [m.GetProp("_Name") for m in aligned_mols]
    node_ids = [n["ligand_id"] for n in res["nodes"]]

    assert len(sdf_names) == 3
    assert len(set(sdf_names)) == 3
    assert sdf_names == node_ids
    assert set(sdf_names) == {"Lead_1", "Lead_2_F", "Lead_1_2"}

    manifest = json.loads(Path(res["manifest_path"]).read_text(encoding="utf-8"))
    sdf_name_set = set(sdf_names)
    for edge in manifest["edges"]:
        assert edge["ligand_a"] in sdf_name_set
        assert edge["ligand_b"] in sdf_name_set
