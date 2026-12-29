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

    # Codex P1-4/P1-5/P1-6 regressions: duplicate chain IDs rejected, chain break reject policy, custom parent_id manifest
    with pytest.raises(ValueError, match="Duplicate sanitized protein chain ID"):
        eng.prepare_inputs(
            output_dir=tmp_path / "dup_chain",
            protein_sequences=[{"chain_id": "A!", "sequence": "MKTAY"}, {"chain_id": "A@", "sequence": "GAVLI"}],
            ligands=[{"id": "L1", "smiles": "CCO"}],
        )
    with pytest.raises(ValueError, match="Chain break policy"):
        eng.prepare_inputs(
            output_dir=tmp_path / "brk_reject",
            receptor_path=rec_1m17["outputs"]["receptor_clean_cif"],
            ligands=[{"id": "AQ4", "smiles": "CCO"}],
            on_chain_break="reject",
        )

    # Test real output parser on a genuine Boltz-2-layout output directory with custom parent_id manifest!
    pred_dir = tmp_path / "boltz_preds"
    pred_dir.mkdir()
    (pred_dir / "boltz2_job_manifest.json").write_text(
        json.dumps({"ligand_chain": "A", "parent_map": {"Compound_pyridine_p1_t1_s1": "CustomParent_Alpha"}}),
        encoding="utf-8",
    )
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
    assert parsed[0].parent_id == "CustomParent_Alpha"
    assert parsed[0].boltz2_affinity_pred == pytest.approx(-1.42)
    assert parsed[0].boltz2_affinity_prob == pytest.approx(0.91)
    assert parsed[0].boltz2_iptm == pytest.approx(0.87)
    assert parsed[0].sdf_path and Path(parsed[0].sdf_path).exists()
    # Explicit wrong ligand_chain="Z" MUST fail hard (NEVER silently grab an arbitrary chain's cofactor or emit empty sdf_path)!
    with pytest.raises(ValueError, match="ligand_chain"):
        eng.parse_outputs(pred_dir, ligand_chain="Z")

    # Remote bundle single-GPU 3080/4090 profile + SHA-256 verification & tamper detection!
    from figdock.jobs.compute_backend import verify_and_collect_remote_bundle

    b3080 = eng.export_remote_bundle(
        output_dir=tmp_path / "boltz_3080",
        receptor_path=BENCHMARKS / "3HTB.cif",
        ligands=[{"id": "JZ4", "smiles": "CCCc1ccccc1O"}],
        gpu_profile="rtx3080",
    )
    assert b3080["gpu_profile"] == "rtx3080"
    assert "max_split_size_mb:128" in Path(b3080["slurm_script"]).read_text(encoding="utf-8")
    assert Path(b3080["checksums_path"]).exists()
    out_fake = Path(b3080["bundle_dir"]) / "outputs" / "result.cif"
    out_fake.write_text("data_test\n", encoding="utf-8")
    coll = verify_and_collect_remote_bundle(b3080["bundle_dir"])
    assert coll["ok"] is True and coll["collected_count"] == 1
    # Tampering a staged input MUST fail checksum verification!
    first_in = Path(b3080["bundle_dir"]) / b3080["inputs"][0]
    first_in.write_text("CORRUPTED_TAMPER", encoding="utf-8")
    coll_bad = verify_and_collect_remote_bundle(b3080["bundle_dir"])
    assert coll_bad["ok"] is False and len(coll_bad["input_mismatches"]) == 1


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

    # Codex P0-1 regressions:
    # 1. RBFE requires receptor_path unless allow_solvent_only=True
    with pytest.raises(ValueError, match="requires `receptor_path`"):
        export_openfe_project(output_dir=tmp_path / "no_rec_fail", ligands=congeneric[:2])
    solv = export_openfe_project(
        output_dir=tmp_path / "solv_only",
        ligands=congeneric[:2],
        allow_solvent_only=True,
        topology="mst_cycle_closure",
    )
    assert solv["network_mode"] == "solvent_only_hydration"
    assert solv["planner_algorithm"] == "mst_cycle_closure"

    # 2. skip_red_alerts_in_scripts=True on a disconnecting RED bridge MUST fail closed!
    with pytest.raises(ValueError, match="disconnect"):
        export_openfe_project(
            output_dir=tmp_path / "ofe_disc",
            receptor_path=BENCHMARKS / "3HTB.cif",
            ligands=congeneric,
            topology="mst",
            skip_red_alerts_in_scripts=True,
        )

    res = export_openfe_project(
        output_dir=tmp_path / "ofe",
        receptor_path=BENCHMARKS / "3HTB.cif",
        ligands=congeneric,
        topology="mst",
    )
    assert res["network_mode"] == "rbfe"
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
    assert "--skip-red-alerts" not in slurm_txt
    assert "plan-rbfe-network" not in slurm_txt

    # Real subprocess execution of generated run_openfe_planned.py using lightweight gufe/openfe stubs!
    import os
    import subprocess
    import sys

    stub_dir = tmp_path / "py_stubs"
    (stub_dir / "openfe" / "protocols").mkdir(parents=True)
    (stub_dir / "gufe.py").write_text(
        "import json\n"
        "from pathlib import Path\n"
        "class Transformation:\n"
        "    def __init__(self, stateA, stateB, mapping, protocol, name):\n"
        "        self.name = name\n"
        "        self.payload = {'name': name, 'stateA': stateA.keys, 'stateB': stateB.keys, 'map_len': len(mapping.m)}\n"
        "    def to_json(self, path):\n"
        "        Path(path).write_text(json.dumps(self.payload), encoding='utf-8')\n",
        encoding="utf-8",
    )
    (stub_dir / "openfe" / "__init__.py").write_text(
        "class ProteinComponent:\n"
        "    @classmethod\n"
        "    def from_pdb_file(cls, p): return cls()\n"
        "    @classmethod\n"
        "    def from_pdbx_file(cls, p): return cls()\n"
        "class SolventComponent: pass\n"
        "class SmallMoleculeComponent:\n"
        "    @classmethod\n"
        "    def from_rdkit(cls, m, name=''): return cls()\n"
        "class LigandAtomMapping:\n"
        "    def __init__(self, componentA, componentB, componentA_to_componentB): self.m = componentA_to_componentB\n"
        "class ChemicalSystem:\n"
        "    def __init__(self, d): self.keys = sorted(d.keys())\n",
        encoding="utf-8",
    )
    (stub_dir / "openfe" / "protocols" / "__init__.py").write_text("", encoding="utf-8")
    (stub_dir / "openfe" / "protocols" / "openmm_rfe.py").write_text(
        "class RelativeHybridTopologyProtocol:\n"
        "    @classmethod\n"
        "    def default_settings(cls): return {}\n"
        "    def __init__(self, settings): pass\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(stub_dir) + os.pathsep + env.get("PYTHONPATH", "")
    # 1. Running with all planned edges produces exact 2 * len(edges) = 8 Transformation JSONs (complex + solvent!)
    p_ok = subprocess.run(
        [sys.executable, "run_openfe_planned.py"],
        cwd=res["project_dir"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_ok.returncode == 0, p_ok.stderr
    tx_files = list((Path(res["project_dir"]) / "gufe_transformations").glob("*.json"))
    assert len(tx_files) == 2 * len(res["edges"])
    # 2. Running with --skip-red-alerts on disconnected MST MUST fail closed (exit != 0)!
    p_disc = subprocess.run(
        [sys.executable, "run_openfe_planned.py", "--skip-red-alerts"],
        cwd=res["project_dir"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_disc.returncode != 0
    assert "disconnected" in (p_disc.stderr + p_disc.stdout).lower()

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
            "chai1_aggregate_score": 0.84,
            "gnina_cnn_score": 0.77,
            "cross_engine_rmsd_a": 1.12,
            "is_pareto_front": True,
            "consensus_rank_score": 0.95,
        },
        {
            "consensus_rank": 2,
            "ligand_id": "MISSING_FILE_POSE",
            "parent_id": "MISSING_PARENT",
            "engine": "vina",
            "sdf_path": str(tmp_path / "does_not_exist.sdf"),
            "vina_kcal_mol": -5.0,
            "pb_valid": False,
        },
    ]
    bundle = export_figmol_triage_bundle(
        output_dir=tmp_path / "triage_out",
        receptor_path=rec["outputs"]["receptor_clean_cif"],
        ranked_poses=poses,
        recipe_meta={"ph": 7.4, "engine": "vina"},
    )
    assert bundle["exported_count"] == 1
    # Codex P0-2: missing pose MUST be logged in skipped_poses[], never silently dropped!
    assert bundle["skipped_count"] == 1
    assert bundle["skipped_poses"][0]["ligand_id"] == "MISSING_FILE_POSE"
    # Codex P1-23: portable relative filenames inside figdock_scores.json (no Windows drive paths!)
    scores_doc = json.loads(Path(bundle["scores_json"]).read_text(encoding="utf-8"))
    assert "/" not in scores_doc["complexes"][0]["complex_cif"] and "\\" not in scores_doc["complexes"][0]["complex_cif"]
    sidecar = json.loads(Path(bundle["complexes"][0]["metrics_json"]).read_text(encoding="utf-8"))
    assert sidecar["chai1_aggregate_score"] == pytest.approx(0.84)
    assert sidecar["gnina_cnn_score"] == pytest.approx(0.77)
    assert sidecar["cross_engine_rmsd_a"] == pytest.approx(1.12)
    assert sidecar["engine"] == "vina"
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


def test_openfe_cycle_closure_audit_iso_charge_partitioning_and_ddg_hysteresis(tmp_path: Path) -> None:
    """Verify thermodynamic cycle-closure topology audit, automatic iso-charge sub-network partitioning, and ddG cycle hysteresis gate."""
    mixed_series = [
        # Iso-charge group Q=0 (4 congeneric phenols -> forms real closed 3/4-member cycles!)
        {"id": "N1_H", "smiles": "CCCc1ccccc1O"},
        {"id": "N2_Me", "smiles": "CCCc1ccc(C)cc1O"},
        {"id": "N3_F", "smiles": "CCCc1ccc(F)cc1O"},
        {"id": "N4_Cl", "smiles": "CCCc1ccc(Cl)cc1O"},
        # Iso-charge group Q=+1 (2 alkylammonium congeners -> clean 2-node iso-charge sub-network!)
        {"id": "P1_NH3", "smiles": "CCCc1ccc(C[NH3+])cc1O"},
        {"id": "P2_MeNH2", "smiles": "CCCc1ccc(C[NH2+]C)cc1O"},
        # Singleton charge group Q=-1 (MUST be isolated, ZERO forbidden Δq != 0 alchemical edges!)
        {"id": "M1_COO", "smiles": "CCCc1ccc(C(=O)[O-])cc1O"},
    ]

    # 1. Cycle-closure audit on iso-charge neutral series (`mst_cycle_closure`)
    cyc_res = export_openfe_project(
        output_dir=tmp_path / "ofe_cycles",
        receptor_path=BENCHMARKS / "3HTB.cif",
        ligands=mixed_series[:4],
        topology="mst_cycle_closure",
    )
    cca = cyc_res["cycle_closure_audit"]
    assert cca["is_connected"] is True
    assert cca["cycle_count"] >= 1
    assert cca["has_cycle_closure"] is True
    assert cca["ideal_3_or_4_cycle_count"] >= 1
    assert cca["nodes_in_cycles_ratio"] >= 0.75
    assert cyc_res["red_alert_count"] == 0

    # 2. Automatic iso-charge partitioning splits Q=0 & Q=+1 sub-networks and isolates Q=-1 singleton with 0 RED charge edges!
    part_res = export_openfe_project(
        output_dir=tmp_path / "ofe_partitioned",
        receptor_path=BENCHMARKS / "3HTB.cif",
        ligands=mixed_series,
        topology="mst_cycle_closure",
        partition_by_charge=True,
    )
    assert part_res["partition_by_charge"] is True
    assert part_res["red_alert_count"] == 0
    assert all(e["delta_charge"] == 0 for e in part_res["edges"])
    assert len(part_res["iso_charge_subnetworks"]) == 2
    sub_charges = {s["formal_charge"] for s in part_res["iso_charge_subnetworks"]}
    assert sub_charges == {0, 1}
    assert len(part_res["isolated_singletons"]) == 1
    assert part_res["isolated_singletons"][0]["ligand_id"] == "M1_COO"
    assert part_res["isolated_singletons"][0]["formal_charge"] == -1
    for sub in part_res["iso_charge_subnetworks"]:
        assert Path(sub["manifest_path"]).exists()
        assert Path(sub["svg_path"]).exists()
        assert (Path(sub["sub_dir"]) / "run_openfe_planned.py").exists()
    ET.fromstring(part_res["network_svg"])

    # 3. Pairwise ddG gather table cycle-closure hysteresis gate (PASS <= 1.0 kcal/mol vs FAIL > 1.0 kcal/mol!)
    good_ddg = tmp_path / "good_ddg.tsv"
    good_ddg.write_text(
        "ligand_a\tligand_b\tDDG (kcal/mol)\tuncertainty (kcal/mol)\n"
        "N1_H\tN2_Me\t-1.20\t0.15\n"
        "N2_Me\tN3_F\t0.50\t0.18\n"
        "N3_F\tN1_H\t0.80\t0.14\n",
        encoding="utf-8",
    )
    res_good = import_openfe_gather(good_ddg, max_cycle_error_kcal=1.0)
    assert res_good["report_type"] == "ddg"
    assert res_good["cycle_closure"]["cycle_count"] == 1
    assert res_good["cycle_closure"]["max_observed_hysteresis_kcal"] == pytest.approx(0.10, abs=1e-3)
    assert res_good["cycle_closure"]["all_cycles_pass"] is True
    assert not res_good["cycle_closure"]["warnings"]

    bad_ddg = tmp_path / "bad_ddg.tsv"
    bad_ddg.write_text(
        "ligand_a\tligand_b\tDDG (kcal/mol)\tuncertainty (kcal/mol)\n"
        "N1_H\tN2_Me\t-1.20\t0.15\n"
        "N2_Me\tN3_F\t0.50\t0.18\n"
        "N3_F\tN1_H\t2.50\t0.20\n",
        encoding="utf-8",
    )
    res_bad = import_openfe_gather(bad_ddg, max_cycle_error_kcal=1.0)
    assert res_bad["cycle_closure"]["all_cycles_pass"] is False
    assert res_bad["cycle_closure"]["max_observed_hysteresis_kcal"] == pytest.approx(1.80, abs=1e-3)
    assert len(res_bad["cycle_closure"]["warnings"]) == 1

    # 4. Real OpenFE `gather --report ddg` production headers (`ligand_i`, `ligand_j`, `DDG(i->j) (kcal/mol)`) + NaN quarantine + forward/reverse hysteresis!
    prod_ddg = tmp_path / "real_openfe_ddg.tsv"
    prod_ddg.write_text(
        "ligand_i\tligand_j\tDDG(i->j) (kcal/mol)\tuncertainty (kcal/mol)\n"
        "A\tB\t-1.20\t0.15\n"
        "B\tA\t2.80\t0.15\n"
        "B\tC\t0.50\t0.12\n"
        "C\tD\tNaN\t0.00\n",
        encoding="utf-8",
    )
    res_prod = import_openfe_gather(prod_ddg, max_cycle_error_kcal=1.0)
    assert res_prod["report_type"] == "ddg"
    assert len(res_prod["failed_rows"]) == 1
    assert len(res_prod["cycle_closure"]["forward_reverse_checks"]) == 1
    assert res_prod["cycle_closure"]["forward_reverse_checks"][0]["abs_hysteresis_kcal_mol"] == pytest.approx(1.60, abs=1e-3)
    assert res_prod["cycle_closure"]["all_cycles_pass"] is False

    # 5. Aggregate partitioned runner_script points to top-level runner and small 2-ligand sub-net uses --report ddg (not --report dg)
    assert Path(part_res["runner_script"]).parent == Path(part_res["project_dir"])
    sub_q1 = next(s for s in part_res["iso_charge_subnetworks"] if s["formal_charge"] == 1)
    q1_sh = (Path(sub_q1["sub_dir"]) / "run_openfe_local.sh").read_text(encoding="utf-8")
    assert "--report ddg" in q1_sh
    assert "openfe gather results/ --report dg" not in q1_sh

    # 6. Claude Slice A P0-2 regression: 4-node thermodynamic cycle (A-B-C-D-A) MUST order nodes cleanly without KeyError!
    quad_ddg = tmp_path / "quad_cycle_ddg.tsv"
    quad_ddg.write_text(
        "ligand_i\tligand_j\tDDG(i->j) (kcal/mol)\tuncertainty (kcal/mol)\n"
        "L1\tL2\t-1.00\t0.10\n"
        "L2\tL3\t-0.50\t0.10\n"
        "L3\tL4\t0.80\t0.10\n"
        "L4\tL1\t0.85\t0.10\n",
        encoding="utf-8",
    )
    res_quad = import_openfe_gather(quad_ddg, max_cycle_error_kcal=1.0)
    assert res_quad["cycle_closure"]["cycle_count"] == 1
    assert res_quad["cycle_closure"]["cycles"][0]["length"] == 4
    assert res_quad["cycle_closure"]["max_observed_hysteresis_kcal"] == pytest.approx(0.15, abs=1e-3)
    assert res_quad["cycle_closure"]["all_cycles_pass"] is True
    # Also verify _audit_cycle_closure populates all 4 edge_ids on a 4-cycle
    from figdock.science.openfe_bridge import _audit_cycle_closure

    q_audit = _audit_cycle_closure(
        [{"ligand_id": x} for x in ("L1", "L2", "L3", "L4")],
        [
            {"ligand_a": "L1", "ligand_b": "L2", "edge_id": "e1"},
            {"ligand_a": "L2", "ligand_b": "L3", "edge_id": "e2"},
            {"ligand_a": "L3", "ligand_b": "L4", "edge_id": "e3"},
            {"ligand_a": "L4", "ligand_b": "L1", "edge_id": "e4"},
        ],
    )
    assert q_audit["cycle_count"] == 1 and len(q_audit["cycles"][0]["edge_ids"]) == 4
