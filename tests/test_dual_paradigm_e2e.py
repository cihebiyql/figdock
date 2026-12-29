"""End-to-end Dual-Paradigm (Vina + Boltz-2) sealed remote_bundle回流 -> scale-separated Pareto -> read-only FigMOL + AssayLink tests.

Exercises the exact production code paths on CPU without fabricating unavailable GPU runs:
  1. Live AutoDock Vina 1.2.7 local docking on 3HTB congeneric series.
  2. Production `Boltz2Engine.export_remote_bundle()` (rtx4090 profile + `checksums.sha256`).
  3. Realistic rotated/translated Boltz-2 complex `.cif` + `confidence_*.json` + `affinity_*.json` outputs.
  4. SHA-256 checksum integrity verification (`outputs/outputs.sha256`) + 4 tamper negative tests via CLI `figdock collect-bundle --require-seal`:
     - missing seal -> REJECTED (exit 1)
     - 1-byte tampered output JSON -> REJECTED (exit 1)
     - rogue unsealed output file -> REJECTED (exit 1)
     - tampered input YAML -> REJECTED (exit 1)
  5. Valid sealed bundle -> `FigDockEngine.ingest_remote_bundle(..., require_output_seal=True)` (immutable `outputs/`!)
     -> Kabsch Cα-aligned Dual-Paradigm Consensus + Engine-Balanced Scale-Separated Pareto ranking.
  6. Read-only cross-repo verification against BOTH `FigMOL Studio` (`triage_folder`) and `AssayLink` (`calibrate_dry_wet_sar`).
"""

from __future__ import annotations

import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import gemmi
import numpy as np
import pytest
from fastapi.testclient import TestClient
from rdkit import Chem
from typer.testing import CliRunner

from figdock.cli import app as cli_app
from figdock.compat import safe_read_sdf
from figdock.engine import FigDockEngine
from figdock.jobs.compute_backend import seal_remote_bundle_outputs, verify_and_collect_remote_bundle
from figdock.server.app import create_app

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
FIGMOL_PYTHON = Path(__file__).resolve().parents[2] / "figmol" / ".venv" / "Scripts" / "python.exe"


def _build_rotated_boltz2_complex_cif(
    receptor_cif: Path,
    pose_sdf: Path,
    out_cif: Path,
    ligand_chain: str,
    rot: np.ndarray,
    shift: np.ndarray,
    jitter_xyz: np.ndarray,
) -> None:
    """Create a realistic Boltz-2 output complex mmCIF in a rotated/translated coordinate frame with 1-based numbering."""
    st = gemmi.read_structure(str(receptor_cif))
    for chain in st[0]:
        seq_counter = 1
        for res in chain:
            if gemmi.find_tabulated_residue(res.name).is_amino_acid():
                res.seqid = gemmi.SeqId(seq_counter, " ")
                seq_counter += 1
            for atom in res:
                pt = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=float)
                npt = pt @ rot.T + shift
                atom.pos = gemmi.Position(float(npt[0]), float(npt[1]), float(npt[2]))

    mols = safe_read_sdf(pose_sdf, remove_hs=False, sanitize=True)
    mol = next(m for m in mols if m is not None)
    mol_nh = Chem.RemoveHs(mol)
    conf = mol_nh.GetConformer()

    lig_chain_obj = gemmi.Chain(ligand_chain)
    lig_res = gemmi.Residue()
    lig_res.name = "LIG"
    lig_res.seqid = gemmi.SeqId(1, " ")
    elem_counts: dict[str, int] = {}
    for ai in range(mol_nh.GetNumAtoms()):
        sym = mol_nh.GetAtomWithIdx(ai).GetSymbol()
        elem_counts[sym] = elem_counts.get(sym, 0) + 1
        p = conf.GetAtomPosition(ai)
        pt = np.array([p.x, p.y, p.z], dtype=float)
        npt = pt @ rot.T + shift + jitter_xyz
        at = gemmi.Atom()
        at.name = f"{sym}{elem_counts[sym]}"[:4]
        at.element = gemmi.Element(sym)
        at.pos = gemmi.Position(float(npt[0]), float(npt[1]), float(npt[2]))
        at.occ = 1.0
        at.b_iso = 15.0
        lig_res.add_atom(at)
    lig_chain_obj.add_residue(lig_res)
    st[0].add_chain(lig_chain_obj)
    out_cif.parent.mkdir(parents=True, exist_ok=True)
    st.make_mmcif_document().write_file(str(out_cif))


def test_host_independent_remote_bundle_security_containment_and_immutability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Host-independent (no Vina binary required!) security, strict containment, malformed-seal, repeat-ingest & multi-engine immutability tests."""
    eng = FigDockEngine(work_dir=tmp_path / "sec_ws")
    runner = CliRunner()
    try:
        # Even if FIGDOCK_ALLOWED_ROOTS includes parent dir, bundle containment MUST stay strictly inside bundle/outputs!
        monkeypatch.setenv("FIGDOCK_ALLOWED_ROOTS", str(tmp_path.parent))

        # 1. Export Chai-1 remote bundle & verify non-mutating sealed ingestion!
        chai_bundle = eng.chai1.export_remote_bundle(
            output_dir=eng.work_dir / "chai_b",
            protein_sequences=[{"chain_id": "A", "sequence": "MKTAYIAKQRQ"}],
            ligands=[{"id": "JZ4", "smiles": "CCCc1ccccc1O"}],
        )
        c_dir = Path(chai_bundle["bundle_dir"])
        c_out = c_dir / "outputs" / "JZ4"
        c_out.mkdir(parents=True, exist_ok=True)
        (c_out / "pred.model_idx_0.cif").write_bytes((BENCHMARKS / "3HTB.cif").read_bytes())
        (c_out / "scores.model_idx_0.json").write_text(json.dumps({"aggregate_score": 0.86, "iptm": 0.89}), encoding="utf-8")
        seal_remote_bundle_outputs(c_dir)

        # Session-relative path works cleanly via FastAPI `/api/bundles/collect`!
        app = create_app(engine=eng, session_token="tok-host-indep")
        client = TestClient(app)
        r1 = client.post(
            "/api/bundles/collect",
            headers={"X-FigDock-Token": "tok-host-indep"},
            json={"bundle_dir": "chai_b", "require_output_seal": True, "merge_into_session": True},
        )
        assert r1.status_code == 200, r1.text
        b1 = r1.json()
        assert b1["added_pose_count"] == 1 and b1["duplicate_skipped_count"] == 0
        # Claude P0-1 regression: untrusted bundle directory is NEVER written to; snapshot & parsed poses live under work_dir/ingested_bundles!
        assert not (c_dir / "_parsed_poses").exists()
        assert Path(b1["extract_dir"]).resolve().is_relative_to((eng.work_dir / "ingested_bundles").resolve())
        # Claude Slice A P0-1 regression: Slurm tee log writes to bundle root (NEVER inside sealed `outputs/`!)
        slurm_txt = (c_dir / "run_slurm.sh").read_text(encoding="utf-8")
        assert 'tee -a "slurm-${SLURM_JOB_ID:-local}.log"' in slurm_txt
        assert 'outputs/slurm-' not in slurm_txt
        # Sealed outputs/ remains 100% immutable after Chai-1 ingestion!
        assert verify_and_collect_remote_bundle(c_dir, require_output_seal=True)["ok"] is True

        # Claude Slice A P1-2 regression: missing/invalid schema or empty input_sha256 MUST fail closed!
        man_p = c_dir / "bundle_manifest.json"
        orig_man = man_p.read_text(encoding="utf-8")
        bad_schema = json.loads(orig_man)
        bad_schema["schema"] = "figdock.remote_bundle.v1"
        man_p.write_text(json.dumps(bad_schema), encoding="utf-8")
        with pytest.raises(ValueError, match="Unsupported or missing bundle schema"):
            verify_and_collect_remote_bundle(c_dir, require_output_seal=True)
        bad_hashes = json.loads(orig_man)
        bad_hashes["input_sha256"] = {}
        man_p.write_text(json.dumps(bad_hashes), encoding="utf-8")
        with pytest.raises(ValueError, match="input_sha256"):
            verify_and_collect_remote_bundle(c_dir, require_output_seal=True)
        man_p.write_text(orig_man, encoding="utf-8")

        # Repeat ingestion reports duplicate_skipped_count=1 and added_pose_count=0!
        r2 = client.post(
            "/api/bundles/collect",
            headers={"X-FigDock-Token": "tok-host-indep"},
            json={"bundle_dir": "chai_b", "require_output_seal": True, "merge_into_session": True},
        )
        assert r2.status_code == 200
        assert r2.json()["added_pose_count"] == 0 and r2.json()["duplicate_skipped_count"] == 1

        # 2. Malformed seal entry & directory-target entry fail cleanly via CLI exit 1 (no traceback!)
        seal_f = c_dir / "outputs" / "outputs.sha256"
        orig_seal = seal_f.read_text(encoding="utf-8")
        seal_f.write_text("not_a_valid_hash  outputs/JZ4\n", encoding="utf-8")
        cli_bad = runner.invoke(cli_app, ["collect-bundle", str(c_dir), "--require-seal"])
        assert cli_bad.exit_code == 1
        assert "malformed_seal_entry" in cli_bad.stdout
        seal_f.write_text(f"{'a' * 64}  outputs/JZ4\n", encoding="utf-8")
        cli_dir_entry = runner.invoke(cli_app, ["collect-bundle", str(c_dir), "--require-seal"])
        assert cli_dir_entry.exit_code == 1
        assert "missing_or_not_regular_file" in cli_dir_entry.stdout
        seal_f.write_text(orig_seal, encoding="utf-8")

        # 3. Manifest with `outputs_dir = "."` or `"inputs"` is strictly rejected!
        man_p = c_dir / "bundle_manifest.json"
        orig_man = man_p.read_text(encoding="utf-8")
        bad_m = json.loads(orig_man)
        bad_m["outputs_dir"] = "."
        man_p.write_text(json.dumps(bad_m), encoding="utf-8")
        v_dot = verify_and_collect_remote_bundle(c_dir, require_output_seal=True)
        assert v_dot["ok"] is False and any("unsafe_outputs_dir" in m["reason"] for m in v_dot["output_mismatches"])
        bad_m["outputs_dir"] = "inputs"
        man_p.write_text(json.dumps(bad_m), encoding="utf-8")
        v_inp = verify_and_collect_remote_bundle(c_dir, require_output_seal=True)
        assert v_inp["ok"] is False and any("unsafe_outputs_dir" in m["reason"] for m in v_inp["output_mismatches"])
        man_p.write_text(orig_man, encoding="utf-8")

        # 4. Sealed bundle with 0 parseable poses MUST fail closed on ingestion!
        empty_b = eng.boltz2.export_remote_bundle(
            output_dir=eng.work_dir / "zero_pose_b",
            protein_sequences=[{"chain_id": "A", "sequence": "MKTAYIAKQRQ"}],
            ligands=[{"id": "L1", "smiles": "CCO"}],
        )
        zb = Path(empty_b["bundle_dir"])
        (zb / "outputs" / "notes.txt").write_text("no cif outputs here\n", encoding="utf-8")
        seal_remote_bundle_outputs(zb)
        with pytest.raises(ValueError, match="0 parseable poses"):
            eng.ingest_remote_bundle(zb, require_output_seal=True)
    finally:
        eng.close()


def test_full_dual_paradigm_sealed_remote_bundle_consensus_and_cross_suite_e2e(tmp_path: Path) -> None:
    eng = FigDockEngine(work_dir=tmp_path / "e2e_ws")
    if not eng.vina.check_available().available:
        eng.close()
        pytest.skip("AutoDock Vina not installed locally")

    try:
        # 1. Prep 3HTB receptor + 4 congeneric ligands
        rec = eng.run_prepare_receptor(benchmark_id="3HTB", ph=7.4)
        ligs_smi = (
            "CCCc1ccccc1O JZ4_native\n"
            "CCCCc1ccccc1O JZ4_butyl\n"
            "CCCc1ccc(F)cc1O JZ4_4F\n"
            "CCCc1ccc(Cl)cc1O JZ4_4Cl\n"
        )
        eng.run_prepare_ligands(
            smiles_text=ligs_smi,
            ph=7.4,
            enumerate_protonation=False,
            enumerate_tautomers=False,
            enumerate_stereoisomers=False,
            seed=42,
        )

        # 2. Run REAL local AutoDock Vina 1.2.7
        vina_job = eng.submit_docking_job(
            engine="vina",
            backend_mode="local",
            exhaustiveness=6,
            num_modes=3,
            seed=42,
            run_sync=True,
        )
        assert vina_job["status"] == "done"
        assert len(eng.last_poses) >= 4
        best_vina_by_parent: dict[str, dict] = {}
        for p in eng.last_poses:
            pid = str(p["parent_id"])
            if pid not in best_vina_by_parent or float(p["vina_kcal_mol"]) < float(best_vina_by_parent[pid]["vina_kcal_mol"]):
                best_vina_by_parent[pid] = p

        # 3. Export real Boltz-2 remote_bundle inside session workspace
        bundle_dir = eng.work_dir / "boltz2_remote_return"
        boltz_job = eng.submit_docking_job(
            engine="boltz2",
            backend_mode="remote_bundle",
            gpu_profile="rtx4090",
            output_dir=bundle_dir.parent / "run_boltz2",
            run_sync=True,
        )
        assert boltz_job["status"] == "exported_remote"
        actual_bundle_dir = Path(boltz_job["result"]["bundle_dir"])
        outputs_dir = actual_bundle_dir / "outputs"
        lig_chain = boltz_job["result"]["yaml_jobs"][0]["ligand_chain"]

        # 4. Populate realistic Boltz-2 outputs in a rotated/translated coordinate frame (testing Kabsch alignment!)
        theta = np.deg2rad(72.0)
        rot = np.array([[np.cos(theta), -np.sin(theta), 0.0], [np.sin(theta), np.cos(theta), 0.0], [0.0, 0.0, 1.0]])
        shift = np.array([31.5, -18.2, 24.0], dtype=float)
        boltz_aff_map = {
            "JZ4_butyl": (-1.65, 0.94, 0.91),
            "JZ4_native": (-1.35, 0.91, 0.89),
            "JZ4_4F": (-0.85, 0.82, 0.86),
            "JZ4_4Cl": (-0.45, 0.68, 0.83),
        }
        for yj in boltz_job["result"]["yaml_jobs"]:
            lid = yj["ligand_id"]
            pid = yj["parent_id"]
            aff_v, aff_p, iptm_v = boltz_aff_map[pid]
            stem = f"boltz2_{lid}_model_0"
            _build_rotated_boltz2_complex_cif(
                receptor_cif=Path(rec["outputs"]["receptor_clean_cif"]),
                pose_sdf=Path(best_vina_by_parent[pid]["sdf_path"]),
                out_cif=outputs_dir / f"{stem}.cif",
                ligand_chain=lig_chain,
                rot=rot,
                shift=shift,
                jitter_xyz=np.array([0.12, -0.08, 0.05], dtype=float),
            )
            (outputs_dir / f"confidence_{stem}.json").write_text(
                json.dumps({"iptm": iptm_v, "ptm": 0.92, "confidence_score": iptm_v, "complex_plddt": 0.93}),
                encoding="utf-8",
            )
            (outputs_dir / f"affinity_boltz2_{lid}.json").write_text(
                json.dumps({"affinity_pred_value": aff_v, "affinity_probability_binary": aff_p}),
                encoding="utf-8",
            )

        runner = CliRunner()

        # 5a. NEGATIVE TEST 1: Missing outputs/outputs.sha256 seal MUST be rejected under --require-seal!
        cli_no_seal = runner.invoke(cli_app, ["collect-bundle", str(actual_bundle_dir), "--require-seal"])
        assert cli_no_seal.exit_code == 1
        assert "missing_output_seal" in cli_no_seal.stdout

        # Seal outputs cleanly using production seal helper
        seal_info = seal_remote_bundle_outputs(actual_bundle_dir)
        assert seal_info["sealed_count"] == 12  # 4 ligands * (cif + confidence + affinity)

        # 5b. NEGATIVE TEST 2: 1-byte tamper in outputs JSON MUST be 100% intercepted!
        first_aff = sorted(outputs_dir.glob("affinity_*.json"))[0]
        orig_aff_bytes = first_aff.read_bytes()
        first_aff.write_bytes(orig_aff_bytes + b" ")
        cli_tamper_out = runner.invoke(cli_app, ["collect-bundle", str(actual_bundle_dir), "--require-seal"])
        assert cli_tamper_out.exit_code == 1
        assert "sha256_mismatch" in cli_tamper_out.stdout
        with pytest.raises(ValueError, match="verification FAILED"):
            eng.ingest_remote_bundle(actual_bundle_dir, require_output_seal=True)
        first_aff.write_bytes(orig_aff_bytes)  # restore clean sealed bytes

        # 5c. NEGATIVE TEST 3: Rogue unsealed file dropped inside outputs/ MUST be 100% intercepted!
        rogue_f = outputs_dir / "rogue_unsealed.json"
        rogue_f.write_text('{"injected": true}\n', encoding="utf-8")
        cli_rogue = runner.invoke(cli_app, ["collect-bundle", str(actual_bundle_dir), "--require-seal"])
        assert cli_rogue.exit_code == 1
        assert "unsealed_output_file" in cli_rogue.stdout
        rogue_f.unlink()

        # 5d. NEGATIVE TEST 4: Tampered staged input YAML MUST be 100% intercepted!
        first_in = actual_bundle_dir / boltz_job["result"]["inputs"][0]
        orig_in_bytes = first_in.read_bytes()
        first_in.write_bytes(orig_in_bytes + b"\n# tamper\n")
        cli_tamper_in = runner.invoke(cli_app, ["collect-bundle", str(actual_bundle_dir), "--require-seal"])
        assert cli_tamper_in.exit_code == 1
        assert "input_mismatches" in cli_tamper_in.stdout
        first_in.write_bytes(orig_in_bytes)  # restore clean input

        # 6. POSITIVE SEAL CHECK + PRODUCTION INGESTION (via CLI + FastAPI `/api/bundles/collect`!)
        cli_ok = runner.invoke(cli_app, ["collect-bundle", str(actual_bundle_dir), "--require-seal"])
        assert cli_ok.exit_code == 0, cli_ok.stdout
        cli_payload = json.loads(cli_ok.stdout)
        assert cli_payload["ok"] is True and cli_payload["output_seal_verified"] is True

        app = create_app(engine=eng, session_token="tok-dual-e2e")
        client = TestClient(app)
        # Workspace jail check: bundle outside session work_dir -> HTTP 403
        r_jail = client.post(
            "/api/bundles/collect",
            headers={"X-FigDock-Token": "tok-dual-e2e"},
            json={"bundle_dir": str(tmp_path.parent / "escaped_bundle"), "require_output_seal": True},
        )
        assert r_jail.status_code == 403

        r_ing = client.post(
            "/api/bundles/collect",
            headers={"X-FigDock-Token": "tok-dual-e2e"},
            json={"bundle_dir": str(actual_bundle_dir), "require_output_seal": True, "merge_into_session": True},
        )
        assert r_ing.status_code == 200, r_ing.text
        ing_body = r_ing.json()
        assert ing_body["output_seal_verified"] is True
        assert ing_body["ingested_pose_count"] == 4

        # CRITICAL IMMUTABILITY CHECK: re-verifying the sealed bundle AFTER ingestion MUST STILL PASS 100%!
        reverify = verify_and_collect_remote_bundle(actual_bundle_dir, require_output_seal=True)
        assert reverify["ok"] is True and reverify["output_seal_verified"] is True

        # 7. Scale-Separated Dual-Paradigm Consensus & Pareto Frontier across BOTH Vina + Boltz-2!
        ranked = eng.run_validate_and_rank(hard_pb_gate=True, max_poses_to_bust=20)
        engines_present = {r["engine"] for r in ranked["ranked_poses"]}
        assert engines_present == {"vina", "boltz2"}
        # Balanced engine weights: Vina=3.0 == Boltz-2(2.0+1.0)
        mw = ranked["metric_weights"]
        assert mw["vina_kcal_mol"] == pytest.approx(3.0)
        assert mw["boltz2_affinity_pred"] + mw["boltz2_affinity_prob"] == pytest.approx(3.0)
        # Strict unit separation: NO row may ever blend Vina and Boltz-2 raw scores
        for row in ranked["ranked_poses"]:
            if row["engine"] == "vina":
                assert row.get("vina_kcal_mol") is not None and row.get("boltz2_affinity_pred") is None
            else:
                assert row.get("boltz2_affinity_pred") is not None and row.get("vina_kcal_mol") is None
        # Kabsch receptor Cα alignment recovers sub-Angstrom cross-engine consensus AND Boltz-2 passes PoseBusters + real ΔSASA in its OWN co-fold frame!
        consensus_rows = [r for r in ranked["ranked_poses"] if r.get("dual_paradigm_consensus")]
        assert len(consensus_rows) >= 4
        assert all(r["cross_engine_aligned"] is True and r["cross_engine_rmsd_a"] <= 0.5 for r in consensus_rows)
        boltz_rows = [r for r in ranked["ranked_poses"] if r["engine"] == "boltz2"]
        assert boltz_rows and all(r["evaluated_in_cofold_frame"] is True for r in boltz_rows)
        assert all(r["pb_valid"] is True and r["buried_dsasa_a2"] > 200.0 for r in boltz_rows)
        jz4_boltz = next(r for r in boltz_rows if r["parent_id"] == "JZ4_native")
        assert jz4_boltz["ref_rmsd_a"] is not None and jz4_boltz["ref_rmsd_a"] <= 2.0

        # 8. Cross-Repo Read-Only AssayLink SAR Calibration on BOTH Vina AND Boltz-2 scales!
        assay_overlay = {
            "schema": "assaylink.figmol_wetlab_overlay.v1",
            "constructs": [
                {"construct_id": "JZ4_butyl", "well": "A1", "overall_qc": "PASS", "kd_nm": 40.0, "k_off_identifiable": True},
                {"construct_id": "JZ4_native", "well": "A2", "overall_qc": "PASS", "kd_nm": 120.0, "k_off_identifiable": True},
                {"construct_id": "JZ4_4F", "well": "A3", "overall_qc": "PASS", "kd_nm": 650.0, "k_off_identifiable": True},
                {"construct_id": "JZ4_4Cl", "well": "A4", "overall_qc": "PASS", "kd_nm": 2800.0, "k_off_identifiable": True},
                {"construct_id": "JZ4_censored", "well": "A5", "overall_qc": "WARN", "kd_nm": 2.0, "k_off_identifiable": False},
            ],
        }
        cal_vina = eng.run_sar_calibration(
            assay_payload=assay_overlay,
            score_metric="vina_kcal_mol",
            active_threshold_nm=1000.0,
            allow_embedded_fallback=False,
        )
        assert cal_vina["calibration_source"] == "live_figdock_poses"
        assert cal_vina["matched_count"] == 4 and cal_vina["excluded_count"] == 1
        assert ET.fromstring(cal_vina["calibration_svg"]).tag.endswith("svg")

        cal_boltz = eng.run_sar_calibration(
            assay_payload=assay_overlay,
            score_metric="boltz2_affinity_pred",
            active_threshold_nm=1000.0,
            allow_embedded_fallback=False,
        )
        assert cal_boltz["calibration_source"] == "live_figdock_poses"
        assert cal_boltz["matched_count"] == 4
        assert cal_boltz["statistics"]["spearman_rho"] == pytest.approx(1.0, abs=1e-4)
        assert cal_boltz["enrichment"]["roc_auc"] == pytest.approx(1.0, abs=1e-4)
        assert ET.fromstring(cal_boltz["calibration_svg"]).tag.endswith("svg")

        # 9. Cross-Repo Read-Only FigMOL Studio Handoff of merged Vina + Boltz-2 bundle!
        triage_bundle = eng.run_export_figmol_bundle(output_dir=eng.work_dir / "dual_figmol_handoff", top_n=8)
        assert triage_bundle["exported_count"] >= 4
        if FIGMOL_PYTHON.is_file():
            fm_script = (
                "from pathlib import Path\n"
                "from figmol.science.batch_triage import triage_folder\n"
                f"res = triage_folder(Path(r'{triage_bundle['bundle_dir']}'))\n"
                "assert res['error_count'] == 0 and res['succeeded_count'] >= 4\n"
                "cands = res['candidates']\n"
                "assert any(c.get('vina_kcal_mol') is not None for c in cands)\n"
                "assert all(c.get('model_family') == 'figdock' for c in cands)\n"
                "print('DUAL_FIGMOL_READONLY_OK', res['succeeded_count'])\n"
            )
            fm_proc = subprocess.run([str(FIGMOL_PYTHON), "-c", fm_script], capture_output=True, text=True, timeout=60, check=False)
            assert fm_proc.returncode == 0, f"FigMOL read-only handoff failed: {fm_proc.stderr}"
            assert "DUAL_FIGMOL_READONLY_OK" in fm_proc.stdout
    finally:
        eng.close()
