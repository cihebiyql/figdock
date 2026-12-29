"""Tests for read-only AssayLink -> FigDock dry-wet SAR calibration, enrichment & SVG generation.

Strictly read-only with respect to sibling `assaylink` repository (never writes outside `tmp_path`).
"""

from __future__ import annotations

import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from figdock.cli import app as cli_app
from figdock.engine import FigDockEngine
from figdock.science.assay_calibration import (
    calibrate_dry_wet_sar,
    nm_to_dg_kcal_mol,
    nm_to_pactivity,
)
from figdock.server.app import create_app

ASSAYLINK_ROOT = Path(__file__).resolve().parents[2] / "assaylink"
ASSAYLINK_PYTHON = ASSAYLINK_ROOT / ".venv" / "Scripts" / "python.exe"


def test_thermodynamic_conversions_and_qc_gated_sar_calibration(tmp_path: Path) -> None:
    # Exact physical sanity checks at 298.15 K
    assert nm_to_pactivity(100.0) == pytest.approx(7.0, abs=1e-6)
    assert nm_to_dg_kcal_mol(100.0) == pytest.approx(-9.550, abs=0.01)

    poses = [
        {"ligand_id": "CMP_A_p1_t1_s1", "parent_id": "CMP_A", "vina_kcal_mol": -9.8, "pb_valid": True},
        {"ligand_id": "CMP_B_p1_t1_s1", "parent_id": "CMP_B", "vina_kcal_mol": -8.9, "pb_valid": True},
        {"ligand_id": "CMP_C_p1_t1_s1", "parent_id": "CMP_C", "vina_kcal_mol": -7.6, "pb_valid": True},
        {"ligand_id": "CMP_D_p1_t1_s1", "parent_id": "CMP_D", "vina_kcal_mol": -6.2, "pb_valid": True},
        {"ligand_id": "CMP_E_p1_t1_s1", "parent_id": "CMP_E", "vina_kcal_mol": -5.1, "pb_valid": False},
        {"ligand_id": "CMP_CENSORED_p1_t1_s1", "parent_id": "CMP_CENSORED", "vina_kcal_mol": -6.0, "pb_valid": True},
    ]

    overlay_payload = {
        "schema": "assaylink.figmol_wetlab_overlay.v1",
        "constructs": [
            {"construct_id": "CMP_A", "well": "A1", "overall_qc": "PASS", "kd_nm": 45.0, "k_off_identifiable": True},
            {"construct_id": "CMP_B", "well": "A2", "overall_qc": "PASS", "kd_nm": 180.0, "k_off_identifiable": True},
            {"construct_id": "CMP_C", "well": "A3", "overall_qc": "PASS", "kd_nm": 900.0, "k_off_identifiable": True},
            {"construct_id": "CMP_D", "well": "A4", "overall_qc": "PASS", "kd_nm": 4500.0, "k_off_identifiable": True},
            {"construct_id": "CMP_E", "well": "A5", "overall_qc": "PASS", "kd_nm": 18000.0, "k_off_identifiable": True},
            # Censored SPR record (`k_off_identifiable=False`) MUST be excluded cleanly!
            {"construct_id": "CMP_CENSORED", "well": "A6", "overall_qc": "WARN", "kd_nm": 1.0, "kd_nm_upper_bound": 20.0, "k_off_identifiable": False},
            # Also carries an IC50 row -> strictly separated from thermodynamic Kd!
            {"construct_id": "CMP_IC50_ONLY", "well": "A7", "overall_qc": "PASS", "xc50_nm": 300.0, "fdr_pass": True},
        ],
    }

    res = calibrate_dry_wet_sar(
        ranked_poses=poses,
        assay_payload=overlay_payload,
        modality="auto",
        active_threshold_nm=1000.0,
        respect_qc_gates=True,
        output_dir=tmp_path / "cal_out",
    )
    assert res["source_format"] == "assaylink.figmol_wetlab_overlay.v1"
    assert res["selected_modality"] == "kd"
    assert res["matched_count"] == 5
    assert res["excluded_count"] == 1
    assert res["excluded_records"][0]["construct_id"] == "CMP_CENSORED"
    assert res["other_modality_separated_count"] == 1

    stats = res["statistics"]
    assert stats["spearman_rho"] == pytest.approx(1.0, abs=1e-4)
    assert stats["pearson_r"] > 0.98
    assert stats["rmse_kcal_mol"] is not None and stats["rmse_kcal_mol"] < 2.0

    enrich = res["enrichment"]
    assert enrich["n_actives"] == 3
    assert enrich["n_inactives"] == 2
    assert enrich["roc_auc"] == pytest.approx(1.0, abs=1e-4)
    assert enrich["ef_20pct"] > 1.0

    # Publication SVG strictly well-formed XML & files persisted
    assert ET.fromstring(res["calibration_svg"]).tag.endswith("svg")
    assert Path(res["svg_path"]).exists()
    assert Path(res["report_path"]).exists()


def test_modality_separation_and_fdr_gate_on_csv(tmp_path: Path) -> None:
    csv_text = (
        "ligand_id,ic50_nm,fdr_pass,vina_kcal_mol\n"
        "L1,50,true,-9.4\n"
        "L2,250,true,-8.2\n"
        "L3,2500,true,-6.8\n"
        "L4,12000,true,-5.4\n"
        "L5_bad_fdr,10,false,-5.0\n"
    )
    res = calibrate_dry_wet_sar(assay_text=csv_text, modality="xc50", active_threshold_nm=1000.0, respect_qc_gates=True)
    assert res["selected_modality"] == "xc50"
    assert res["matched_count"] == 4
    assert res["excluded_count"] == 1
    assert res["excluded_records"][0]["construct_id"] == "L5_bad_fdr"
    assert res["statistics"]["spearman_rho"] == pytest.approx(1.0, abs=1e-4)
    assert res["enrichment"]["roc_auc"] == pytest.approx(1.0, abs=1e-4)
    ET.fromstring(res["calibration_svg"])

    # CLI `figdock calibrate-sar`: default strictly refuses silent embedded fallback without --scores;
    # passing explicit `--allow-embedded-fallback` calibrates standalone CSV cleanly!
    csv_p = tmp_path / "wetlab_ic50.csv"
    csv_p.write_text(csv_text, encoding="utf-8")
    runner = CliRunner()
    r_cli_strict = runner.invoke(cli_app, ["calibrate-sar", str(csv_p), "-o", str(tmp_path / "cli_strict"), "--modality", "xc50"])
    assert r_cli_strict.exit_code == 0, r_cli_strict.stdout
    assert json.loads(r_cli_strict.stdout)["matched_count"] == 0

    cli_out = tmp_path / "cli_sar"
    r_cli = runner.invoke(
        cli_app,
        ["calibrate-sar", str(csv_p), "-o", str(cli_out), "--modality", "xc50", "--allow-embedded-fallback"],
    )
    assert r_cli.exit_code == 0, r_cli.stdout
    parsed_cli = json.loads(r_cli.stdout)
    assert parsed_cli["matched_count"] == 4
    assert (cli_out / "sar_calibration.svg").exists()


def test_live_readonly_assaylink_to_figdock_interoperability(tmp_path: Path) -> None:
    """Strictly read-only E2E test against sibling `assaylink` engine in its own `.venv`: exports REAL `assaylink.figmol_wetlab_overlay.v1` JSON + CSV and calibrates inside FigDock!"""
    if not ASSAYLINK_PYTHON.is_file():
        pytest.skip("Sibling assaylink .venv not present locally")

    al_out = tmp_path / "assaylink_out"
    al_out.mkdir(parents=True, exist_ok=True)
    # Invoke sibling AssayLink engine read-only via its own isolated Python interpreter, writing ONLY into tmp_path!
    al_script = (
        "import json, pathlib\n"
        "from assaylink.engine import AssayLinkEngine\n"
        "eng = AssayLinkEngine()\n"
        "eng.run_spr(text=eng.load_sample_text('sample_spr_binder_good.csv'), model_selection='auto')\n"
        "eng.run_dose_response(text=eng.load_sample_text('sample_elisa_4pl_plate.csv'))\n"
        f"exp = eng.export_bridge_files(output_dir=pathlib.Path(r'{str(al_out)}'), stem='live_e2e')\n"
        "print(json.dumps({k: str(v) for k, v in exp.items()}))\n"
    )
    proc = subprocess.run(
        [str(ASSAYLINK_PYTHON), "-c", al_script],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"AssayLink read-only export failed: {proc.stderr}"
    exported = json.loads(proc.stdout.strip().splitlines()[-1])
    overlay_json = Path(exported["wetlab_overlay_json"])
    summary_csv = Path(exported["summary_csv"])
    assert overlay_json.exists() and summary_csv.exists()

    overlay_data = json.loads(overlay_json.read_text(encoding="utf-8"))
    assert overlay_data["schema"] == "assaylink.figmol_wetlab_overlay.v1"

    # Synthesize matched FigDock docking poses for the exact AssayLink construct IDs (both SPR Kd and 4PL XC50!)
    valid_kd = [c for c in overlay_data["constructs"] if c.get("kd_nm") and c.get("k_off_identifiable") is not False]
    valid_xc = [c for c in overlay_data["constructs"] if c.get("xc50_nm") and c.get("fdr_pass") is not False]
    assert len(valid_kd) >= 1 and len(valid_xc) >= 3
    figdock_poses = [
        {
            "ligand_id": f"{c['construct_id']}_p1_t1_s1",
            "parent_id": c["construct_id"],
            "vina_kcal_mol": round(nm_to_dg_kcal_mol(float(c.get("kd_nm") or c.get("xc50_nm"))) + 0.35 * ((i % 3) - 1), 3),
            "pb_valid": True,
        }
        for i, c in enumerate(valid_kd + valid_xc)
    ]

    # 1. Ingest genuine AssayLink JSON overlay (4PL XC50 modality with >= 3 compounds -> real Spearman/Pearson/SVG!)
    cal_json = calibrate_dry_wet_sar(
        ranked_poses=figdock_poses,
        assay_path=overlay_json,
        modality="xc50",
        output_dir=tmp_path / "fd_json_cal",
    )
    assert cal_json["source_format"] == "assaylink.figmol_wetlab_overlay.v1"
    assert cal_json["selected_modality"] == "xc50"
    assert cal_json["matched_count"] == len(valid_xc)
    assert cal_json["other_modality_separated_count"] == len(valid_kd)
    assert cal_json["statistics"]["spearman_rho"] is not None
    ET.fromstring(cal_json["calibration_svg"])

    # 2. Ingest genuine AssayLink summary CSV (SPR Kd modality cleanly separated!)
    cal_csv = calibrate_dry_wet_sar(ranked_poses=figdock_poses, assay_path=summary_csv, modality="kd")
    assert cal_csv["source_format"] == "assaylink_summary_csv"
    assert cal_csv["selected_modality"] == "kd"
    assert cal_csv["matched_count"] == len(valid_kd)

    # 3. Verify FastAPI `/api/sar/calibrate` endpoint with token auth
    fd_eng = FigDockEngine(work_dir=tmp_path / "fd_api_ws")
    fd_eng.last_poses = figdock_poses
    app = create_app(engine=fd_eng, session_token="tok-assaylink-test")
    client = TestClient(app)
    try:
        r_api = client.post(
            "/api/sar/calibrate",
            headers={"X-FigDock-Token": "tok-assaylink-test"},
            json={"assay_payload": overlay_data, "modality": "xc50"},
        )
        assert r_api.status_code == 200
        body = r_api.json()
        assert body["matched_count"] == len(valid_xc)
        assert ET.fromstring(body["calibration_svg"]).tag.endswith("svg")
    finally:
        fd_eng.close()


def test_audit_regressions_roc_ties_replicates_underflow_and_no_silent_fallback() -> None:
    """Regressions for Round 2 audit P0s:
    1. Constant predictor tied scores -> exact ROC-AUC = 0.5000 (NEVER 0.0!).
    2. Technical replicates collapse via geometric mean (zero pseudo-replication!).
    3. Denormalized conc_nm=1e-320 never underflows math.log; extreme score never leaks Inf.
    4. Live poses NEVER silently mix with embedded file scores unless allow_embedded_fallback=True!
    """
    from figdock.science.assay_calibration import _compute_roc_and_enrichment

    # 1. Exact Mann-Whitney tie handling on constant predictor
    tie_res = _compute_roc_and_enrichment([-7.0, -7.0, -7.0, -7.0], [True, True, False, False])
    assert tie_res["roc_auc"] == pytest.approx(0.5, abs=1e-6)
    assert tie_res["ef_20pct"] == pytest.approx(1.0, abs=1e-3)

    # 2. Sub-femtomolar concentration never underflows math.log
    dg_tiny = nm_to_dg_kcal_mol(1e-320)
    assert dg_tiny < -400.0

    # 3. Technical replicates collapse via exact geometric mean AND update conc_nm_exact for is_active!
    # Also verify punctuation-distinct IDs (`A.B` vs `AB`) do NOT merge into one replicate group.
    rep_csv = (
        "construct_id,kd_nm,vina_kcal_mol\n"
        "A,500,-9.0\n"
        "A,4000,-9.0\n"
        "A.B,200,-8.5\n"
        "AB,3000,-6.0\n"
    )
    rep_cal = calibrate_dry_wet_sar(assay_text=rep_csv, active_threshold_nm=1000.0)
    assert rep_cal["matched_count"] == 3
    assert rep_cal["replicates_merged_count"] == 1
    by_id_rep = {m["ligand_id"]: m for m in rep_cal["matched_compounds"]}
    assert by_id_rep["A"]["conc_nm"] == pytest.approx(1414.21, rel=1e-3)
    assert by_id_rep["A"]["is_active"] is False  # Geometric mean 1414 nM > 1000 nM (NOT Replicate #1's 500 nM!)
    assert "A.B" in by_id_rep and "AB" in by_id_rep

    # 3b. allow_embedded_fallback=False strictly refuses embedded fallback even when ranked_poses=[]!
    no_fb = calibrate_dry_wet_sar(ranked_poses=[], assay_text=rep_csv, allow_embedded_fallback=False)
    assert no_fb["matched_count"] == 0
    assert no_fb["calibration_source"] == "unmatched"

    # 3c. Punctuation-distinct assay IDs (`A.B` vs `AB`) — even a lone `A.B` MUST NOT match live pose `AB`!
    punct_poses = [{"ligand_id": "AB_p1_t1_s1", "parent_id": "AB", "vina_kcal_mol": -8.2, "pb_valid": True}]
    punct_csv = "construct_id,kd_nm\nA.B,100\nAB,2000\n"
    punct_cal = calibrate_dry_wet_sar(ranked_poses=punct_poses, assay_text=punct_csv, allow_embedded_fallback=False)
    assert punct_cal["matched_count"] == 1
    assert punct_cal["matched_compounds"][0]["ligand_id"] == "AB"
    assert "A.B" in punct_cal["unmatched_wetlab_ids"]
    lone_ab_dot = calibrate_dry_wet_sar(ranked_poses=punct_poses, assay_text="construct_id,kd_nm\nA.B,100\n", allow_embedded_fallback=False)
    assert lone_ab_dot["matched_count"] == 0

    # 3d. Claude Slice B P1-4 regression: IC50 and EC50 for the SAME construct MUST NEVER be pooled by geometric mean!
    mixed_xc50_payload = {
        "schema": "assaylink.figmol_wetlab_overlay.v1",
        "constructs": [
            {"construct_id": "CPD_17", "xc50_metric": "IC50", "xc50_nm": 40.0, "fdr_pass": True, "vina_kcal_mol": -9.2},
            {"construct_id": "CPD_17", "xc50_metric": "EC50", "xc50_nm": 4000.0, "fdr_pass": True, "vina_kcal_mol": -9.2},
            {"construct_id": "CPD_18", "xc50_metric": "IC50", "xc50_nm": 250.0, "fdr_pass": True, "vina_kcal_mol": -8.1},
        ],
    }
    xc_sep = calibrate_dry_wet_sar(assay_payload=mixed_xc50_payload, modality="xc50", allow_embedded_fallback=True)
    assert xc_sep["matched_count"] == 2
    cpd17 = next(m for m in xc_sep["matched_compounds"] if m["ligand_id"] == "CPD_17")
    assert cpd17["conc_nm"] == pytest.approx(40.0, rel=1e-4)  # NOT geometric mean 400 nM!
    assert cpd17["metric_label"] == "IC50"
    assert any(ex["construct_id"] == "CPD_17" and ex.get("metric_label") == "EC50" for ex in xc_sep["excluded_records"])

    # 4. Live poses do NOT silently blend with embedded file scores when allow_embedded_fallback=False
    live_poses = [
        {"ligand_id": "A_p1_t1_s1", "parent_id": "A", "vina_kcal_mol": -9.0, "pb_valid": True},
        {"ligand_id": "B_p1_t1_s1", "parent_id": "B", "vina_kcal_mol": -7.5, "pb_valid": True},
    ]
    mixed_csv = (
        "construct_id,kd_nm,vina_kcal_mol\n"
        "A,50,-9.0\n"
        "B,500,-7.5\n"
        "C_missing_live,2000,-5.0\n"
    )
    strict_cal = calibrate_dry_wet_sar(ranked_poses=live_poses, assay_text=mixed_csv, allow_embedded_fallback=False)
    assert strict_cal["matched_count"] == 2
    assert strict_cal["calibration_source"] == "live_figdock_poses"
    assert "C_missing_live" in strict_cal["unmatched_wetlab_ids"]

    # 5. Control chars in construct IDs are stripped safely for valid XML SVG
    ctrl_csv = "ligand_id,kd_nm,vina_kcal_mol\nA\x07bad,50,-9.1\nB,400,-7.8\nC,3000,-6.2\n"
    ctrl_cal = calibrate_dry_wet_sar(assay_text=ctrl_csv)
    assert ET.fromstring(ctrl_cal["calibration_svg"]).tag.endswith("svg")
