"""Regression tests for the three P0/P1 scientific defects & two robustness hardenings:
  - P0-1: `import_openfe_gather` zero silent drops, None (not 0.0) absent uncertainty, kJ/mol conversion & unit warnings, separate dG/ddG key tables.
  - P0/P1-2: `parse_wetlab_assay_data` & `calibrate_dry_wet_sar` bare `xc50_nm` -> XC50_UNSPECIFIED (never merged with IC50), independent `ki` modality,
             explicit censored value (`>`/`<`/`≥`/`≤`) tracking with directional bias disclosure, `overall_qc=FAIL` gate (WARN preserved),
             and modality-aware active threshold disclosure.
  - P1-3: `validate_and_rank_poses` conservative evidence-completeness scoring (missing AI evidence cannot leapfrog fully evidenced better Vina pose),
          `imputed_metric_count`/`imputed_metrics`/`evidence_fraction` + warnings, PoseBusters fail-closed & NaN check denominator preservation,
          and FreeSASA `UpdatePropertyCache`/`FastFindRings` hardening.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from typer.testing import CliRunner

from figdock.cli import app as cli_app
from figdock.science.assay_calibration import calibrate_dry_wet_sar, parse_wetlab_assay_data
from figdock.science.openfe_bridge import import_openfe_gather
from figdock.science.receptor_prep import prepare_receptor
from figdock.science.validation_rank import (
    _compute_real_shrake_rupley_dsasa,
    run_posebusters_gate,
    validate_and_rank_poses,
)

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"


def test_p0_1_openfe_gather_no_silent_drop_no_fake_zero_and_unit_awareness(tmp_path: Path) -> None:
    # 1a. ddG branch: missing ligand & empty ddG MUST appear in failed_rows; absent uncertainty MUST be None (not 0.0)
    ddg_partial = tmp_path / "ddg_partial.tsv"
    ddg_partial.write_text(
        "ligand_i\tligand_j\tDDG(i->j) (kcal/mol)\n"
        "A\tB\t-1.20\n"
        "\tC\t0.50\n"
        "B\tC\t\n"
        "B\tD\t0.80\n",
        encoding="utf-8",
    )
    res_ddg = import_openfe_gather(ddg_partial)
    assert res_ddg["report_type"] == "ddg"
    assert res_ddg["rows_seen"] == 4
    assert res_ddg["rows_parsed"] == 2
    assert len(res_ddg["failed_rows"]) == 2
    failed_row_nums = {f["row"] for f in res_ddg["failed_rows"]}
    assert failed_row_nums == {"2", "3"}
    assert all(f.get("reason") for f in res_ddg["failed_rows"])
    assert res_ddg["warnings"]
    for edge in res_ddg["edges"]:
        assert edge["uncertainty_kcal_mol"] is None
        assert edge["uncertainty_source"] == "absent"

    # 1b. dG branch: missing ligand & empty DG MUST appear in failed_rows; absent uncertainty MUST be None
    dg_partial = tmp_path / "dg_partial.tsv"
    dg_partial.write_text(
        "ligand\tDG (kcal/mol)\n"
        "L1\t-9.10\n"
        "L2\t\n"
        "\t-7.50\n",
        encoding="utf-8",
    )
    res_dg = import_openfe_gather(dg_partial)
    assert res_dg["report_type"] == "dg"
    assert res_dg["rows_seen"] == 3
    assert res_dg["rows_parsed"] == 1
    assert len(res_dg["failed_rows"]) == 2
    assert {f["row"] for f in res_dg["failed_rows"]} == {"2", "3"}
    assert res_dg["warnings"]
    assert res_dg["predictions"][0]["uncertainty_kcal_mol"] is None
    assert res_dg["predictions"][0]["uncertainty_source"] == "absent"

    # 1c. Strict dG vs ddG key separation (no cross-contamination!)
    dg_with_ddg_hdr = tmp_path / "dg_wrong_hdr.tsv"
    dg_with_ddg_hdr.write_text("ligand\tDDG (kcal/mol)\nL1\t-2.50\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No valid OpenFE"):
        import_openfe_gather(dg_with_ddg_hdr)

    ddg_with_dg_hdr = tmp_path / "ddg_wrong_hdr.tsv"
    ddg_with_dg_hdr.write_text("ligand_a\tligand_b\tDG (kcal/mol)\nA\tB\t-8.50\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No valid OpenFE"):
        import_openfe_gather(ddg_with_dg_hdr)

    # 1d. Explicit (kJ/mol) headers MUST divide by 4.184 to kcal/mol and annotate conversion source
    dg_kj = tmp_path / "dg_kj.tsv"
    dg_kj.write_text(
        "ligand\tDG (kJ/mol)\tuncertainty (kJ/mol)\n"
        "L1\t-41.84\t4.184\n",
        encoding="utf-8",
    )
    res_dg_kj = import_openfe_gather(dg_kj)
    assert res_dg_kj["predictions"][0]["dg_kcal_mol"] == pytest.approx(-10.0, abs=1e-3)
    assert res_dg_kj["predictions"][0]["uncertainty_kcal_mol"] == pytest.approx(1.0, abs=1e-3)
    assert res_dg_kj["predictions"][0]["uncertainty_source"] == "reported"
    assert res_dg_kj["predictions"][0]["unit_source"] == "converted_from_kj_mol"

    ddg_kj = tmp_path / "ddg_kj.tsv"
    ddg_kj.write_text(
        "ligand_a\tligand_b\tDDG (kJ/mol)\tuncertainty (kJ/mol)\n"
        "A\tB\t-8.368\t0.8368\n",
        encoding="utf-8",
    )
    res_ddg_kj = import_openfe_gather(ddg_kj)
    assert res_ddg_kj["edges"][0]["ddg_kcal_mol"] == pytest.approx(-2.0, abs=1e-3)
    assert res_ddg_kj["edges"][0]["uncertainty_kcal_mol"] == pytest.approx(0.2, abs=1e-3)
    assert res_ddg_kj["edges"][0]["uncertainty_source"] == "reported"
    assert res_ddg_kj["edges"][0]["unit_source"] == "converted_from_kj_mol"

    # 1e. Bare DG / DDG headers MUST mark unknown_assumed_kcal_mol and emit a warning
    dg_bare = tmp_path / "dg_bare.tsv"
    dg_bare.write_text("ligand\tDG\nL1\t-8.50\n", encoding="utf-8")
    res_dg_bare = import_openfe_gather(dg_bare)
    assert res_dg_bare["predictions"][0]["unit_source"] == "unknown_assumed_kcal_mol"
    assert any("unit" in w.lower() or "kcal/mol" in w.lower() for w in res_dg_bare["warnings"])

    # 1f. Explicit 0.0 uncertainty ("reported") MUST remain distinguishable from missing uncertainty ("absent")
    dg_zero_vs_absent = tmp_path / "dg_zero_vs_absent.tsv"
    dg_zero_vs_absent.write_text(
        "ligand\tDG (kcal/mol)\tuncertainty (kcal/mol)\n"
        "L_ZERO\t-9.00\t0.0\n"
        "L_EMPTY\t-8.50\t\n",
        encoding="utf-8",
    )
    res_za = import_openfe_gather(dg_zero_vs_absent)
    za_by_id = {r["ligand_id"]: r for r in res_za["predictions"]}
    assert za_by_id["L_ZERO"]["uncertainty_kcal_mol"] == pytest.approx(0.0)
    assert za_by_id["L_ZERO"]["uncertainty_source"] == "reported"
    assert za_by_id["L_EMPTY"]["uncertainty_kcal_mol"] is None
    assert za_by_id["L_EMPTY"]["uncertainty_source"] == "absent"

    ddg_bare_cycle = tmp_path / "ddg_bare_cycle.tsv"
    ddg_bare_cycle.write_text(
        "ligand_a\tligand_b\tDDG\n"
        "A\tB\t-1.0\n"
        "B\tC\t0.4\n"
        "C\tA\t0.7\n",
        encoding="utf-8",
    )
    res_bare_cyc = import_openfe_gather(ddg_bare_cycle)
    assert res_bare_cyc["edges"][0]["unit_source"] == "unknown_assumed_kcal_mol"
    assert any("unit" in w.lower() or "kcal/mol" in w.lower() for w in res_bare_cyc["warnings"])
    # Downstream cycle propagation MUST stay None when edge uncertainties are absent (never fabricate 0.0!)
    assert res_bare_cyc["cycle_closure"]["cycles"][0]["propagated_uncertainty_kcal_mol"] is None


def test_p0_2_assay_xc50_unspecified_ki_modality_censored_overall_qc_and_thresholds(tmp_path: Path) -> None:
    # 2a. Bare xc50_nm MUST label XC50_UNSPECIFIED and NEVER merge via geometric mean with explicit IC50 (10 + 1000 != 100 nM!)
    mixed_bare = {
        "schema": "assaylink.figmol_wetlab_overlay.v1",
        "constructs": [
            {"construct_id": "CPD_1", "ic50_nm": 10.0, "overall_qc": "PASS", "vina_kcal_mol": -9.5},
            {"construct_id": "CPD_1", "xc50_nm": 1000.0, "overall_qc": "PASS", "vina_kcal_mol": -9.5},
            {"construct_id": "CPD_2", "ic50_nm": 200.0, "overall_qc": "PASS", "vina_kcal_mol": -8.0},
        ],
    }
    parsed_bare = parse_wetlab_assay_data(assay_payload=mixed_bare, modality="xc50")
    by_id = {r["construct_id"]: r for r in parsed_bare["records"]}
    assert by_id["CPD_1"]["conc_nm"] == pytest.approx(10.0, rel=1e-4)
    assert by_id["CPD_1"]["metric_label"] == "IC50"
    assert any(
        ex["construct_id"] == "CPD_1" and ex.get("metric_label") == "XC50_UNSPECIFIED"
        for ex in parsed_bare["excluded_records"]
    )

    solo_bare = parse_wetlab_assay_data(assay_text="construct_id,xc50_nm\nX1,350\n", modality="xc50")
    assert solo_bare["records"][0]["metric_label"] == "XC50_UNSPECIFIED"

    # 2b. Independent Ki modality supporting ki_nm, ki_um, pki without pooling into Kd or XC50
    ki_csv = (
        "construct_id,ki_nm,ki_um,pki,kd_nm,ic50_nm,vina_kcal_mol\n"
        "K1,100,,,,,-9.2\n"
        "K2,,0.5,,,,-8.4\n"
        "K3,,,6.0,,,-7.3\n"
        "K4,5000,,,,,-6.0\n"
        "D1,,,,50,,-9.8\n"
        "I1,,,,,40,-9.7\n"
    )
    cal_ki = calibrate_dry_wet_sar(assay_text=ki_csv, modality="ki", allow_embedded_fallback=True)
    assert cal_ki["selected_modality"] == "ki"
    assert cal_ki["matched_count"] == 4
    assert cal_ki["other_modality_separated_count"] == 2
    ki_by_id = {m["ligand_id"]: m for m in cal_ki["matched_compounds"]}
    assert ki_by_id["K1"]["conc_nm"] == pytest.approx(100.0, rel=1e-4)
    assert ki_by_id["K2"]["conc_nm"] == pytest.approx(500.0, rel=1e-4)
    assert ki_by_id["K3"]["conc_nm"] == pytest.approx(1000.0, rel=1e-4)
    assert ki_by_id["K1"]["metric_label"] == "Ki"
    assert cal_ki["statistics"]["spearman_rho"] == pytest.approx(1.0, abs=1e-4)

    # 2c. Censored values (>10000, <1, >=5000, <=0.5) MUST be recognized as censored (NEVER "No quantitative...")
    cens_csv = (
        "construct_id,ic50_nm,vina_kcal_mol\n"
        "Q1,50,-9.5\n"
        "Q2,300,-8.1\n"
        "Q3,2500,-6.4\n"
        "C_GT,>10000,-5.1\n"
        "C_LT,<1,-10.4\n"
        "C_GE,≥5000,-5.5\n"
        "C_LE,≤0.5,-10.8\n"
    )
    cal_cens = calibrate_dry_wet_sar(assay_text=cens_csv, modality="xc50", active_xc50_nm=1000.0, allow_embedded_fallback=True)
    assert cal_cens["matched_count"] == 3  # Censored values NOT mixed into Pearson/Spearman point estimates
    assert cal_cens["censored_count"] == 4
    assert cal_cens["censored_right_count"] == 2
    assert cal_cens["censored_left_count"] == 2
    cens_by_id = {c["construct_id"]: c for c in cal_cens["censored_records"]}
    assert cens_by_id["C_GT"]["censoring_direction"] == "right"
    assert cens_by_id["C_GT"]["bound_nm"] == pytest.approx(10000.0)
    assert cens_by_id["C_GT"]["one_sided_active_class"] is False
    assert cens_by_id["C_LT"]["censoring_direction"] == "left"
    assert cens_by_id["C_LT"]["bound_nm"] == pytest.approx(1.0)
    assert cens_by_id["C_LT"]["one_sided_active_class"] is True
    assert cens_by_id["C_GE"]["censoring_direction"] == "right"
    assert cens_by_id["C_LE"]["censoring_direction"] == "left"
    for cid in ("C_GT", "C_LT", "C_GE", "C_LE"):
        ex_rec = next(e for e in cal_cens["excluded_records"] if e["construct_id"] == cid)
        assert "No quantitative" not in ex_rec["reason"]
        assert "censored" in ex_rec["reason"].lower()
    assert any("censored" in w.lower() and "bias" in w.lower() for w in cal_cens["warnings"])

    # 2d. overall_qc=FAIL MUST be excluded when respect_qc_gates=True, while WARN is preserved!
    qc_payload = {
        "schema": "assaylink.figmol_wetlab_overlay.v1",
        "constructs": [
            {"construct_id": "OK_1", "overall_qc": "PASS", "kd_nm": 50.0, "vina_kcal_mol": -9.5},
            {"construct_id": "WARN_1", "overall_qc": "WARN", "kd_nm": 250.0, "vina_kcal_mol": -8.2},
            {"construct_id": "OK_2", "overall_qc": "PASS", "kd_nm": 2000.0, "vina_kcal_mol": -6.5},
            {"construct_id": "FAIL_1", "overall_qc": "FAIL", "kd_nm": 10.0, "vina_kcal_mol": -4.0},
        ],
    }
    cal_qc_on = calibrate_dry_wet_sar(assay_payload=qc_payload, respect_qc_gates=True, allow_embedded_fallback=True)
    kept_ids = {m["ligand_id"] for m in cal_qc_on["matched_compounds"]}
    assert kept_ids == {"OK_1", "WARN_1", "OK_2"}
    assert any(ex["construct_id"] == "FAIL_1" and "overall_qc" in ex["reason"].lower() for ex in cal_qc_on["excluded_records"])
    assert any("overall_qc=FAIL" in w for w in cal_qc_on["warnings"])

    cal_qc_off = calibrate_dry_wet_sar(assay_payload=qc_payload, respect_qc_gates=False, allow_embedded_fallback=True)
    assert "FAIL_1" in {m["ligand_id"] for m in cal_qc_off["matched_compounds"]}

    # 2e. Modality-aware active threshold disclosure: default 1000 nM reused on XC50 emits policy warning + basis
    cal_xc_def = calibrate_dry_wet_sar(assay_text=cens_csv, modality="xc50", allow_embedded_fallback=True)
    assert cal_xc_def["threshold_modality_basis"] == "default_1000nm_reused_for_xc50"
    assert any("cheng-prusoff" in w.lower() or "active_xc50_nm" in w.lower() for w in cal_xc_def["warnings"])

    cal_xc_exp = calibrate_dry_wet_sar(assay_text=cens_csv, modality="xc50", active_xc50_nm=500.0, allow_embedded_fallback=True)
    assert cal_xc_exp["active_threshold_nm"] == pytest.approx(500.0)
    assert cal_xc_exp["threshold_modality_basis"] == "explicit_active_xc50_nm"
    assert not any("active_xc50_nm" in w.lower() for w in cal_xc_exp["warnings"])

    # 2f. Auto-select Ki on Ki-only table & pActivity censoring direction flip (pIC50 < 5.0 -> conc > 10000 nM right-censored)
    ki_only_auto = parse_wetlab_assay_data(assay_text="construct_id,ki_nm\nK1,120\nK2,800\n", modality="auto")
    assert ki_only_auto["selected_modality"] == "ki"

    pic50_cens = parse_wetlab_assay_data(assay_text="construct_id,pic50\nP1,7.5\nP_WEAK,<5.0\nP_POTENT,>9.0\n", modality="xc50")
    pc_by_id = {c["construct_id"]: c for c in pic50_cens["censored_records"]}
    assert pc_by_id["P_WEAK"]["censoring_direction"] == "right"
    assert pc_by_id["P_WEAK"]["qualifier"] == ">"
    assert pc_by_id["P_WEAK"]["bound_nm"] == pytest.approx(10000.0)
    assert pc_by_id["P_POTENT"]["censoring_direction"] == "left"
    assert pc_by_id["P_POTENT"]["qualifier"] == "<"
    assert pc_by_id["P_POTENT"]["bound_nm"] == pytest.approx(1.0)

    # 2g. CLI `figdock calibrate-sar` supports `--modality ki` & `--active-ki-nm`
    ki_file = tmp_path / "wetlab_ki.csv"
    ki_file.write_text(ki_csv, encoding="utf-8")
    runner = CliRunner()
    cli_ki = runner.invoke(
        cli_app,
        [
            "calibrate-sar",
            str(ki_file),
            "-o",
            str(tmp_path / "cli_ki_out"),
            "--modality",
            "ki",
            "--active-ki-nm",
            "600",
            "--allow-embedded-fallback",
        ],
    )
    assert cli_ki.exit_code == 0, cli_ki.stdout
    cli_ki_doc = json.loads(cli_ki.stdout)
    assert cli_ki_doc["selected_modality"] == "ki"
    assert cli_ki_doc["active_threshold_nm"] == pytest.approx(600.0)
    assert cli_ki_doc["threshold_modality_basis"] == "explicit_active_ki_nm"
    assert cli_ki_doc["matched_count"] == 4


def test_p1_3_consensus_ranking_missing_evidence_no_leapfrog_and_robustness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = prepare_receptor(receptor_input=BENCHMARKS / "3HTB.cif", output_dir=tmp_path / "rec", ph=7.4)
    native_lig = next(x for x in rec["extracted_ligands"] if x["resname"] == "JZ4")
    ref_sdf = native_lig["sdf_path"]
    assert ref_sdf is not None

    suppl = Chem.SDMolSupplier(ref_sdf, removeHs=False, sanitize=True)
    good_mol = Chem.AddHs(next(m for m in suppl if m is not None), addCoords=True)
    pose_path = tmp_path / "valid_pose.sdf"
    writer = Chem.SDWriter(str(pose_path))
    writer.write(good_mol)
    writer.close()
    rec_pdb = rec["outputs"]["receptor_clean_pdb"]

    # 3a-1. Exact audit repro WITH both Boltz-2 columns: X_NO_AI_DATA (vina=-8.0, boltz=None) MUST NOT outrank P3 (vina=-8.5, boltz=0.0)!
    poses_both_boltz = [
        {"ligand_id": "P1", "parent_id": "P1", "engine": "vina", "pose_rank": 1, "sdf_path": str(pose_path), "vina_kcal_mol": -9.5, "boltz2_affinity_pred": -2.0, "boltz2_affinity_prob": 0.95},
        {"ligand_id": "P2", "parent_id": "P2", "engine": "vina", "pose_rank": 1, "sdf_path": str(pose_path), "vina_kcal_mol": -9.0, "boltz2_affinity_pred": -1.0, "boltz2_affinity_prob": 0.70},
        {"ligand_id": "P3", "parent_id": "P3", "engine": "vina", "pose_rank": 1, "sdf_path": str(pose_path), "vina_kcal_mol": -8.5, "boltz2_affinity_pred": 0.0, "boltz2_affinity_prob": 0.15},
        {"ligand_id": "X_NO_AI_DATA", "parent_id": "X_NO_AI_DATA", "engine": "vina", "pose_rank": 1, "sdf_path": str(pose_path), "vina_kcal_mol": -8.0},
    ]
    ranked = validate_and_rank_poses(poses=poses_both_boltz, receptor_path=rec_pdb, hard_pb_gate=True)
    by_id = {r["ligand_id"]: r for r in ranked["ranked_poses"]}

    assert by_id["P3"]["consensus_rank"] < by_id["X_NO_AI_DATA"]["consensus_rank"]
    assert by_id["P3"]["consensus_rank_score"] > by_id["X_NO_AI_DATA"]["consensus_rank_score"]
    assert by_id["P3"]["imputed_metric_count"] == 0
    assert by_id["P3"]["imputed_metrics"] == []
    assert by_id["P3"]["evidence_fraction"] == pytest.approx(1.0)
    assert by_id["X_NO_AI_DATA"]["imputed_metric_count"] == 2
    assert set(by_id["X_NO_AI_DATA"]["imputed_metrics"]) == {"boltz2_affinity_pred", "boltz2_affinity_prob"}
    assert 0.0 < by_id["X_NO_AI_DATA"]["evidence_fraction"] < 1.0
    assert ranked["warnings"] and any("1" in w and "missing" in w.lower() for w in ranked["warnings"])

    # 3a-2. Single Boltz-2 column variant (pred only) with P3 having worst Boltz=0.0 and X worse Vina=-8.0
    poses_pred_only = [
        {"ligand_id": "P1", "parent_id": "P1", "engine": "vina", "pose_rank": 1, "sdf_path": str(pose_path), "vina_kcal_mol": -9.5, "boltz2_affinity_pred": -2.0},
        {"ligand_id": "P2", "parent_id": "P2", "engine": "vina", "pose_rank": 1, "sdf_path": str(pose_path), "vina_kcal_mol": -9.0, "boltz2_affinity_pred": -1.0},
        {"ligand_id": "P3", "parent_id": "P3", "engine": "vina", "pose_rank": 1, "sdf_path": str(pose_path), "vina_kcal_mol": -8.5, "boltz2_affinity_pred": 0.0},
        {"ligand_id": "P4", "parent_id": "P4", "engine": "vina", "pose_rank": 1, "sdf_path": str(pose_path), "vina_kcal_mol": -7.5, "boltz2_affinity_pred": -0.5},
        {"ligand_id": "X_NO_AI_DATA", "parent_id": "X_NO_AI_DATA", "engine": "vina", "pose_rank": 1, "sdf_path": str(pose_path), "vina_kcal_mol": -8.0},
    ]
    ranked2 = validate_and_rank_poses(poses=poses_pred_only, receptor_path=rec_pdb, hard_pb_gate=True)
    by_id2 = {r["ligand_id"]: r for r in ranked2["ranked_poses"]}
    assert by_id2["P3"]["consensus_rank"] < by_id2["X_NO_AI_DATA"]["consensus_rank"]
    assert by_id2["P3"]["consensus_rank_score"] > by_id2["X_NO_AI_DATA"]["consensus_rank_score"]

    # 3b-1. PoseBusters NaN check MUST NOT silently shrink denominator and MUST be reported in pb_not_evaluated_checks
    from posebusters import PoseBusters

    def _fake_bust(self: Any, **kwargs: Any) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "mol_pred_loaded": True,
                    "sanitization": True,
                    "internal_energy": float("nan"),
                }
            ]
        )

    with monkeypatch.context() as mp:
        mp.setattr(PoseBusters, "bust", _fake_bust)
        pb_nan = run_posebusters_gate(pose_sdf=pose_path, receptor_path=rec_pdb, config="dock")
    assert pb_nan["pb_total_checks"] == 3
    assert pb_nan["pb_pass_count"] == 2
    assert pb_nan["pb_pass_ratio"] == pytest.approx(2.0 / 3.0, abs=1e-4)
    assert pb_nan["pb_not_evaluated_checks"] == ["internal_energy"]
    assert pb_nan["pb_valid"] is False

    # 3b-2. Main call site exception in run_posebusters_gate MUST fail-closed (pb_valid=False), never crash ranking
    import figdock.science.validation_rank as vr_mod

    def _boom(**kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("Simulated PoseBusters internal crash")

    with monkeypatch.context() as mp:
        mp.setattr(vr_mod, "run_posebusters_gate", _boom)
        ranked_err = validate_and_rank_poses(
            poses=[{"ligand_id": "BOOM_POSE", "parent_id": "BOOM_POSE", "engine": "vina", "pose_rank": 1, "sdf_path": str(pose_path), "vina_kcal_mol": -9.0}],
            receptor_path=rec_pdb,
            hard_pb_gate=True,
        )
    row_err = ranked_err["ranked_poses"][0]
    assert row_err["pb_valid"] is False
    assert row_err["pb_pass_ratio"] == 0.0
    assert any("posebusters_exception" in c for c in row_err["pb_failed_checks"])

    # 3c. FreeSASA helper hardening works cleanly with complex property cache & ring info
    mol_no_h = Chem.RemoveHs(good_mol)
    dsasa = _compute_real_shrake_rupley_dsasa(
        mol_no_h,
        np.array([[0.0, 0.0, 0.0], [10.0, 10.0, 10.0]], dtype=float),
        ["C", "O"],
    )
    assert isinstance(dsasa, float) and dsasa >= 0.0


def test_p1_review_1_assay_inline_units_and_honest_unparseable_reporting() -> None:
    csv_units = (
        "construct_id,ic50_nm,vina_kcal_mol\n"
        'U_NM,"100 nM",-8.5\n'
        'U_UM,"0.5 uM",-7.8\n'
        'U_MICRO_1,"0.2 µM",-8.2\n'
        'U_MICRO_2,"2 μM",-7.1\n'
        'U_PM,"500 pM",-10.2\n'
        'U_FM,"250 fM",-11.5\n'
        'U_MM,"0.001 mM",-6.9\n'
        'U_M,"1e-6 M",-7.0\n'
        'C_GT_NM,">10000 nM",-5.1\n'
        'C_LE_UM,"≤ 0.2 µM",-9.9\n'
        'C_GE_UM,"≥ 5 μM",-5.4\n'
        'C_LT_PM,"< 500 pM",-10.8\n'
        'BAD_UNIT,"100 mg/mL",-6.0\n'
        'BAD_TEXT,"TBD",-6.1\n'
    )
    parsed = parse_wetlab_assay_data(assay_text=csv_units, modality="xc50")
    by_id = {r["construct_id"]: r for r in parsed["records"]}
    assert by_id["U_NM"]["conc_nm"] == pytest.approx(100.0, rel=1e-4)
    assert by_id["U_UM"]["conc_nm"] == pytest.approx(500.0, rel=1e-4)
    assert by_id["U_MICRO_1"]["conc_nm"] == pytest.approx(200.0, rel=1e-4)
    assert by_id["U_MICRO_2"]["conc_nm"] == pytest.approx(2000.0, rel=1e-4)
    assert by_id["U_PM"]["conc_nm"] == pytest.approx(0.5, rel=1e-4)
    assert by_id["U_FM"]["conc_nm"] == pytest.approx(2.5e-4, rel=1e-4)
    assert by_id["U_MM"]["conc_nm"] == pytest.approx(1000.0, rel=1e-4)
    assert by_id["U_M"]["conc_nm"] == pytest.approx(1000.0, rel=1e-4)

    cens_by_id = {c["construct_id"]: c for c in parsed["censored_records"]}
    assert set(cens_by_id.keys()) == {"C_GT_NM", "C_LE_UM", "C_GE_UM", "C_LT_PM"}
    assert cens_by_id["C_GT_NM"]["bound_nm"] == pytest.approx(10000.0, rel=1e-4)
    assert cens_by_id["C_GT_NM"]["censoring_direction"] == "right"
    assert cens_by_id["C_LE_UM"]["bound_nm"] == pytest.approx(200.0, rel=1e-4)
    assert cens_by_id["C_LE_UM"]["censoring_direction"] == "left"
    assert cens_by_id["C_GE_UM"]["bound_nm"] == pytest.approx(5000.0, rel=1e-4)
    assert cens_by_id["C_GE_UM"]["censoring_direction"] == "right"
    assert cens_by_id["C_LT_PM"]["bound_nm"] == pytest.approx(0.5, rel=1e-4)
    assert cens_by_id["C_LT_PM"]["censoring_direction"] == "left"

    for bad_id in ("BAD_UNIT", "BAD_TEXT"):
        ex = next(e for e in parsed["excluded_records"] if e["construct_id"] == bad_id)
        assert ex["modality"] == "xc50"
        assert "unparseable" in ex["reason"].lower()
        assert "No quantitative" not in ex["reason"]


def test_p1_review_2_named_ic50_beats_bare_xc50_on_same_row_and_censored_submodality_filter() -> None:
    # 2a. Explicit ic50_nm on the same row MUST win over bare xc50_nm (no xc50_metric)
    csv_same_row = (
        "construct_id,ic50_nm,xc50_nm\n"
        "ISO_SAME,10.0,1000.0\n"
        "OTHER_1,200.0,\n"
        "BARE_ONLY,,500.0\n"
    )
    res_same = parse_wetlab_assay_data(assay_text=csv_same_row, modality="xc50")
    kept = {r["construct_id"]: r for r in res_same["records"]}
    assert "ISO_SAME" in kept
    assert kept["ISO_SAME"]["conc_nm"] == pytest.approx(10.0, rel=1e-4)
    assert kept["ISO_SAME"]["metric_label"] == "IC50"
    assert "OTHER_1" in kept
    assert "BARE_ONLY" not in kept
    assert any(
        e["construct_id"] == "BARE_ONLY" and e.get("metric_label") == "XC50_UNSPECIFIED"
        for e in res_same["excluded_records"]
    )

    # 2b. selected_censored MUST be filtered to the dominant XC50 sub-modality (IC50 only, excluding EC50 & XC50_UNSPECIFIED censored!)
    csv_mixed_cens = (
        "construct_id,ic50_nm,ec50_nm,xc50_nm,vina_kcal_mol\n"
        "I_1,50,,,-9.5\n"
        "I_2,200,,,-8.3\n"
        "I_3,2000,,,-6.5\n"
        "I_CENS,>10000,,,-5.2\n"
        "E_CENS,,>5000,,-5.4\n"
        "B_CENS,,,>8000,-5.3\n"
    )
    cal = calibrate_dry_wet_sar(assay_text=csv_mixed_cens, modality="xc50", active_xc50_nm=1000.0, allow_embedded_fallback=True)
    assert cal["censored_count"] == 1
    assert [c["construct_id"] for c in cal["censored_records"]] == ["I_CENS"]
    assert cal["censored_records"][0]["metric_label"] == "IC50"


def test_p2_review_3_overall_qc_strict_variants_unknown_warning_and_single_row_dedup() -> None:
    payload = {
        "schema": "assaylink.figmol_wetlab_overlay.v1",
        "constructs": [
            {"construct_id": "OK_PASS", "overall_qc": "PASS", "kd_nm": 50.0, "vina_kcal_mol": -9.5},
            {"construct_id": "OK_WARN", "overall_qc": "WARN", "kd_nm": 200.0, "vina_kcal_mol": -8.4},
            {"construct_id": "OK_UNK", "overall_qc": "MYSTERY_STATUS", "kd_nm": 1500.0, "vina_kcal_mol": -6.8},
            {"construct_id": "F_FAILED", "overall_qc": "FAILED", "kd_nm": 30.0, "vina_kcal_mol": -9.1},
            {"construct_id": "F_REJECT", "overall_qc": "REJECT", "kd_nm": 40.0, "vina_kcal_mol": -9.0},
            {"construct_id": "F_REJECTED", "overall_qc": "REJECTED", "kd_nm": 45.0, "vina_kcal_mol": -8.9},
            {"construct_id": "F_INVALID", "overall_qc": "INVALID", "kd_nm": 55.0, "vina_kcal_mol": -8.8},
            {"construct_id": "F_BOOL", "overall_qc": False, "kd_nm": 60.0, "vina_kcal_mol": -8.7},
            {"construct_id": "F_STR_FALSE", "overall_qc": "false", "kd_nm": 65.0, "vina_kcal_mol": -8.6},
            {"construct_id": "F_INT_ZERO", "overall_qc": 0, "kd_nm": 70.0, "vina_kcal_mol": -8.5},
            {"construct_id": "F_STR_ZERO", "overall_qc": "0", "kd_nm": 75.0, "vina_kcal_mol": -8.4},
            # Single multi-modality row with FAIL MUST count as 1 exclusion, NOT 3!
            {"construct_id": "F_MULTI", "overall_qc": "FAIL", "kd_nm": 10.0, "ki_nm": 20.0, "ic50_nm": 30.0, "vina_kcal_mol": -9.9},
        ],
    }
    parsed = parse_wetlab_assay_data(assay_payload=payload, modality="kd", respect_qc_gates=True)
    kept_ids = {r["construct_id"] for r in parsed["records"]}
    assert kept_ids == {"OK_PASS", "OK_WARN"}
    assert parsed["overall_qc_fail_excluded_count"] == 9  # 8 variants + 1 deduplicated F_MULTI
    assert sum(1 for e in parsed["excluded_records"] if e["construct_id"] == "F_MULTI") == 1
    assert any(e["construct_id"] == "OK_UNK" and "unrecognized overall_qc" in e["reason"].lower() for e in parsed["excluded_records"])
    assert any("MYSTERY_STATUS" in w for w in parsed["warnings"])

    cal = calibrate_dry_wet_sar(assay_payload=payload, modality="kd", respect_qc_gates=True, allow_embedded_fallback=True)
    assert {m["ligand_id"] for m in cal["matched_compounds"]} == {"OK_PASS", "OK_WARN"}
    assert any("MYSTERY_STATUS" in w for w in cal["warnings"])
    assert any("9" in w and "overall_qc=FAIL" in w for w in cal["warnings"])

    cal_off = calibrate_dry_wet_sar(assay_payload=payload, modality="kd", respect_qc_gates=False, allow_embedded_fallback=True)
    assert "OK_UNK" in {m["ligand_id"] for m in cal_off["matched_compounds"]}


def test_p2_review_4_run_posebusters_gate_internal_fail_closed_and_clean_comments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = prepare_receptor(receptor_input=BENCHMARKS / "3HTB.cif", output_dir=tmp_path / "rec4", ph=7.4)
    native_lig = next(x for x in rec["extracted_ligands"] if x["resname"] == "JZ4")
    ref_sdf = native_lig["sdf_path"]
    assert ref_sdf is not None
    suppl = Chem.SDMolSupplier(ref_sdf, removeHs=False, sanitize=True)
    good_mol = Chem.AddHs(next(m for m in suppl if m is not None), addCoords=True)
    pose_path = tmp_path / "pose4.sdf"
    w = Chem.SDWriter(str(pose_path))
    w.write(good_mol)
    w.close()

    from posebusters import PoseBusters

    def _raise_bust(self: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Direct bust explosion")

    with monkeypatch.context() as mp:
        mp.setattr(PoseBusters, "bust", _raise_bust)
        pb_direct = run_posebusters_gate(
            pose_sdf=pose_path,
            receptor_path=rec["outputs"]["receptor_clean_pdb"],
            config="dock",
        )
    assert pb_direct["pb_valid"] is False
    assert pb_direct["pb_pass_ratio"] == 0.0
    assert any("posebusters_exception" in c for c in pb_direct["pb_failed_checks"])
    assert pb_direct["pb_not_evaluated_checks"] == ["all_checks_exception"]

    # Stale median-imputation comments must be cleaned from validation_rank.py
    vr_text = (Path(__file__).resolve().parents[1] / "src" / "figdock" / "science" / "validation_rank.py").read_text(encoding="utf-8")
    assert "median-imputed" not in vr_text
    assert "neutral median imputation (0.5)" not in vr_text


def test_p2_review_5_dual_paradigm_separate_rows_no_false_warning_and_preserves_x_no_ai_invariant(
    tmp_path: Path,
) -> None:
    rec = prepare_receptor(receptor_input=BENCHMARKS / "3HTB.cif", output_dir=tmp_path / "rec5", ph=7.4)
    native_lig = next(x for x in rec["extracted_ligands"] if x["resname"] == "JZ4")
    ref_sdf = native_lig["sdf_path"]
    assert ref_sdf is not None
    suppl = Chem.SDMolSupplier(ref_sdf, removeHs=False, sanitize=True)
    good_mol = Chem.AddHs(next(m for m in suppl if m is not None), addCoords=True)
    pose_path = tmp_path / "pose5.sdf"
    w = Chem.SDWriter(str(pose_path))
    w.write(good_mol)
    w.close()
    rec_pdb = rec["outputs"]["receptor_clean_pdb"]

    # Clean separate-row dual-paradigm leaderboard (Vina rows + Boltz-2 rows sharing parent_ids)
    sep_poses = [
        {"ligand_id": "CMP1_vina", "parent_id": "CMP1", "engine": "vina", "pose_rank": 1, "sdf_path": str(pose_path), "vina_kcal_mol": -9.5},
        {"ligand_id": "CMP2_vina", "parent_id": "CMP2", "engine": "vina", "pose_rank": 1, "sdf_path": str(pose_path), "vina_kcal_mol": -7.0},
        {"ligand_id": "CMP1_boltz2", "parent_id": "CMP1", "engine": "boltz2", "pose_rank": 1, "sdf_path": str(pose_path), "boltz2_affinity_pred": -2.0, "boltz2_affinity_prob": 0.95},
        {"ligand_id": "CMP2_boltz2", "parent_id": "CMP2", "engine": "boltz2", "pose_rank": 1, "sdf_path": str(pose_path), "boltz2_affinity_pred": 0.5, "boltz2_affinity_prob": 0.15},
    ]
    ranked_sep = validate_and_rank_poses(poses=sep_poses, receptor_path=rec_pdb, hard_pb_gate=True)
    assert ranked_sep["ranking_mode"] == "separate_row_multi_engine"
    assert ranked_sep["warnings"] == []
    by_id_sep = {r["ligand_id"]: r for r in ranked_sep["ranked_poses"]}
    assert by_id_sep["CMP1_vina"]["consensus_rank_score"] == pytest.approx(by_id_sep["CMP1_boltz2"]["consensus_rank_score"], abs=1e-4)
    assert by_id_sep["CMP1_vina"]["parent_evidence_fraction"] == pytest.approx(1.0, abs=1e-4)
    assert by_id_sep["CMP1_boltz2"]["parent_evidence_fraction"] == pytest.approx(1.0, abs=1e-4)


def test_reviewer_block_1_unknown_overall_qc_rejected_and_seqclone_qc_status() -> None:
    payload = {
        "schema": "assaylink.figmol_wetlab_overlay.v1",
        "constructs": [
            {"construct_id": "PASS_1", "overall_qc": "PASS", "kd_nm": 40.0, "vina_kcal_mol": -9.5},
            {"construct_id": "WARN_1", "overall_qc": "WARN", "kd_nm": 150.0, "vina_kcal_mol": -8.5},
            {"construct_id": "EMPTY_1", "overall_qc": "", "kd_nm": 500.0, "vina_kcal_mol": -7.8},
            {"construct_id": "NA_1", "overall_qc": "NA", "kd_nm": 900.0, "vina_kcal_mol": -7.2},
            {"construct_id": "UNSPEC_1", "overall_qc": "UNSPECIFIED", "kd_nm": 2000.0, "vina_kcal_mol": -6.5},
            # Non-empty unknown QC tokens MUST be rejected when respect_qc_gates=True!
            {"construct_id": "TOX_1", "overall_qc": "TOXIC", "kd_nm": 20.0, "vina_kcal_mol": -9.8},
            {"construct_id": "CONTAM_1", "overall_qc": "CONTAMINATED", "kd_nm": 30.0, "vina_kcal_mol": -9.6},
            {"construct_id": "PRECIP_1", "overall_qc": "PRECIPITATED", "kd_nm": 35.0, "vina_kcal_mol": -9.4},
            {"construct_id": "UNREC_1", "overall_qc": "UNRECOGNIZED", "kd_nm": 45.0, "vina_kcal_mol": -9.2},
            # SeqClone `qc_status` compatibility + strictest merge with `overall_qc`
            {"construct_id": "SEQ_FAIL", "qc_status": "FAIL", "kd_nm": 15.0, "vina_kcal_mol": -9.9},
            {"construct_id": "SEQ_MERGE_TOX", "overall_qc": "PASS", "qc_status": "TOXIC", "kd_nm": 25.0, "vina_kcal_mol": -9.7},
        ],
    }
    parsed_on = parse_wetlab_assay_data(assay_payload=payload, modality="kd", respect_qc_gates=True)
    kept_on = {r["construct_id"] for r in parsed_on["records"]}
    assert kept_on == {"PASS_1", "WARN_1", "EMPTY_1", "NA_1", "UNSPEC_1"}
    for rej_id in ("TOX_1", "CONTAM_1", "PRECIP_1", "UNREC_1", "SEQ_MERGE_TOX"):
        ex = next(e for e in parsed_on["excluded_records"] if e["construct_id"] == rej_id)
        assert "unrecognized overall_qc" in ex["reason"].lower()
    assert any(e["construct_id"] == "SEQ_FAIL" and "fail" in e["reason"].lower() for e in parsed_on["excluded_records"])

    cal_on = calibrate_dry_wet_sar(assay_payload=payload, modality="kd", respect_qc_gates=True, allow_embedded_fallback=True)
    assert {m["ligand_id"] for m in cal_on["matched_compounds"]} == {"PASS_1", "WARN_1", "EMPTY_1", "NA_1", "UNSPEC_1"}

    # Only included when respect_qc_gates=False
    cal_off = calibrate_dry_wet_sar(assay_payload=payload, modality="kd", respect_qc_gates=False, allow_embedded_fallback=True)
    kept_off = {m["ligand_id"] for m in cal_off["matched_compounds"]}
    assert {"TOX_1", "CONTAM_1", "PRECIP_1", "UNREC_1", "SEQ_FAIL", "SEQ_MERGE_TOX"}.issubset(kept_off)


def test_reviewer_block_2_assaylink_kd_method_steady_state_and_koff_status_upper_bound() -> None:
    payload = {
        "schema": "assaylink.figmol_wetlab_overlay.v1",
        "constructs": [
            # Steady-state & equilibrium Kd MUST NOT be blocked by k_off_identifiable=False or k_off_status!
            {"construct_id": "SS_OK", "overall_qc": "PASS", "kd_nm": 120.0, "kd_method": "steady_state", "k_off_identifiable": False, "k_off_status": "below_limit", "vina_kcal_mol": -8.8},
            {"construct_id": "EQ_OK", "overall_qc": "PASS", "kd_nm": 350.0, "kd_method": "equilibrium", "k_off_status": "drift", "vina_kcal_mol": -8.1},
            {"construct_id": "KIN_OK", "overall_qc": "PASS", "kd_nm": 1500.0, "kd_method": "kinetic", "k_off_identifiable": True, "k_off_status": "ok", "vina_kcal_mol": -6.7},
            # Kinetic Kd with k_off_status=drift / no_convergence (even WITHOUT k_off_identifiable column!) MUST be blocked!
            {"construct_id": "KIN_DRIFT", "overall_qc": "WARN", "kd_nm": 40.0, "kd_method": "kinetic", "k_off_status": "drift", "vina_kcal_mol": -9.3},
            {"construct_id": "KIN_NOCONV", "overall_qc": "WARN", "kd_nm": 60.0, "kd_method": "unreported", "k_off_status": "no_convergence", "vina_kcal_mol": -9.0},
            # AssayLink native kd_nm=None + kd_nm_upper_bound=5.0:
            # below_limit -> left-censored <= 5.0 nM in censored_records!
            {"construct_id": "UB_BELOW_LIMIT", "overall_qc": "WARN", "kd_nm": None, "kd_nm_upper_bound": 5.0, "k_off_status": "below_limit", "k_off_identifiable": False, "vina_kcal_mol": -10.2},
            # no k_off_status + k_off_identifiable=False -> left-censored <= 8.0 nM in censored_records!
            {"construct_id": "UB_LEGACY_FLAG", "overall_qc": "WARN", "kd_nm": None, "kd_nm_upper_bound": 8.0, "k_off_identifiable": False, "vina_kcal_mol": -9.9},
            # drift / no_convergence + kd_nm_upper_bound=5.0 -> MUST NOT enter censored_records!
            {"construct_id": "UB_DRIFT_BAD", "overall_qc": "WARN", "kd_nm": None, "kd_nm_upper_bound": 5.0, "k_off_status": "drift", "vina_kcal_mol": -9.5},
            {"construct_id": "UB_NOCONV_BAD", "overall_qc": "WARN", "kd_nm": None, "kd_nm_upper_bound": 5.0, "k_off_status": "no_convergence", "vina_kcal_mol": -9.4},
        ],
    }
    cal = calibrate_dry_wet_sar(assay_payload=payload, modality="kd", active_kd_nm=1000.0, respect_qc_gates=True, allow_embedded_fallback=True)
    kept_ids = {m["ligand_id"] for m in cal["matched_compounds"]}
    assert kept_ids == {"SS_OK", "EQ_OK", "KIN_OK"}

    cens_by_id = {c["construct_id"]: c for c in cal["censored_records"]}
    assert set(cens_by_id.keys()) == {"UB_BELOW_LIMIT", "UB_LEGACY_FLAG"}
    assert cens_by_id["UB_BELOW_LIMIT"]["censoring_direction"] == "left"
    assert cens_by_id["UB_BELOW_LIMIT"]["qualifier"] == "<="
    assert cens_by_id["UB_BELOW_LIMIT"]["bound_nm"] == pytest.approx(5.0)
    assert cens_by_id["UB_BELOW_LIMIT"]["one_sided_active_class"] is True
    assert cens_by_id["UB_LEGACY_FLAG"]["bound_nm"] == pytest.approx(8.0)
    assert any("censored" in w.lower() and "bias" in w.lower() for w in cal["warnings"])

    # drift & no_convergence MUST be in excluded_records and NEVER in censored_records
    for bad_id in ("KIN_DRIFT", "KIN_NOCONV", "UB_DRIFT_BAD", "UB_NOCONV_BAD"):
        assert bad_id not in cens_by_id
        assert any(e["construct_id"] == bad_id for e in cal["excluded_records"])


def test_reviewer_block_3_explicit_xc_metric_never_overwrites_named_ic50_ec50() -> None:
    payload = {
        "schema": "assaylink.figmol_wetlab_overlay.v1",
        "constructs": [
            {"construct_id": "NAMED_IC50", "xc50_metric": "EC50", "ic50_nm": 50.0},
            {"construct_id": "NAMED_EC50", "xc50_metric": "IC50", "ec50_nm": 80.0},
            {"construct_id": "BARE_WITH_META", "xc50_metric": "EC50", "xc50_nm": 120.0},
        ],
    }
    parsed = parse_wetlab_assay_data(assay_payload=payload, modality="xc50")
    # Dominant label is EC50 (count 2: NAMED_EC50 + BARE_WITH_META), while NAMED_IC50 MUST retain its true label "IC50"
    # and be cleanly separated into excluded_records with metric_label="IC50" (NEVER relabeled as "EC50"!)
    kept = {r["construct_id"]: r for r in parsed["records"]}
    assert set(kept.keys()) == {"NAMED_EC50", "BARE_WITH_META"}
    assert kept["NAMED_EC50"]["metric_label"] == "EC50"
    assert kept["BARE_WITH_META"]["metric_label"] == "EC50"
    ex_ic50 = next(e for e in parsed["excluded_records"] if e["construct_id"] == "NAMED_IC50")
    assert ex_ic50["metric_label"] == "IC50"

    # Single-row verification: xc50_metric="EC50" + ic50_nm=50 MUST stay "IC50"!
    single = parse_wetlab_assay_data(
        assay_payload={"constructs": [{"construct_id": "S1", "xc50_metric": "EC50", "ic50_nm": 50.0}]},
        modality="xc50",
    )
    assert single["records"][0]["metric_label"] == "IC50"
    assert single["records"][0]["conc_nm"] == pytest.approx(50.0)


def test_reviewer_block_4_family_weight_normalization_and_separate_row_expected_denominator(
    tmp_path: Path,
) -> None:
    rec = prepare_receptor(receptor_input=BENCHMARKS / "3HTB.cif", output_dir=tmp_path / "rec_b4", ph=7.4)
    native_lig = next(x for x in rec["extracted_ligands"] if x["resname"] == "JZ4")
    ref_sdf = native_lig["sdf_path"]
    assert ref_sdf is not None
    suppl = Chem.SDMolSupplier(ref_sdf, removeHs=False, sanitize=True)
    good_mol = Chem.AddHs(next(m for m in suppl if m is not None), addCoords=True)
    pose_path = tmp_path / "pose_b4.sdf"
    w = Chem.SDWriter(str(pose_path))
    w.write(good_mol)
    w.close()
    rec_pdb = rec["outputs"]["receptor_clean_pdb"]

    # 4a. separate_row_multi_engine: classic has BOTH vina+vinardo while boltz2 has ONLY boltz2_affinity_pred.
    # Each active engine family MUST normalize to 3.0 (vina=1.5, vinardo=1.5, boltz2_affinity_pred=3.0),
    # and #1 Boltz-2 MUST have evidence_fraction=1.0 and beat mid-pack classic (NEVER crushed to 0.4545)!
    sep_asym = [
        {"ligand_id": "C_BEST", "parent_id": "P1", "engine": "vina", "pose_rank": 1, "sdf_path": str(pose_path), "vina_kcal_mol": -9.5, "vinardo_kcal_mol": -9.2},
        {"ligand_id": "C_MID", "parent_id": "P2", "engine": "vina", "pose_rank": 1, "sdf_path": str(pose_path), "vina_kcal_mol": -8.0, "vinardo_kcal_mol": -7.8},
        {"ligand_id": "C_WORST", "parent_id": "P3", "engine": "vina", "pose_rank": 1, "sdf_path": str(pose_path), "vina_kcal_mol": -6.0, "vinardo_kcal_mol": -5.8},
        {"ligand_id": "B_BEST", "parent_id": "P1", "engine": "boltz2", "pose_rank": 1, "sdf_path": str(pose_path), "boltz2_affinity_pred": -2.2},
        {"ligand_id": "B_WORST", "parent_id": "P3", "engine": "boltz2", "pose_rank": 1, "sdf_path": str(pose_path), "boltz2_affinity_pred": 0.8},
    ]
    r_sep = validate_and_rank_poses(poses=sep_asym, receptor_path=rec_pdb, hard_pb_gate=True)
    assert r_sep["ranking_mode"] == "separate_row_multi_engine"
    assert r_sep["warnings"] == []
    mw_sep = r_sep["metric_weights"]
    assert mw_sep["vina_kcal_mol"] == pytest.approx(1.5, abs=1e-4)
    assert mw_sep["vinardo_kcal_mol"] == pytest.approx(1.5, abs=1e-4)
    assert mw_sep["boltz2_affinity_pred"] == pytest.approx(3.0, abs=1e-4)

    by_id_s = {r["ligand_id"]: r for r in r_sep["ranked_poses"]}
    assert by_id_s["B_BEST"]["evidence_fraction"] == pytest.approx(1.0, abs=1e-4)
    assert by_id_s["B_BEST"]["imputed_metric_count"] == 0
    assert by_id_s["B_BEST"]["consensus_rank_score"] == pytest.approx(by_id_s["C_BEST"]["consensus_rank_score"], abs=1e-4)
    assert by_id_s["B_BEST"]["consensus_rank_score"] > by_id_s["C_MID"]["consensus_rank_score"]

    # 4b. unified_row with vina+vinardo+boltz2: classic family normalizes to 1.5+1.5=3.0 (no double-weight bias),
    # AND X_NO_AI_DATA (missing boltz2) MUST still trail P3!
    uni_poses = [
        {"ligand_id": "P1", "parent_id": "P1", "engine": "vina", "pose_rank": 1, "sdf_path": str(pose_path), "vina_kcal_mol": -9.5, "vinardo_kcal_mol": -9.3, "boltz2_affinity_pred": -2.0},
        {"ligand_id": "P2", "parent_id": "P2", "engine": "vina", "pose_rank": 1, "sdf_path": str(pose_path), "vina_kcal_mol": -9.0, "vinardo_kcal_mol": -8.8, "boltz2_affinity_pred": -1.0},
        {"ligand_id": "P3", "parent_id": "P3", "engine": "vina", "pose_rank": 1, "sdf_path": str(pose_path), "vina_kcal_mol": -8.5, "vinardo_kcal_mol": -8.3, "boltz2_affinity_pred": 0.0},
        {"ligand_id": "X_NO_AI_DATA", "parent_id": "X_NO_AI_DATA", "engine": "vina", "pose_rank": 1, "sdf_path": str(pose_path), "vina_kcal_mol": -8.0, "vinardo_kcal_mol": -7.8},
    ]
    r_uni = validate_and_rank_poses(poses=uni_poses, receptor_path=rec_pdb, hard_pb_gate=True)
    assert r_uni["ranking_mode"] == "unified_row"
    mw_uni = r_uni["metric_weights"]
    assert mw_uni["vina_kcal_mol"] + mw_uni["vinardo_kcal_mol"] == pytest.approx(3.0, abs=1e-4)
    assert mw_uni["boltz2_affinity_pred"] == pytest.approx(3.0, abs=1e-4)
    by_id_u = {r["ligand_id"]: r for r in r_uni["ranked_poses"]}
    assert by_id_u["P3"]["consensus_rank"] < by_id_u["X_NO_AI_DATA"]["consensus_rank"]
    assert by_id_u["P3"]["consensus_rank_score"] > by_id_u["X_NO_AI_DATA"]["consensus_rank_score"]
    assert by_id_u["X_NO_AI_DATA"]["evidence_fraction"] < 1.0


def test_final_3_assaylink_contract_and_pandas_nan_boundaries() -> None:
    # 1. Fail-closed kinetic_gate_applies: CSV NA/- or third-party model names (`langmuir_1to1`, `two_state`)
    # MUST NOT bypass k_off gate (only `steady_state` & `equilibrium` are exempt!).
    csv_bypass = (
        "construct_id,overall_qc,kd_nm,kd_method,k_off_identifiable,k_off_status\n"
        "CSV_NA_DRIFT,WARN,25.0,NA,false,drift\n"
        "CSV_DASH_NOCONV,WARN,30.0,-,false,no_convergence\n"
        "MODEL_DRIFT,WARN,35.0,langmuir_1to1,false,drift\n"
        "SS_EXEMPT,PASS,80.0,steady_state,false,below_limit\n"
        "EQ_EXEMPT,PASS,120.0,equilibrium,false,drift\n"
    )
    res_kin = parse_wetlab_assay_data(assay_text=csv_bypass, modality="kd", respect_qc_gates=True)
    assert {r["construct_id"] for r in res_kin["records"]} == {"SS_EXEMPT", "EQ_EXEMPT"}
    excl_ids = {e["construct_id"] for e in res_kin["excluded_records"]}
    assert {"CSV_NA_DRIFT", "CSV_DASH_NOCONV", "MODEL_DRIFT"}.issubset(excl_ids)

    # 2. AssayLink Pydantic default `k_off_status="unreported"` + CSV `NA`/`-` with `k_off_identifiable=False`
    # and `kd_nm_upper_bound > 0` MUST be captured as left-censored <= bound in `censored_records`,
    # while `drift` / `no_convergence` MUST NEVER become a censored upper bound!
    ub_payload = {
        "constructs": [
            {"construct_id": "UB_UNREPORTED", "overall_qc": "WARN", "kd_nm": None, "kd_nm_upper_bound": 5.0, "k_off_identifiable": False, "k_off_status": "unreported"},
            {"construct_id": "UB_CSV_NA", "overall_qc": "WARN", "kd_nm": None, "kd_nm_upper_bound": 7.5, "k_off_identifiable": False, "k_off_status": "NA"},
            {"construct_id": "UB_CSV_DASH", "overall_qc": "WARN", "kd_nm": None, "kd_nm_upper_bound": 9.0, "k_off_identifiable": False, "k_off_status": "-"},
            {"construct_id": "UB_DRIFT", "overall_qc": "WARN", "kd_nm": None, "kd_nm_upper_bound": 5.0, "k_off_identifiable": False, "k_off_status": "drift"},
            {"construct_id": "UB_NOCONV", "overall_qc": "WARN", "kd_nm": None, "kd_nm_upper_bound": 5.0, "k_off_identifiable": False, "k_off_status": "no_convergence"},
        ]
    }
    res_ub = parse_wetlab_assay_data(assay_payload=ub_payload, modality="kd", respect_qc_gates=True)
    cens_by_id = {c["construct_id"]: c for c in res_ub["censored_records"]}
    assert set(cens_by_id.keys()) == {"UB_UNREPORTED", "UB_CSV_NA", "UB_CSV_DASH"}
    assert cens_by_id["UB_UNREPORTED"]["censoring_direction"] == "left"
    assert cens_by_id["UB_UNREPORTED"]["qualifier"] == "<="
    assert cens_by_id["UB_UNREPORTED"]["bound_nm"] == pytest.approx(5.0)
    assert "UB_DRIFT" not in cens_by_id and "UB_NOCONV" not in cens_by_id

    # 3. pandas `nan` / `float("nan")` in `overall_qc` MUST be treated as unspecified (same as NA/None),
    # NOT rejected as an unknown QC status!
    nan_payload = {
        "constructs": [
            {"construct_id": "PD_FLOAT_NAN", "overall_qc": float("nan"), "kd_nm": 100.0},
            {"construct_id": "PD_STR_NAN", "overall_qc": "nan", "kd_nm": 200.0},
            {"construct_id": "PD_STR_NAN_UP", "overall_qc": "NaN", "kd_nm": 300.0},
            {"construct_id": "REAL_UNKNOWN", "overall_qc": "TOXIC", "kd_nm": 50.0},
        ]
    }
    res_nan = parse_wetlab_assay_data(assay_payload=nan_payload, modality="kd", respect_qc_gates=True)
    assert {r["construct_id"] for r in res_nan["records"]} == {"PD_FLOAT_NAN", "PD_STR_NAN", "PD_STR_NAN_UP"}
    assert res_nan["unknown_overall_qc_values"] == ["TOXIC"]



