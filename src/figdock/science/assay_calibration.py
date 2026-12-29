"""Dry-wet SAR calibration & enrichment validation (read-only AssayLink -> FigDock closed loop).

Scientific & statistical rigor:
  - Strictly read-only ingestion of AssayLink `assaylink.figmol_wetlab_overlay.v1` JSON,
    `assaylink_summary.csv`, or generic `ligand_id,kd_nm|ic50_nm` CSV/TSV tables (5 MB file cap).
  - Respects AssayLink statistical QC gates transparently (ZERO silent drops):
      * Excludes SPR records where `k_off_identifiable == False` (censored upper bound only).
      * Excludes 4PL ELISA records where `fdr_pass == False` (failed Benjamini-Hochberg FDR).
  - Aggregates technical replicates sharing a normalized `construct_id` via geometric mean of `conc_nm`
    (= arithmetic mean of `pActivity` and `ΔG_exp`) to prevent pseudo-replication inflation.
  - Strictly separates physical modalities (NEVER pools thermodynamic Kd with Cheng-Prusoff IC50/EC50!).
      * Kd (nM): `pKd = 9 - log10(Kd_nM)`, `dG_exp = RT * (ln(Kd_nM) - 9*ln(10))` (never underflows!).
      * IC50/EC50 (nM): `pActivity = 9 - log10(XC50_nM)`, `dG_app = RT * (ln(XC50_nM) - 9*ln(10))`.
  - Computes exact tie-aware Fawcett/Mann-Whitney ROC-AUC, EF@10%/EF@20%, Spearman rho, Pearson r, R^2,
    RMSE/MAE, and renders a publication-grade 2-panel vector SVG with exact box-clipped OLS trendline
    and XML 1.0 control-character sanitization.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from pathlib import Path
from typing import Any, Literal
from xml.sax.saxutils import escape

import numpy as np
from scipy.stats import pearsonr, spearmanr

from figdock.security import safe_hex_color, validate_safe_path

# CODATA 2018 gas constant in kcal/(mol*K) * 298.15 K
_R_KCAL_MOL_K = 1.98720425864083e-3
_TEMP_K = 298.15
RT_298K_KCAL_MOL = _R_KCAL_MOL_K * _TEMP_K  # 0.592485 kcal/mol
_LN_1E9 = 9.0 * math.log(10.0)
_MAX_ASSAY_FILE_BYTES = 5 * 1024 * 1024
_MAX_ABS_SCORE = 1e6
_XML10_ILLEGAL_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
_INLINE_UNIT_FACTORS_TO_NM: dict[str, float] = {
    "fm": 1e-6,
    "fM": 1e-6,
    "pm": 1e-3,
    "pM": 1e-3,
    "nm": 1.0,
    "nM": 1.0,
    "um": 1e3,
    "uM": 1e3,
    "µm": 1e3,
    "µM": 1e3,
    "μm": 1e3,
    "μM": 1e3,
    "mM": 1e6,
    "M": 1e9,
}
_UNIT_ALT = r"(?:fM|fm|pM|pm|nM|nm|uM|um|µM|µm|μM|μm|mM|M)"
_NUM_ALT = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_EXACT_VALUE_RE = re.compile(rf"^\s*(?:=\s*)?({_NUM_ALT})(?:\s*({_UNIT_ALT}))?\s*$")
_CENSORED_VALUE_RE = re.compile(rf"^\s*(>=|<=|≥|≤|>|<)\s*({_NUM_ALT})(?:\s*({_UNIT_ALT}))?\s*$")
_EXACT_EQ_RE = re.compile(rf"^\s*=\s*({_NUM_ALT})\s*$")
_NULL_SENTINELS = {"", "nan", "none", "null", "na", "n/a", "-"}
_QC_PASS_TOKENS = {"PASS", "PASSED", "OK", "VALID", "TRUE", "1", "YES"}
_QC_WARN_TOKENS = {"WARN", "WARNING", "CAUTION", "FLAG", "FLAGGED"}
_QC_FAIL_TOKENS = {"FAIL", "FAILED", "REJECT", "REJECTED", "INVALID", "ERROR", "FALSE", "0", "NO"}
_QC_UNSPEC_TOKENS = {"", "UNSPECIFIED", "NA", "N/A", "NONE", "NULL", "NAN", "-"}
_QC_SEVERITY: dict[str, int] = {"unspecified": 0, "pass": 1, "warn": 2, "unknown": 3, "fail": 4}
_EQUILIBRIUM_KD_METHODS = {"steady_state", "equilibrium"}
_UNREPORTED_KOFF_STATUSES = _NULL_SENTINELS | {"unreported"}
_BAD_KOFF_STATUSES = {"below_limit", "drift", "no_convergence"}
_NON_BOUND_KOFF_STATUSES = {"drift", "no_convergence"}


def _xml_safe(text: str) -> str:
    """Strip XML 1.0 illegal control characters and XML-escape special characters."""
    return escape(_XML10_ILLEGAL_RE.sub("", str(text)))


def nm_to_pactivity(conc_nm: float) -> float:
    """Convert nanomolar concentration (> 0) to pKd / pIC50 (`9 - log10(nM)`)."""
    val = float(conc_nm)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"Concentration (nM) must be strictly > 0 and finite; got {conc_nm}.")
    return 9.0 - math.log10(val)


def nm_to_dg_kcal_mol(conc_nm: float, temp_k: float = _TEMP_K) -> float:
    """Convert nanomolar dissociation constant (> 0) to Gibbs free energy `RT ln(Kd_M)` without underflow."""
    val = float(conc_nm)
    t_val = float(temp_k)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"Concentration (nM) must be strictly > 0 and finite; got {conc_nm}.")
    if not math.isfinite(t_val) or t_val <= 0.0:
        raise ValueError(f"Temperature (K) must be strictly > 0 and finite; got {temp_k}.")
    # Avoid underflowing `val * 1e-9` to 0.0 for tiny sub-femtomolar floats!
    return (_R_KCAL_MOL_K * t_val) * (math.log(val) - _LN_1E9)


def _pactivity_to_nm(p_val: float | None) -> float | None:
    if p_val is None or not math.isfinite(p_val):
        return None
    if not (-15.0 <= p_val <= 25.0):
        return None
    try:
        nm = 10.0 ** (9.0 - p_val)
    except OverflowError:
        return None
    return nm if (math.isfinite(nm) and nm > 0.0) else None


def _um_to_nm(um_val: float | None) -> float | None:
    if um_val is None or not math.isfinite(um_val):
        return None
    nm = um_val * 1000.0
    return nm if math.isfinite(nm) else None


def _parse_optional_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    s = str(val).strip()
    if not s or s.lower() in ("nan", "none", "null", "na", "n/a", "-"):
        return None
    eq_m = _EXACT_EQ_RE.match(s)
    if eq_m:
        s = eq_m.group(1)
    try:
        f = float(s)
        return f if math.isfinite(f) else None
    except ValueError:
        return None


def _parse_censored_value(val: Any) -> tuple[float, str, str, str] | None:
    """Parse censored numeric qualifiers (`>`, `<`, `>=`, `<=`, `≥`, `≤`) without inline unit conversion.

    Returns `(bound_float, normalized_qualifier, raw_direction, raw_text)` where `raw_direction` is
    `"right"` for `>`/`>=` and `"left"` for `<`/`<=` in the input's native numeric scale.
    """
    if val is None or isinstance(val, (bool, int, float)):
        return None
    s = str(val).strip()
    m = _CENSORED_VALUE_RE.match(s)
    if not m or m.group(3) is not None:
        return None
    raw_q, num_s = m.group(1), m.group(2)
    try:
        f = float(num_s)
    except ValueError:
        return None
    if not math.isfinite(f):
        return None
    q_map = {"≥": ">=", "≤": "<=", ">=": ">=", "<=": "<=", ">": ">", "<": "<"}
    norm_q = q_map[raw_q]
    direction = "right" if norm_q in (">", ">=") else "left"
    return f, norm_q, direction, s


def _parse_assay_cell(
    val: Any,
    scale: Literal["nm", "um", "pactivity"],
) -> dict[str, Any]:
    """Parse an assay concentration or pActivity cell into exact nM, censored nM bound, empty, or unparseable.

    Supports inline molar units (`fM`, `pM`, `nM`, `uM`, `µM`, `μM`, `mM`, `M`) on concentration columns
    (including censored forms like `">10000 nM"`, `"≤ 0.2 µM"`) and explicitly surfaces unparseable non-empty
    strings instead of misreporting them as missing values.
    """
    if val is None:
        return {"kind": "empty"}
    if isinstance(val, bool):
        return {"kind": "unparseable", "raw_value": str(val)}
    if isinstance(val, (int, float)):
        f = float(val)
        if not math.isfinite(f):
            return {"kind": "empty"} if math.isnan(f) else {"kind": "unparseable", "raw_value": str(val)}
        if scale == "nm":
            return {"kind": "exact", "conc_nm": f, "raw_value": str(val)}
        if scale == "um":
            nm = _um_to_nm(f)
            return {"kind": "exact", "conc_nm": nm, "raw_value": str(val)} if nm is not None else {"kind": "unparseable", "raw_value": str(val)}
        nm = _pactivity_to_nm(f)
        return {"kind": "exact", "conc_nm": nm, "raw_value": str(val)} if nm is not None else {"kind": "unparseable", "raw_value": str(val)}

    s = str(val).strip()
    if s.lower() in _NULL_SENTINELS:
        return {"kind": "empty"}

    # 1. Exact numeric value (optional `=` prefix and optional inline molar unit for concentration scales)
    exact_m = _EXACT_VALUE_RE.match(s)
    if exact_m:
        num_s, unit_s = exact_m.group(1), exact_m.group(2)
        try:
            f = float(num_s)
        except ValueError:
            return {"kind": "unparseable", "raw_value": s}
        if not math.isfinite(f):
            return {"kind": "unparseable", "raw_value": s}
        if unit_s is not None:
            if scale == "pactivity":
                return {"kind": "unparseable", "raw_value": s}
            nm = f * _INLINE_UNIT_FACTORS_TO_NM[unit_s]
            return {"kind": "exact", "conc_nm": nm, "raw_value": s, "inline_unit": unit_s} if math.isfinite(nm) else {"kind": "unparseable", "raw_value": s}
        if scale == "nm":
            return {"kind": "exact", "conc_nm": f, "raw_value": s}
        if scale == "um":
            nm = _um_to_nm(f)
            return {"kind": "exact", "conc_nm": nm, "raw_value": s} if nm is not None else {"kind": "unparseable", "raw_value": s}
        nm = _pactivity_to_nm(f)
        return {"kind": "exact", "conc_nm": nm, "raw_value": s} if nm is not None else {"kind": "unparseable", "raw_value": s}

    # 2. Censored qualifier (`>`, `<`, `>=`, `<=`, `≥`, `≤`) with optional inline molar unit
    cens_m = _CENSORED_VALUE_RE.match(s)
    if cens_m:
        raw_q, num_s, unit_s = cens_m.group(1), cens_m.group(2), cens_m.group(3)
        try:
            f = float(num_s)
        except ValueError:
            return {"kind": "unparseable", "raw_value": s}
        if not math.isfinite(f):
            return {"kind": "unparseable", "raw_value": s}
        q_map = {"≥": ">=", "≤": "<=", ">=": ">=", "<=": "<=", ">": ">", "<": "<"}
        norm_q = q_map[raw_q]
        raw_dir = "right" if norm_q in (">", ">=") else "left"
        if unit_s is not None:
            if scale == "pactivity":
                return {"kind": "unparseable", "raw_value": s}
            bound_nm = f * _INLINE_UNIT_FACTORS_TO_NM[unit_s]
            if not math.isfinite(bound_nm) or bound_nm <= 0.0:
                return {"kind": "unparseable", "raw_value": s}
            return {
                "kind": "censored",
                "bound_nm": bound_nm,
                "qualifier": norm_q,
                "censoring_direction": raw_dir,
                "raw_value": s,
                "inline_unit": unit_s,
            }
        if scale == "pactivity":
            nm = _pactivity_to_nm(f)
            if nm is None or nm <= 0.0:
                return {"kind": "unparseable", "raw_value": s}
            flip_q = {">": "<", ">=": "<=", "<": ">", "<=": ">="}[norm_q]
            flip_dir = "left" if raw_dir == "right" else "right"
            return {
                "kind": "censored",
                "bound_nm": nm,
                "qualifier": flip_q,
                "censoring_direction": flip_dir,
                "raw_value": s,
            }
        bound_nm_opt = f if scale == "nm" else _um_to_nm(f)
        if bound_nm_opt is None or bound_nm_opt <= 0.0:
            return {"kind": "unparseable", "raw_value": s}
        return {
            "kind": "censored",
            "bound_nm": bound_nm_opt,
            "qualifier": norm_q,
            "censoring_direction": raw_dir,
            "raw_value": s,
        }

    return {"kind": "unparseable", "raw_value": s}


def _classify_overall_qc(raw_val: Any) -> tuple[str, Literal["pass", "warn", "fail", "unspecified", "unknown"]]:
    """Strictly classify `overall_qc` values without falsy-boolean short-circuiting."""
    if raw_val is None:
        return "UNSPECIFIED", "unspecified"
    if isinstance(raw_val, bool):
        return ("PASS", "pass") if raw_val else ("False", "fail")
    if isinstance(raw_val, (int, float)):
        fv = float(raw_val)
        if math.isnan(fv):
            return "UNSPECIFIED", "unspecified"
        if math.isfinite(fv):
            if raw_val == 0:
                return "0", "fail"
            if raw_val == 1:
                return "1", "pass"
        return str(raw_val), "unknown"
    s = str(raw_val).strip()
    u = s.upper()
    if u in _QC_UNSPEC_TOKENS:
        return "UNSPECIFIED", "unspecified"
    if u in _QC_PASS_TOKENS:
        return s, "pass"
    if u in _QC_WARN_TOKENS:
        return s, "warn"
    if u in _QC_FAIL_TOKENS:
        return s, "fail"
    return s, "unknown"


def _resolve_row_qc(
    norm: dict[str, Any],
) -> tuple[str, Literal["pass", "warn", "fail", "unspecified", "unknown"]]:
    """Read both `overall_qc` and SeqClone `qc_status` columns and merge strictly by highest severity."""
    ov_lbl, ov_cls = _classify_overall_qc(norm.get("overall_qc"))
    qs_lbl, qs_cls = _classify_overall_qc(norm.get("qc_status"))
    if _QC_SEVERITY[qs_cls] > _QC_SEVERITY[ov_cls]:
        return qs_lbl, qs_cls
    return ov_lbl, ov_cls


def _parse_sane_score(val: Any) -> float | None:
    f = _parse_optional_float(val)
    if f is None or abs(f) > _MAX_ABS_SCORE:
        return None
    return f


def _parse_optional_bool(val: Any) -> bool | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in ("true", "1", "yes", "y", "pass"):
        return True
    if s in ("false", "0", "no", "n", "fail"):
        return False
    return None


def _norm_id(raw: str) -> str:
    return "".join(ch for ch in raw.strip().lower() if ch.isalnum() or ch in ("_", "-"))


def _aggregate_replicates(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Collapse technical replicates sharing the exact `(construct_id, metric_label)` via geometric mean of `conc_nm`.

    NEVER pools distinct assay semantics (e.g. biochemical IC50 vs cellular EC50) into one geometric mean!
    """
    if not records:
        return [], 0
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    order: list[tuple[str, str]] = []
    for rec in records:
        key = (rec["construct_id"].strip().lower(), str(rec.get("metric_label") or rec.get("modality") or "").strip().upper())
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(rec)

    collapsed: list[dict[str, Any]] = []
    merged_count = 0
    ln10 = math.log(10.0)
    for key in order:
        grp = groups[key]
        if len(grp) == 1:
            one = dict(grp[0])
            one["replicate_count"] = 1
            one["replicate_pactivity_sd"] = None
            collapsed.append(one)
            continue
        merged_count += len(grp) - 1
        ln_concs = [math.log(float(r.get("conc_nm_exact") or r["conc_nm"])) for r in grp]
        mean_ln = float(np.mean(ln_concs))
        geom_nm = math.exp(mean_ln)
        pacts = [9.0 - (ln_c / ln10) for ln_c in ln_concs]
        mean_pact = float(np.mean(pacts))
        sd_pact = round(float(np.std(pacts, ddof=1)), 4) if len(pacts) > 1 else None
        mean_dg = (_R_KCAL_MOL_K * _TEMP_K) * (mean_ln - _LN_1E9)
        first = dict(grp[0])
        first["conc_nm"] = float(f"{geom_nm:.6g}")
        first["conc_nm_exact"] = geom_nm
        first["pactivity"] = round(mean_pact, 4)
        first["dg_exp_kcal_mol"] = round(mean_dg, 3)
        first["replicate_count"] = len(grp)
        first["replicate_pactivity_sd"] = sd_pact
        emb_vinas = [float(r["embedded_vina_kcal_mol"]) for r in grp if r.get("embedded_vina_kcal_mol") is not None]
        emb_boltz = [float(r["embedded_boltz2_affinity_pred"]) for r in grp if r.get("embedded_boltz2_affinity_pred") is not None]
        first["embedded_vina_kcal_mol"] = round(float(np.mean(emb_vinas)), 3) if emb_vinas else None
        first["embedded_boltz2_affinity_pred"] = round(float(np.mean(emb_boltz)), 3) if emb_boltz else None
        collapsed.append(first)
    return collapsed, merged_count


def _extract_modality_signal(
    item: dict[str, Any],
    candidates: tuple[tuple[str, Literal["nm", "um", "pactivity"], str], ...],
) -> dict[str, Any]:
    """Extract first valid exact or censored signal in priority order, or surface first unparseable non-empty cell."""
    first_unparseable: dict[str, Any] | None = None
    for col, scale, default_lbl in candidates:
        if col not in item:
            continue
        parsed = _parse_assay_cell(item.get(col), scale)
        kind = parsed["kind"]
        if kind == "exact":
            return {
                "conc_nm": float(parsed["conc_nm"]),
                "censored": None,
                "unparseable": None,
                "label": default_lbl,
                "column": col,
            }
        if kind == "censored":
            cens_d = dict(parsed)
            cens_d["metric_label"] = default_lbl
            cens_d["column"] = col
            return {
                "conc_nm": None,
                "censored": cens_d,
                "unparseable": None,
                "label": default_lbl,
                "column": col,
            }
        if kind == "unparseable" and first_unparseable is None:
            first_unparseable = {
                "column": col,
                "raw_value": parsed["raw_value"],
                "metric_label": default_lbl,
            }
    return {
        "conc_nm": None,
        "censored": None,
        "unparseable": first_unparseable,
        "label": candidates[0][2] if candidates else "",
        "column": first_unparseable["column"] if first_unparseable else None,
    }


def _extract_assay_signals(item: dict[str, Any]) -> dict[str, Any]:
    """Extract quantitative, censored, AND unparseable Kd, Ki, and XC50 signals + exact metric labels."""
    kd_candidates: tuple[tuple[str, Literal["nm", "um", "pactivity"], str], ...] = (
        ("kd_nm", "nm", "Kd"),
        ("kd_um", "um", "Kd"),
        ("pkd", "pactivity", "Kd"),
    )
    ki_candidates: tuple[tuple[str, Literal["nm", "um", "pactivity"], str], ...] = (
        ("ki_nm", "nm", "Ki"),
        ("ki_um", "um", "Ki"),
        ("pki", "pactivity", "Ki"),
    )
    named_xc_candidates: tuple[tuple[str, Literal["nm", "um", "pactivity"], str], ...] = (
        ("ic50_nm", "nm", "IC50"),
        ("ec50_nm", "nm", "EC50"),
        ("ic50_um", "um", "IC50"),
        ("ec50_um", "um", "EC50"),
        ("pic50", "pactivity", "IC50"),
        ("pec50", "pactivity", "EC50"),
    )
    explicit_xc_metric = str(item.get("xc50_metric") or "").strip().upper()
    bare_xc_label = explicit_xc_metric or "XC50_UNSPECIFIED"
    # `explicit_xc_metric` ONLY labels bare `xc50_nm`/`xc50_um` — NEVER overwrites named `ic50_nm`/`ec50_nm` columns!
    bare_xc_candidates: tuple[tuple[str, Literal["nm", "um", "pactivity"], str], ...] = (
        ("xc50_nm", "nm", bare_xc_label),
        ("xc50_um", "um", bare_xc_label),
    )

    # Named columns (`ic50_nm`/`ec50_nm`/...) ALWAYS take priority over bare `xc50_nm` when `xc50_metric` is absent!
    xc_candidates = (
        (bare_xc_candidates + named_xc_candidates)
        if explicit_xc_metric
        else (named_xc_candidates + bare_xc_candidates)
    )

    kd_sig = _extract_modality_signal(item, kd_candidates)
    ki_sig = _extract_modality_signal(item, ki_candidates)
    xc_sig = _extract_modality_signal(item, xc_candidates)

    return {
        "kd_nm": kd_sig["conc_nm"],
        "kd_censored": kd_sig["censored"],
        "kd_unparseable": kd_sig["unparseable"],
        "ki_nm": ki_sig["conc_nm"],
        "ki_censored": ki_sig["censored"],
        "ki_unparseable": ki_sig["unparseable"],
        "xc50_nm": xc_sig["conc_nm"],
        "xc50_label": xc_sig["label"] or "XC50_UNSPECIFIED",
        "xc50_censored": xc_sig["censored"],
        "xc50_unparseable": xc_sig["unparseable"],
    }


def _extract_conc_and_metric(item: dict[str, Any]) -> tuple[float | None, float | None, str]:
    """Backwards-compatible wrapper returning `(kd_nm, xc50_nm, xc50_label)` (bare `xc50_nm` -> `XC50_UNSPECIFIED`)."""
    sig = _extract_assay_signals(item)
    return sig["kd_nm"], sig["xc50_nm"], sig["xc50_label"]


def parse_wetlab_assay_data(
    *,
    assay_text: str | None = None,
    assay_path: str | Path | None = None,
    assay_payload: dict[str, Any] | None = None,
    modality: Literal["auto", "kd", "ki", "xc50"] = "auto",
    respect_qc_gates: bool = True,
) -> dict[str, Any]:
    """Parse read-only AssayLink v1 JSON, AssayLink summary CSV, or generic Kd/Ki/IC50 CSV/TSV."""
    source_format = "unknown"
    raw_text: str | None = assay_text
    payload: dict[str, Any] | None = assay_payload

    if assay_path is not None:
        safe = validate_safe_path(assay_path, must_exist=True, allowed_suffixes={".json", ".csv", ".tsv", ".txt"})
        if safe.stat().st_size > _MAX_ASSAY_FILE_BYTES:
            raise ValueError(f"Assay file `{safe.name}` exceeds 5 MB safety limit.")
        raw_text = safe.read_text(encoding="utf-8", errors="replace")

    if raw_text is not None and len(raw_text.encode("utf-8")) > _MAX_ASSAY_FILE_BYTES:
        raise ValueError("Assay text payload exceeds 5 MB safety limit.")

    if payload is None and raw_text is not None:
        stripped = raw_text.lstrip()
        if stripped.startswith("{") or stripped.startswith("["):
            parsed_json = json.loads(raw_text)
            if isinstance(parsed_json, dict):
                payload = parsed_json
            elif isinstance(parsed_json, list):
                payload = {"constructs": parsed_json}
            else:
                raise ValueError("Unsupported JSON top-level structure for wet-lab assay data.")

    kd_records: list[dict[str, Any]] = []
    ki_records: list[dict[str, Any]] = []
    xc50_records: list[dict[str, Any]] = []
    censored_records: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    saw_kd_signal = False
    saw_ki_signal = False
    saw_xc50_signal = False
    overall_qc_fail_count = 0
    unknown_qc_values: set[str] = set()
    unknown_qc_row_count = 0
    parse_warnings: list[str] = []

    def _record_censored(
        *,
        cid: str,
        mod_name: str,
        cens: dict[str, Any],
        overall_qc: str,
        emb_vina: float | None,
        emb_boltz: float | None,
    ) -> None:
        bound_nm = float(cens["bound_nm"])
        qual = str(cens["qualifier"])
        direction = str(cens["censoring_direction"])
        metric_lbl = str(cens["metric_label"])
        raw_v = str(cens["raw_value"])
        entry = {
            "construct_id": cid,
            "modality": mod_name,
            "metric_label": metric_lbl,
            "censored": True,
            "censoring_direction": direction,
            "qualifier": qual,
            "bound_nm": float(f"{bound_nm:.6g}"),
            "bound_nm_exact": bound_nm,
            "raw_value": raw_v,
            "overall_qc": overall_qc,
            "embedded_vina_kcal_mol": emb_vina,
            "embedded_boltz2_affinity_pred": emb_boltz,
            "reason": (
                f"Censored {metric_lbl} value ({raw_v} -> {qual}{bound_nm:.6g} nM, {direction}-censored): "
                "excluded from point-estimate Pearson/Spearman regression to avoid directional censoring bias."
            ),
        }
        censored_records.append(entry)
        excluded.append(dict(entry))

    def _ingest_row(norm: dict[str, Any], idx: int) -> None:
        nonlocal saw_kd_signal, saw_ki_signal, saw_xc50_signal, overall_qc_fail_count, unknown_qc_row_count
        cid = str(
            norm.get("construct_id")
            or norm.get("ligand_id")
            or norm.get("parent_id")
            or norm.get("compound_id")
            or norm.get("name")
            or norm.get("id")
            or f"REC_{idx}"
        ).strip()
        overall_qc, qc_class = _resolve_row_qc(norm)
        if qc_class == "unknown":
            unknown_qc_values.add(overall_qc)
            unknown_qc_row_count += 1
        qc_failed = respect_qc_gates and qc_class == "fail"
        qc_unknown_blocked = respect_qc_gates and qc_class == "unknown"
        k_off_ident = _parse_optional_bool(norm.get("k_off_identifiable"))
        kd_method = str(norm.get("kd_method") or "").strip().lower()
        k_off_status = str(norm.get("k_off_status") or "").strip().lower()
        kinetic_gate_applies = kd_method not in _EQUILIBRIUM_KD_METHODS
        koff_blocks_kinetic = k_off_ident is False or k_off_status in _BAD_KOFF_STATUSES
        ub_valid_slow_off = k_off_status == "below_limit" or (
            k_off_status in _UNREPORTED_KOFF_STATUSES and k_off_ident is False
        )
        fdr_pass = _parse_optional_bool(norm.get("fdr_pass"))
        emb_vina = _parse_sane_score(norm.get("vina_kcal_mol") if norm.get("vina_kcal_mol") is not None else norm.get("docking_score"))
        emb_boltz = _parse_sane_score(norm.get("boltz2_affinity_pred"))
        sig = _extract_assay_signals(norm)
        kd_nm = sig["kd_nm"]
        kd_cens = sig["kd_censored"]
        kd_unp = sig["kd_unparseable"]
        ki_nm = sig["ki_nm"]
        ki_cens = sig["ki_censored"]
        ki_unp = sig["ki_unparseable"]
        xc50_nm = sig["xc50_nm"]
        xc_label = sig["xc50_label"]
        xc_cens = sig["xc50_censored"]
        xc_unp = sig["xc50_unparseable"]
        kd_ub = _parse_optional_float(norm.get("kd_nm_upper_bound"))

        # Deduplicated row-level overall_qc / qc_status gate: block BOTH explicit FAIL and unrecognized non-empty QC tokens!
        if qc_failed or qc_unknown_blocked:
            present_mods: list[str] = []
            if kd_nm is not None or kd_cens is not None or kd_unp is not None or kd_ub is not None:
                saw_kd_signal = True
                present_mods.append("kd")
            if ki_nm is not None or ki_cens is not None or ki_unp is not None:
                saw_ki_signal = True
                present_mods.append("ki")
            if xc50_nm is not None or xc_cens is not None or xc_unp is not None:
                saw_xc50_signal = True
                present_mods.append("xc50")
            mod_tag = present_mods[0] if len(present_mods) == 1 else (",".join(present_mods) if present_mods else "none")
            if qc_failed:
                overall_qc_fail_count += 1
                reason_txt = f"AssayLink overall_qc gate: overall_qc={overall_qc} classified as FAIL (excluded when respect_qc_gates=True)."
            else:
                reason_txt = (
                    f"AssayLink overall_qc gate: unrecognized overall_qc status `{overall_qc}` "
                    "(excluded fail-closed when respect_qc_gates=True)."
                )
            fail_entry: dict[str, Any] = {
                "construct_id": cid,
                "modality": mod_tag,
                "overall_qc": overall_qc,
                "reason": reason_txt,
            }
            if len(present_mods) > 1:
                fail_entry["modalities_present"] = present_mods
            excluded.append(fail_entry)
            return

        handled = False
        if kd_nm is not None:
            handled = True
            saw_kd_signal = True
            if kd_nm <= 0.0:
                excluded.append({"construct_id": cid, "modality": "kd", "reason": f"Non-positive kd_nm={kd_nm}"})
            elif respect_qc_gates and kinetic_gate_applies and koff_blocks_kinetic:
                if kd_ub is not None and kd_ub > 0.0 and ub_valid_slow_off:
                    _record_censored(
                        cid=cid,
                        mod_name="kd",
                        cens={
                            "bound_nm": kd_ub,
                            "qualifier": "<=",
                            "censoring_direction": "left",
                            "metric_label": "Kd",
                            "raw_value": f"<={kd_ub:g} nM (SPR kd_nm_upper_bound)",
                        },
                        overall_qc=overall_qc,
                        emb_vina=emb_vina,
                        emb_boltz=emb_boltz,
                    )
                    censored_records[-1]["kd_nm_upper_bound"] = kd_ub
                    excluded[-1]["kd_nm_upper_bound"] = kd_ub
                else:
                    gate_detail = (
                        f"k_off_status={k_off_status}"
                        if k_off_status in _BAD_KOFF_STATUSES
                        else "k_off_identifiable=False"
                    )
                    excluded.append(
                        {
                            "construct_id": cid,
                            "modality": "kd",
                            "kd_method": kd_method or "unreported",
                            "k_off_status": k_off_status or None,
                            "kd_nm_upper_bound": kd_ub if ub_valid_slow_off else None,
                            "reason": f"AssayLink SPR kinetic gate: {gate_detail} (kinetic Kd unidentifiable).",
                        }
                    )
            else:
                kd_records.append(
                    {
                        "construct_id": cid,
                        "modality": "kd",
                        "metric_label": "Kd",
                        "kd_method": kd_method or None,
                        "conc_nm": float(f"{kd_nm:.6g}"),
                        "conc_nm_exact": kd_nm,
                        "pactivity": round(nm_to_pactivity(kd_nm), 4),
                        "dg_exp_kcal_mol": round(nm_to_dg_kcal_mol(kd_nm), 3),
                        "overall_qc": overall_qc,
                        "well": norm.get("well") or None,
                        "plate": norm.get("plate") or None,
                        "tm_c": _parse_optional_float(norm.get("tm_c")),
                        "monomer_pct": _parse_optional_float(norm.get("monomer_pct")),
                        "embedded_vina_kcal_mol": emb_vina,
                        "embedded_boltz2_affinity_pred": emb_boltz,
                    }
                )
        elif kd_cens is not None:
            handled = True
            saw_kd_signal = True
            _record_censored(cid=cid, mod_name="kd", cens=kd_cens, overall_qc=overall_qc, emb_vina=emb_vina, emb_boltz=emb_boltz)
        elif kd_unp is not None:
            handled = True
            saw_kd_signal = True
            excluded.append(
                {
                    "construct_id": cid,
                    "modality": "kd",
                    "column": kd_unp["column"],
                    "raw_value": kd_unp["raw_value"],
                    "reason": f"Unparseable Kd assay value `{kd_unp['raw_value']}` in column `{kd_unp['column']}`.",
                }
            )
        elif kd_ub is not None:
            handled = True
            saw_kd_signal = True
            if kd_ub <= 0.0:
                excluded.append({"construct_id": cid, "modality": "kd", "reason": f"Non-positive kd_nm_upper_bound={kd_ub}"})
            elif k_off_status in _NON_BOUND_KOFF_STATUSES:
                excluded.append(
                    {
                        "construct_id": cid,
                        "modality": "kd",
                        "k_off_status": k_off_status,
                        "reason": (
                            f"AssayLink SPR gate: k_off_status={k_off_status} "
                            "(kinetic fit unreliable; kd_nm_upper_bound cannot be treated as a valid left-censored bound)."
                        ),
                    }
                )
            elif ub_valid_slow_off:
                _record_censored(
                    cid=cid,
                    mod_name="kd",
                    cens={
                        "bound_nm": kd_ub,
                        "qualifier": "<=",
                        "censoring_direction": "left",
                        "metric_label": "Kd",
                        "raw_value": f"<={kd_ub:g} nM (SPR kd_nm_upper_bound)",
                    },
                    overall_qc=overall_qc,
                    emb_vina=emb_vina,
                    emb_boltz=emb_boltz,
                )
                censored_records[-1]["kd_nm_upper_bound"] = kd_ub
                excluded[-1]["kd_nm_upper_bound"] = kd_ub
            else:
                excluded.append(
                    {
                        "construct_id": cid,
                        "modality": "kd",
                        "kd_nm_upper_bound": kd_ub,
                        "k_off_status": k_off_status or None,
                        "reason": "SPR kd_nm_upper_bound provided without below_limit/k_off_identifiable=False censoring confirmation.",
                    }
                )

        if ki_nm is not None:
            handled = True
            saw_ki_signal = True
            if ki_nm <= 0.0:
                excluded.append({"construct_id": cid, "modality": "ki", "reason": f"Non-positive ki_nm={ki_nm}"})
            else:
                ki_records.append(
                    {
                        "construct_id": cid,
                        "modality": "ki",
                        "metric_label": "Ki",
                        "conc_nm": float(f"{ki_nm:.6g}"),
                        "conc_nm_exact": ki_nm,
                        "pactivity": round(nm_to_pactivity(ki_nm), 4),
                        "dg_exp_kcal_mol": round(nm_to_dg_kcal_mol(ki_nm), 3),
                        "overall_qc": overall_qc,
                        "well": norm.get("well") or None,
                        "plate": norm.get("plate") or None,
                        "tm_c": _parse_optional_float(norm.get("tm_c")),
                        "monomer_pct": _parse_optional_float(norm.get("monomer_pct")),
                        "embedded_vina_kcal_mol": emb_vina,
                        "embedded_boltz2_affinity_pred": emb_boltz,
                    }
                )
        elif ki_cens is not None:
            handled = True
            saw_ki_signal = True
            _record_censored(cid=cid, mod_name="ki", cens=ki_cens, overall_qc=overall_qc, emb_vina=emb_vina, emb_boltz=emb_boltz)
        elif ki_unp is not None:
            handled = True
            saw_ki_signal = True
            excluded.append(
                {
                    "construct_id": cid,
                    "modality": "ki",
                    "column": ki_unp["column"],
                    "raw_value": ki_unp["raw_value"],
                    "reason": f"Unparseable Ki assay value `{ki_unp['raw_value']}` in column `{ki_unp['column']}`.",
                }
            )

        if xc50_nm is not None:
            handled = True
            saw_xc50_signal = True
            if xc50_nm <= 0.0:
                excluded.append({"construct_id": cid, "modality": "xc50", "reason": f"Non-positive xc50_nm={xc50_nm}"})
            elif respect_qc_gates and fdr_pass is False:
                excluded.append(
                    {
                        "construct_id": cid,
                        "modality": "xc50",
                        "reason": "AssayLink 4PL gate: fdr_pass=False (failed Benjamini-Hochberg FDR).",
                    }
                )
            else:
                xc50_records.append(
                    {
                        "construct_id": cid,
                        "modality": "xc50",
                        "metric_label": xc_label,
                        "conc_nm": float(f"{xc50_nm:.6g}"),
                        "conc_nm_exact": xc50_nm,
                        "pactivity": round(nm_to_pactivity(xc50_nm), 4),
                        "dg_exp_kcal_mol": round(nm_to_dg_kcal_mol(xc50_nm), 3),
                        "overall_qc": overall_qc,
                        "well": norm.get("well") or None,
                        "plate": norm.get("plate") or None,
                        "tm_c": _parse_optional_float(norm.get("tm_c")),
                        "monomer_pct": _parse_optional_float(norm.get("monomer_pct")),
                        "embedded_vina_kcal_mol": emb_vina,
                        "embedded_boltz2_affinity_pred": emb_boltz,
                    }
                )
        elif xc_cens is not None:
            handled = True
            saw_xc50_signal = True
            _record_censored(cid=cid, mod_name="xc50", cens=xc_cens, overall_qc=overall_qc, emb_vina=emb_vina, emb_boltz=emb_boltz)
        elif xc_unp is not None:
            handled = True
            saw_xc50_signal = True
            excluded.append(
                {
                    "construct_id": cid,
                    "modality": "xc50",
                    "metric_label": xc_unp["metric_label"],
                    "column": xc_unp["column"],
                    "raw_value": xc_unp["raw_value"],
                    "reason": f"Unparseable XC50 assay value `{xc_unp['raw_value']}` in column `{xc_unp['column']}`.",
                }
            )

        if not handled:
            excluded.append({"construct_id": cid, "modality": "none", "reason": "No quantitative Kd, Ki, or IC50/EC50 value present."})

    if payload is not None:
        schema = str(payload.get("schema") or "")
        source_format = "assaylink.figmol_wetlab_overlay.v1" if schema == "assaylink.figmol_wetlab_overlay.v1" else "json_records"
        rows = payload.get("constructs") or payload.get("records") or payload.get("ligands") or []
        if not isinstance(rows, list):
            raise ValueError("Wet-lab JSON payload must contain a `constructs` or `records` list.")
        for idx, item in enumerate(rows, start=1):
            if not isinstance(item, dict):
                continue
            norm = {str(k).strip().lower(): v for k, v in item.items()}
            _ingest_row(norm, idx)
    elif raw_text is not None and raw_text.strip():
        lines = [ln for ln in raw_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if len(lines) < 2:
            raise ValueError("Wet-lab CSV/TSV must contain a header and at least one data row.")
        delim = "\t" if "\t" in lines[0] else ","
        reader = csv.DictReader(io.StringIO("\n".join(lines)), delimiter=delim)
        fields_low = {f.strip().lower() for f in (reader.fieldnames or []) if f}
        source_format = "assaylink_summary_csv" if {"construct_id", "overall_qc"}.issubset(fields_low) else "generic_csv"
        for idx, row in enumerate(reader, start=1):
            norm = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
            _ingest_row(norm, idx)
    else:
        raise ValueError("Provide `assay_text`, `assay_path`, or `assay_payload`.")

    # Collapse technical replicates per (construct_id, metric_label) BEFORE modality selection (never pool IC50, EC50, or XC50_UNSPECIFIED!)
    kd_collapsed, kd_replicates_merged = _aggregate_replicates(kd_records)
    ki_collapsed, ki_replicates_merged = _aggregate_replicates(ki_records)
    xc50_raw_collapsed, xc50_replicates_merged = _aggregate_replicates(xc50_records)

    # Strictly separate distinct XC50 sub-modalities (IC50 vs EC50 vs XC50_UNSPECIFIED):
    # keep the dominant label (breaking ties in favor of explicit named metrics IC50 > EC50 > other > XC50_UNSPECIFIED)
    # and transparently record separated rows in `excluded` (ZERO silent pooling across assay metrics!).
    xc50_collapsed = xc50_raw_collapsed
    xc50_labels = sorted({str(r.get("metric_label") or "XC50_UNSPECIFIED").upper() for r in xc50_raw_collapsed})
    dominant_xc50_label: str | None = xc50_labels[0] if len(xc50_labels) == 1 else None
    if len(xc50_labels) > 1:
        label_counts: dict[str, int] = {}
        for r in xc50_raw_collapsed:
            lbl = str(r.get("metric_label") or "XC50_UNSPECIFIED").upper()
            label_counts[lbl] = label_counts.get(lbl, 0) + 1

        def _xc_label_key(lb: str) -> tuple[int, int, int, str]:
            is_unspec = 1 if lb == "XC50_UNSPECIFIED" else 0
            pref = 0 if lb == "IC50" else (1 if lb == "EC50" else 2)
            return (-label_counts[lb], is_unspec, pref, lb)

        dominant_xc50_label = sorted(label_counts.keys(), key=_xc_label_key)[0]
        kept_xc: list[dict[str, Any]] = []
        for r in xc50_raw_collapsed:
            lbl = str(r.get("metric_label") or "XC50_UNSPECIFIED").upper()
            if lbl == dominant_xc50_label:
                kept_xc.append(r)
            else:
                excluded.append(
                    {
                        "construct_id": r["construct_id"],
                        "modality": "xc50",
                        "metric_label": lbl,
                        "reason": (
                            f"Separated distinct XC50 assay metric `{lbl}` from dominant `{dominant_xc50_label}` "
                            "(never pooling IC50, EC50, and unspecified XC50)."
                        ),
                    }
                )
        xc50_collapsed = kept_xc
    elif dominant_xc50_label is None:
        # When all XC50 records are censored, still resolve dominant sub-modality across censored XC50 rows!
        xc_cens_counts: dict[str, int] = {}
        for c in censored_records:
            if c["modality"] == "xc50":
                clbl = str(c.get("metric_label") or "XC50_UNSPECIFIED").upper()
                xc_cens_counts[clbl] = xc_cens_counts.get(clbl, 0) + 1
        if xc_cens_counts:
            def _xc_cens_key(lb: str) -> tuple[int, int, int, str]:
                is_unspec = 1 if lb == "XC50_UNSPECIFIED" else 0
                pref = 0 if lb == "IC50" else (1 if lb == "EC50" else 2)
                return (-xc_cens_counts[lb], is_unspec, pref, lb)

            dominant_xc50_label = sorted(xc_cens_counts.keys(), key=_xc_cens_key)[0]

    buckets: dict[Literal["kd", "ki", "xc50"], tuple[list[dict[str, Any]], int]] = {
        "kd": (kd_collapsed, kd_replicates_merged),
        "ki": (ki_collapsed, ki_replicates_merged),
        "xc50": (xc50_collapsed, xc50_replicates_merged),
    }

    chosen_modality: Literal["kd", "ki", "xc50"]
    if modality in ("kd", "ki", "xc50"):
        chosen_modality = modality
        active_records, replicates_merged = buckets[chosen_modality]
        other_ignored = sum(len(recs) for m, (recs, _) in buckets.items() if m != chosen_modality)
    else:
        non_empty = [(m, len(recs)) for m, (recs, _) in buckets.items() if len(recs) > 0]
        if non_empty:
            mod_order: dict[Literal["kd", "ki", "xc50"], int] = {"kd": 0, "ki": 1, "xc50": 2}
            chosen_modality = sorted(non_empty, key=lambda kv: (-kv[1], mod_order[kv[0]]))[0][0]
            active_records, replicates_merged = buckets[chosen_modality]
            other_ignored = sum(len(recs) for m, (recs, _) in buckets.items() if m != chosen_modality)
        else:
            if saw_kd_signal and not saw_ki_signal and not saw_xc50_signal:
                chosen_modality = "kd"
            elif saw_ki_signal and not saw_kd_signal and not saw_xc50_signal:
                chosen_modality = "ki"
            elif saw_xc50_signal and not saw_kd_signal and not saw_ki_signal:
                chosen_modality = "xc50"
            elif saw_kd_signal:
                chosen_modality = "kd"
            elif saw_ki_signal:
                chosen_modality = "ki"
            else:
                chosen_modality = "xc50"
            active_records = []
            other_ignored = 0
            replicates_merged = 0

    if chosen_modality == "xc50" and dominant_xc50_label is not None:
        selected_censored = [
            c
            for c in censored_records
            if c["modality"] == "xc50"
            and str(c.get("metric_label") or "XC50_UNSPECIFIED").upper() == dominant_xc50_label
        ]
    else:
        selected_censored = [c for c in censored_records if c["modality"] == chosen_modality]
    censored_right_n = sum(1 for c in selected_censored if c["censoring_direction"] == "right")
    censored_left_n = sum(1 for c in selected_censored if c["censoring_direction"] == "left")

    if unknown_qc_values:
        if respect_qc_gates:
            parse_warnings.append(
                f"Excluded {unknown_qc_row_count} wet-lab row(s) with unrecognized overall_qc status "
                f"{sorted(unknown_qc_values)} (fail-closed under respect_qc_gates=True)."
            )
        else:
            parse_warnings.append(
                f"Included {unknown_qc_row_count} wet-lab row(s) with unrecognized overall_qc status "
                f"{sorted(unknown_qc_values)} because respect_qc_gates=False."
            )

    modality_notes = {
        "kd": "Thermodynamic Kd -> ΔG_exp = RT·ln(Kd_M) at 298.15 K (exact physical kcal/mol).",
        "ki": "Thermodynamic Ki -> ΔG_exp = RT·ln(Ki_M) at 298.15 K (competitive inhibition constant; strictly separated from direct-binding Kd and apparent IC50/EC50).",
        "xc50": "Apparent IC50/EC50 -> ΔG_app = RT·ln(XC50_M) (Cheng-Prusoff approximation; strictly separated from thermodynamic Kd/Ki).",
    }

    return {
        "source_format": source_format,
        "selected_modality": chosen_modality,
        "selected_metric_label": (
            dominant_xc50_label if chosen_modality == "xc50" else ("Kd" if chosen_modality == "kd" else "Ki")
        ),
        "modality_note": modality_notes[chosen_modality],
        "records": active_records,
        "replicates_merged_count": replicates_merged,
        "other_modality_separated_count": other_ignored,
        "overall_qc_fail_excluded_count": overall_qc_fail_count,
        "unknown_overall_qc_values": sorted(unknown_qc_values),
        "unknown_overall_qc_count": unknown_qc_row_count,
        "censored_count": len(selected_censored),
        "censored_right_count": censored_right_n,
        "censored_left_count": censored_left_n,
        "censored_records": selected_censored,
        "excluded_records": excluded,
        "warnings": parse_warnings,
    }


def _compute_roc_and_enrichment(
    scores_lower_better: list[float],
    is_active: list[bool],
) -> dict[str, Any]:
    """Compute exact tie-aware Fawcett/Mann-Whitney ROC-AUC (unrounded integration) & EF@10%/EF@20%."""
    n = len(scores_lower_better)
    n_act = sum(1 for a in is_active if a)
    n_inact = n - n_act
    if n == 0 or n_act == 0 or n_inact == 0:
        return {
            "n_actives": n_act,
            "n_inactives": n_inact,
            "roc_auc": None,
            "ef_10pct": None,
            "ef_20pct": None,
            "roc_curve": [],
        }

    # Group indices by exact score (ascending = strongest binder first) so tied scores emit ONE diagonal Fawcett ROC step!
    grouped: list[tuple[float, list[int]]] = []
    for idx in sorted(range(n), key=lambda i: scores_lower_better[i]):
        sc = scores_lower_better[idx]
        if grouped and grouped[-1][0] == sc:
            grouped[-1][1].append(idx)
        else:
            grouped.append((sc, [idx]))

    tp = 0
    fp = 0
    raw_pts: list[tuple[float, float]] = [(0.0, 0.0)]
    for _sc, idxs in grouped:
        for i in idxs:
            if is_active[i]:
                tp += 1
            else:
                fp += 1
        raw_pts.append((fp / n_inact, tp / n_act))

    # Exact trapezoidal integration on UNROUNDED vertices (exact Mann-Whitney U equivalence; constant predictor == 0.5!)
    auc = 0.0
    for k in range(1, len(raw_pts)):
        x0, y0 = raw_pts[k - 1]
        x1, y1 = raw_pts[k]
        auc += (x1 - x0) * 0.5 * (y0 + y1)

    base_rate = n_act / n

    def _ef(frac: float) -> float:
        # Exact expected fractional hits across a boundary tie group (zero tie-order bias!)
        top_k = max(1, math.ceil(n * frac))
        taken = 0
        hits = 0.0
        for _sc, idxs in grouped:
            if taken >= top_k:
                break
            g_len = len(idxs)
            g_act = sum(1 for i in idxs if is_active[i])
            if taken + g_len <= top_k:
                hits += float(g_act)
                taken += g_len
            else:
                rem = top_k - taken
                hits += float(g_act) * (rem / g_len)
                taken = top_k
        return round((hits / top_k) / base_rate, 3)

    return {
        "n_actives": n_act,
        "n_inactives": n_inact,
        "roc_auc": round(float(auc), 4),
        "ef_10pct": _ef(0.10),
        "ef_20pct": _ef(0.20),
        "roc_curve": [{"fpr": round(x, 4), "tpr": round(y, 4)} for x, y in raw_pts],
    }


def _clip_line_to_box(
    slope: float,
    intercept: float,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Compute exact geometric intersection segment of `y = slope*x + intercept` with `[xmin, xmax] x [ymin, ymax]`."""
    pts: list[tuple[float, float]] = []
    eps = 1e-9
    for xv in (xmin, xmax):
        yv = slope * xv + intercept
        if ymin - eps <= yv <= ymax + eps:
            pts.append((xv, max(ymin, min(ymax, yv))))
    if abs(slope) > 1e-12:
        for yv in (ymin, ymax):
            xv = (yv - intercept) / slope
            if xmin - eps <= xv <= xmax + eps:
                pts.append((max(xmin, min(xmax, xv)), yv))
    # Deduplicate near-identical corner hits
    uniq: list[tuple[float, float]] = []
    for px, py in pts:
        if not any(abs(px - ux) < 1e-6 and abs(py - uy) < 1e-6 for ux, uy in uniq):
            uniq.append((px, py))
    if len(uniq) < 2:
        return None
    uniq.sort(key=lambda p: (p[0], p[1]))
    return uniq[0], uniq[-1]


def render_sar_calibration_svg(calibration: dict[str, Any]) -> str:
    """Render a publication-grade 2-panel vector SVG: Docking vs Exp ΔG scatter + ROC Enrichment curve."""
    w, h = 920, 412
    teal = safe_hex_color("#0F766E")
    indigo = safe_hex_color("#3730A3")
    red = safe_hex_color("#DC2626")
    slate = safe_hex_color("#334155")
    muted = safe_hex_color("#64748B")
    grid = safe_hex_color("#E2E8F0")

    matched = calibration.get("matched_compounds") or []
    stats = calibration.get("statistics") or {}
    enrich = calibration.get("enrichment") or {}
    modality = str(calibration.get("selected_modality") or "kd")
    score_col = str(calibration.get("score_metric") or "vina_kcal_mol")
    y_label = "Experimental ΔG_exp (kcal/mol)" if modality in ("kd", "ki") else "Apparent ΔG_app (kcal/mol)"
    x_label_map = {
        "vina_kcal_mol": "Vina Score (kcal/mol)",
        "vinardo_kcal_mol": "Vinardo Score (kcal/mol)",
        "boltz2_affinity_pred": "Boltz-2 Affinity Proxy (log10 IC50 uM)",
    }
    x_label = x_label_map.get(score_col, score_col)

    lx0, ly0, lw, lh = 66, 68, 370, 276
    rx0, ry0, rw, rh = 516, 68, 370, 276

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        'font-family="Inter, Arial, sans-serif">',
        f'<defs><clipPath id="scatter-clip"><rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}"/></clipPath></defs>',
        f'<rect width="{w}" height="{h}" fill="#FFFFFF" rx="8"/>',
        f'<text x="24" y="28" font-size="15" font-weight="700" fill="#0F172A">FigDock x AssayLink Dry-Wet SAR Calibration ({_xml_safe(modality.upper())})</text>',
        f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" fill="#F8FAFC" stroke="{grid}" rx="4"/>',
    ]

    xs = [float(r["docking_score"]) for r in matched if math.isfinite(float(r["docking_score"]))]
    ys = [float(r["dg_exp_kcal_mol"]) for r in matched if math.isfinite(float(r["dg_exp_kcal_mol"]))]
    if xs and ys and len(xs) == len(ys):
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        xpad = max(0.5, (xmax - xmin) * 0.15)
        ypad = max(0.5, (ymax - ymin) * 0.15)
        xmin -= xpad
        xmax += xpad
        ymin -= ypad
        ymax += ypad

        def _sx(v: float) -> float:
            return lx0 + (v - xmin) / max(1e-6, xmax - xmin) * lw

        def _sy(v: float) -> float:
            return ly0 + lh - (v - ymin) / max(1e-6, ymax - ymin) * lh

        for k in range(5):
            xv = xmin + k * (xmax - xmin) / 4.0
            yv = ymin + k * (ymax - ymin) / 4.0
            px = _sx(xv)
            py = _sy(yv)
            parts.append(f'<line x1="{px:.1f}" y1="{ly0}" x2="{px:.1f}" y2="{ly0 + lh}" stroke="{grid}" stroke-dasharray="2,3"/>')
            parts.append(f'<line x1="{lx0}" y1="{py:.1f}" x2="{lx0 + lw}" y2="{py:.1f}" stroke="{grid}" stroke-dasharray="2,3"/>')
            parts.append(f'<text x="{px:.1f}" y="{ly0 + lh + 16}" text-anchor="middle" font-size="9.5" fill="{muted}">{xv:.1f}</text>')
            parts.append(f'<text x="{lx0 - 8}" y="{py + 3:.1f}" text-anchor="end" font-size="9.5" fill="{muted}">{yv:.1f}</text>')

        # Exact geometrically clipped OLS trendline (never distorts slope or intercept!)
        slope = stats.get("ols_slope")
        intercept = stats.get("ols_intercept")
        if slope is not None and intercept is not None and math.isfinite(float(slope)) and math.isfinite(float(intercept)):
            seg = _clip_line_to_box(float(slope), float(intercept), xmin, xmax, ymin, ymax)
            if seg is not None:
                (x1, y1), (x2, y2) = seg
                parts.append(
                    f'<line clip-path="url(#scatter-clip)" x1="{_sx(x1):.1f}" y1="{_sy(y1):.1f}" '
                    f'x2="{_sx(x2):.1f}" y2="{_sy(y2):.1f}" stroke="{indigo}" stroke-width="2" stroke-dasharray="6,3" opacity="0.85"/>'
                )

        thr_nm = float(calibration.get("active_threshold_nm", 1000.0))
        thr_dg = nm_to_dg_kcal_mol(thr_nm)
        if ymin <= thr_dg <= ymax:
            py_thr = _sy(thr_dg)
            parts.append(f'<line x1="{lx0}" y1="{py_thr:.1f}" x2="{lx0 + lw}" y2="{py_thr:.1f}" stroke="{teal}" stroke-width="1.2" stroke-dasharray="4,4"/>')
            parts.append(
                f'<text x="{lx0 + lw - 4}" y="{py_thr - 4:.1f}" text-anchor="end" font-size="8.5" fill="{teal}">Active {_xml_safe(modality.upper())} &lt;= {thr_nm:g} nM</text>'
            )

        for r in matched:
            px = _sx(float(r["docking_score"]))
            py = _sy(float(r["dg_exp_kcal_mol"]))
            if not (math.isfinite(px) and math.isfinite(py)):
                continue
            pb_ok = r.get("pb_valid") is not False
            col = teal if pb_ok else red
            if pb_ok:
                parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5" fill="{col}" fill-opacity="0.85" stroke="#FFFFFF" stroke-width="1.2"/>')
            else:
                parts.append(f'<rect x="{px - 4.5:.1f}" y="{py - 4.5:.1f}" width="9" height="9" fill="{col}" stroke="#FFFFFF" stroke-width="1.2"/>')
            if len(matched) <= 16:
                lbl = _xml_safe(str(r["ligand_id"])[:12])
                if px > lx0 + lw - 70:
                    parts.append(f'<text x="{px - 7:.1f}" y="{py + 3:.1f}" text-anchor="end" font-size="8.5" fill="{slate}">{lbl}</text>')
                else:
                    parts.append(f'<text x="{px + 7:.1f}" y="{py + 3:.1f}" font-size="8.5" fill="{slate}">{lbl}</text>')
    else:
        parts.append(f'<text x="{lx0 + lw / 2:.1f}" y="{ly0 + lh / 2:.1f}" text-anchor="middle" font-size="12" fill="{muted}">No matched dry-wet pairs</text>')

    rho_s = f"{stats['spearman_rho']:.3f}" if stats.get("spearman_rho") is not None else "N/A"
    r_s = f"{stats['pearson_r']:.3f}" if stats.get("pearson_r") is not None else "N/A"
    rmse_s = f"{stats['rmse_kcal_mol']:.2f}" if stats.get("rmse_kcal_mol") is not None else "N/A"
    # Stats header cleanly placed above plot box so it NEVER overlaps data points or the TPR=1.0 ROC curve!
    parts.append(
        f'<text x="{lx0}" y="{ly0 - 10}" font-size="10.5" font-weight="600" fill="#0F172A">'
        f'n={len(matched)} | Spearman ρ={rho_s} | Pearson r={r_s} | RMSE={rmse_s} kcal/mol</text>'
    )
    parts.append(f'<text x="{lx0 + lw / 2:.1f}" y="{ly0 + lh + 38}" text-anchor="middle" font-size="11" font-weight="600" fill="{slate}">{_xml_safe(x_label)}</text>')
    parts.append(
        f'<text x="18" y="{ly0 + lh / 2:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="{slate}" '
        f'transform="rotate(-90 18 {ly0 + lh / 2:.1f})">{_xml_safe(y_label)}</text>'
    )

    # Right panel: ROC / Enrichment Curve
    parts.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" fill="#F8FAFC" stroke="{grid}" rx="4"/>')
    parts.append(f'<line x1="{rx0}" y1="{ry0 + rh}" x2="{rx0 + rw}" y2="{ry0}" stroke="#94A3B8" stroke-width="1.3" stroke-dasharray="5,4"/>')
    for k in range(5):
        frac = k * 0.25
        px = rx0 + frac * rw
        py = ry0 + rh - frac * rh
        parts.append(f'<text x="{px:.1f}" y="{ry0 + rh + 16}" text-anchor="middle" font-size="9.5" fill="{muted}">{frac:.2f}</text>')
        parts.append(f'<text x="{rx0 - 8}" y="{py + 3:.1f}" text-anchor="end" font-size="9.5" fill="{muted}">{frac:.2f}</text>')

    roc_curve = enrich.get("roc_curve") or []
    if len(roc_curve) >= 2:
        pts_str = " ".join(
            f"{rx0 + float(p['fpr']) * rw:.1f},{ry0 + rh - float(p['tpr']) * rh:.1f}"
            for p in roc_curve
        )
        parts.append(f'<polyline fill="none" stroke="{teal}" stroke-width="2.5" points="{pts_str}"/>')
    else:
        parts.append(
            f'<text x="{rx0 + rw / 2:.1f}" y="{ry0 + rh / 2:.1f}" text-anchor="middle" font-size="11" fill="{muted}">'
            'Requires both actives and inactives for ROC</text>'
        )

    auc_s = f"{enrich['roc_auc']:.3f}" if enrich.get("roc_auc") is not None else "N/A"
    ef10_s = f"{enrich['ef_10pct']:.2f}x" if enrich.get("ef_10pct") is not None else "N/A"
    ef20_s = f"{enrich['ef_20pct']:.2f}x" if enrich.get("ef_20pct") is not None else "N/A"
    n_act_i = int(enrich.get("n_actives") or 0)
    n_inact_i = int(enrich.get("n_inactives") or 0)
    parts.append(
        f'<text x="{rx0}" y="{ry0 - 10}" font-size="10.5" font-weight="600" fill="#0F172A">'
        f'ROC-AUC={auc_s} | EF@10%={ef10_s} | EF@20%={ef20_s} ({n_act_i}A/{n_inact_i}I)</text>'
    )
    parts.append(f'<text x="{rx0 + rw / 2:.1f}" y="{ry0 + rh + 38}" text-anchor="middle" font-size="11" font-weight="600" fill="{slate}">False Positive Rate (1 - Specificity)</text>')
    parts.append(
        f'<text x="{rx0 - 38}" y="{ry0 + rh / 2:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="{slate}" '
        f'transform="rotate(-90 {rx0 - 38} {ry0 + rh / 2:.1f})">True Positive Rate (Recall)</text>'
    )

    parts.append("</svg>")
    return "\n".join(parts)


def _validate_positive_threshold(name: str, val: float | None) -> float | None:
    if val is None:
        return None
    fv = float(val)
    if not math.isfinite(fv) or fv <= 0.0:
        raise ValueError(f"`{name}` must be finite and > 0 nM.")
    return fv


def _classify_censored_activity(bound_nm: float, qualifier: str, threshold_nm: float) -> bool | None:
    """Return guaranteed one-sided active/inactive class relative to `threshold_nm`, or None if indeterminate."""
    if qualifier == ">" and bound_nm >= threshold_nm:
        return False
    if qualifier == ">=" and bound_nm > threshold_nm:
        return False
    if qualifier in ("<", "<=") and bound_nm <= threshold_nm:
        return True
    return None


def calibrate_dry_wet_sar(
    *,
    ranked_poses: list[dict[str, Any]] | None = None,
    assay_text: str | None = None,
    assay_path: str | Path | None = None,
    assay_payload: dict[str, Any] | None = None,
    modality: Literal["auto", "kd", "ki", "xc50"] = "auto",
    score_metric: Literal["vina_kcal_mol", "vinardo_kcal_mol", "boltz2_affinity_pred"] = "vina_kcal_mol",
    active_threshold_nm: float | None = None,
    active_kd_nm: float | None = None,
    active_ki_nm: float | None = None,
    active_xc50_nm: float | None = None,
    respect_qc_gates: bool = True,
    allow_embedded_fallback: bool | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Match FigDock poses against AssayLink wet-lab affinities, compute Spearman/Pearson/ROC/EF & render SVG."""
    generic_thr = _validate_positive_threshold("active_threshold_nm", active_threshold_nm)
    kd_thr = _validate_positive_threshold("active_kd_nm", active_kd_nm)
    ki_thr = _validate_positive_threshold("active_ki_nm", active_ki_nm)
    xc50_thr = _validate_positive_threshold("active_xc50_nm", active_xc50_nm)

    parsed = parse_wetlab_assay_data(
        assay_text=assay_text,
        assay_path=assay_path,
        assay_payload=assay_payload,
        modality=modality,
        respect_qc_gates=respect_qc_gates,
    )
    chosen_mod = str(parsed["selected_modality"])

    modality_specific = {"kd": kd_thr, "ki": ki_thr, "xc50": xc50_thr}.get(chosen_mod)
    threshold_policy_warning: str | None = None
    if modality_specific is not None:
        effective_threshold_nm = modality_specific
        threshold_modality_basis = f"explicit_active_{chosen_mod}_nm"
    elif generic_thr is not None:
        effective_threshold_nm = generic_thr
        if chosen_mod == "xc50":
            threshold_modality_basis = "generic_active_threshold_nm_reused_for_xc50"
            threshold_policy_warning = (
                f"Generic active_threshold_nm={effective_threshold_nm:g} nM was applied to apparent XC50 (IC50/EC50); "
                "under Cheng-Prusoff, XC50 depends on [S]/Km and is not thermodynamically equivalent to Kd/Ki. "
                "Pass `active_xc50_nm` explicitly to declare an assay-specific potency cutoff."
            )
        else:
            threshold_modality_basis = f"explicit_generic_active_threshold_nm_applied_to_{chosen_mod}"
    else:
        effective_threshold_nm = 1000.0
        if chosen_mod == "xc50":
            threshold_modality_basis = "default_1000nm_reused_for_xc50"
            threshold_policy_warning = (
                "Default 1000 nM activity cutoff was reused for apparent XC50 (IC50/EC50); under Cheng-Prusoff, "
                "1 uM IC50/EC50 is assay-condition-dependent and not equivalent to 1 uM thermodynamic Kd. "
                "Pass `active_xc50_nm` explicitly to declare an assay-specific cutoff."
            )
        else:
            threshold_modality_basis = f"default_1000nm_{chosen_mod}"

    def _pose_better(cand: dict[str, Any], prev: dict[str, Any], cand_sc: float, prev_sc: float) -> bool:
        # Prefer physically valid (PoseBusters PASS + no metal clash) over failed poses!
        c_ok = cand.get("pb_valid") is not False and not bool(cand.get("metal_clash_detected"))
        p_ok = prev.get("pb_valid") is not False and not bool(prev.get("metal_clash_detected"))
        if c_ok != p_ok:
            return c_ok
        return cand_sc < prev_sc

    # Collapse FigDock poses to best valid pose per exact key & case-insensitive trimmed key
    best_by_key: dict[str, dict[str, Any]] = {}
    best_by_lower: dict[str, dict[str, Any]] = {}
    has_live_poses = False
    for p in ranked_poses or []:
        sc = _parse_sane_score(p.get(score_metric))
        if sc is None:
            continue
        has_live_poses = True
        parent_k = str(p.get("parent_id") or "").strip()
        lig_k = str(p.get("ligand_id") or "").strip()
        for k in (parent_k, lig_k):
            if not k:
                continue
            prev = best_by_key.get(k)
            if prev is None or _pose_better(p, prev, sc, float(prev[score_metric])):
                best_by_key[k] = p
            kl = k.lower()
            prev_l = best_by_lower.get(kl)
            if prev_l is None or _pose_better(p, prev_l, sc, float(prev_l[score_metric])):
                best_by_lower[kl] = p

    # Strict embedded fallback policy:
    #   - allow_embedded_fallback=False -> NEVER use embedded predictions (even if ranked_poses is empty!)
    #   - allow_embedded_fallback=True  -> explicitly opt in to fallback for unmatched wet-lab rows
    #   - allow_embedded_fallback=None  -> auto: only allow standalone embedded scores when caller passed ranked_poses=None
    if allow_embedded_fallback is True:
        use_embedded_when_unmatched = True
    elif allow_embedded_fallback is False:
        use_embedded_when_unmatched = False
    else:
        use_embedded_when_unmatched = ranked_poses is None and not has_live_poses

    # Match strictly by exact or case-insensitive trimmed ID (zero punctuation-stripping cross-matching so `A.B` never matches `AB`!)
    matched: list[dict[str, Any]] = []
    unmatched_wetlab: list[str] = []

    for rec in parsed["records"]:
        cid = rec["construct_id"]
        pose = best_by_key.get(cid) or best_by_lower.get(cid.strip().lower())

        dock_score: float | None = None
        pb_valid: bool | None = None
        matched_via = "figdock_pose"

        if pose is not None:
            dock_score = _parse_sane_score(pose.get(score_metric))
            pb_valid = pose.get("pb_valid")
        elif use_embedded_when_unmatched:
            if score_metric == "vina_kcal_mol" and rec.get("embedded_vina_kcal_mol") is not None:
                dock_score = float(rec["embedded_vina_kcal_mol"])
                matched_via = "embedded_assay_prediction"
            elif score_metric == "boltz2_affinity_pred" and rec.get("embedded_boltz2_affinity_pred") is not None:
                dock_score = float(rec["embedded_boltz2_affinity_pred"])
                matched_via = "embedded_assay_prediction"

        if dock_score is None:
            unmatched_wetlab.append(cid)
            continue

        conc_exact = float(rec.get("conc_nm_exact") or rec["conc_nm"])
        matched.append(
            {
                "ligand_id": cid,
                "matched_pose_id": pose.get("ligand_id") if pose else cid,
                "matched_via": matched_via,
                "docking_score": round(float(dock_score), 3),
                "_score_exact": float(dock_score),
                "conc_nm": rec["conc_nm"],
                "metric_label": rec["metric_label"],
                "pactivity": rec["pactivity"],
                "dg_exp_kcal_mol": rec["dg_exp_kcal_mol"],
                "replicate_count": rec.get("replicate_count", 1),
                "replicate_pactivity_sd": rec.get("replicate_pactivity_sd"),
                "is_active": bool(conc_exact <= effective_threshold_nm),
                "pb_valid": pb_valid,
                "overall_qc": rec["overall_qc"],
                "well": rec.get("well"),
                "plate": rec.get("plate"),
            }
        )

    # Preserve one-sided bound classification & matched docking score on censored records for ROC / tiered triage
    annotated_censored: list[dict[str, Any]] = []
    for crec in parsed["censored_records"]:
        cid_c = crec["construct_id"]
        pose_c = best_by_key.get(cid_c) or best_by_lower.get(cid_c.strip().lower())
        c_score: float | None = None
        if pose_c is not None:
            c_score = _parse_sane_score(pose_c.get(score_metric))
        elif use_embedded_when_unmatched:
            if score_metric == "vina_kcal_mol" and crec.get("embedded_vina_kcal_mol") is not None:
                c_score = float(crec["embedded_vina_kcal_mol"])
            elif score_metric == "boltz2_affinity_pred" and crec.get("embedded_boltz2_affinity_pred") is not None:
                c_score = float(crec["embedded_boltz2_affinity_pred"])
        c_item = dict(crec)
        c_item["one_sided_active_class"] = _classify_censored_activity(
            float(crec["bound_nm_exact"]),
            str(crec["qualifier"]),
            effective_threshold_nm,
        )
        c_item["docking_score"] = round(float(c_score), 3) if c_score is not None else None
        annotated_censored.append(c_item)

    warnings: list[str] = []
    live_n = sum(1 for m in matched if m["matched_via"] == "figdock_pose")
    emb_n = sum(1 for m in matched if m["matched_via"] == "embedded_assay_prediction")
    if emb_n > 0 and live_n == 0:
        calibration_source = "embedded_assay_predictions_only"
        warnings.append(
            f"Calibrated against {emb_n} prediction score(s) embedded inside the wet-lab file (0 live FigDock poses matched)."
        )
    elif emb_n > 0 and live_n > 0:
        calibration_source = "mixed_live_and_embedded"
        warnings.append(
            f"Mixed provenance (embedded fallback active): {live_n} live FigDock pose(s) + {emb_n} embedded wet-lab file prediction(s)."
        )
    elif live_n > 0:
        calibration_source = "live_figdock_poses"
    else:
        calibration_source = "unmatched"

    if parsed["replicates_merged_count"] > 0:
        warnings.append(
            f"Aggregated {parsed['replicates_merged_count']} technical replicate row(s) by geometric mean of concentration per (construct_id, metric_label)."
        )
    if parsed["other_modality_separated_count"] > 0:
        warnings.append(
            f"Strictly separated {parsed['other_modality_separated_count']} record(s) from the non-selected modality "
            "(never pooling thermodynamic Kd, Ki, and Cheng-Prusoff IC50/EC50)."
        )
    if parsed["overall_qc_fail_excluded_count"] > 0:
        warnings.append(
            f"Excluded {parsed['overall_qc_fail_excluded_count']} wet-lab row(s) failing AssayLink overall_qc=FAIL gate (WARN records preserved)."
        )
    for pw in parsed.get("warnings") or []:
        warnings.append(pw)
    if parsed["censored_count"] > 0:
        warnings.append(
            f"Excluded {parsed['censored_count']} censored assay record(s) "
            f"({parsed['censored_right_count']} right-censored, {parsed['censored_left_count']} left-censored) "
            "from point-estimate Pearson/Spearman regression; omitting censored tails can introduce directional censoring bias "
            "(one-sided bounds preserved in `censored_records` for ROC/tiered triage)."
        )
    if chosen_mod == "xc50" and parsed["records"] and all(r.get("metric_label") == "XC50_UNSPECIFIED" for r in parsed["records"]):
        warnings.append(
            "XC50 records lacked an explicit `xc50_metric` label and were tagged `XC50_UNSPECIFIED` (never assumed to be IC50)."
        )
    if threshold_policy_warning is not None:
        warnings.append(threshold_policy_warning)
    if parsed["excluded_records"]:
        warnings.append(
            f"Excluded {len(parsed['excluded_records'])} wet-lab record(s) due to AssayLink QC gates, censoring, metric separation, or missing quantitative values."
        )

    # Statistical calibration (lower docking score = stronger; lower dG_exp = stronger -> positive rho/r is good!)
    n_m = len(matched)
    spearman_rho: float | None = None
    spearman_p: float | None = None
    pearson_r: float | None = None
    pearson_p: float | None = None
    r_squared: float | None = None
    rmse_kcal: float | None = None
    mae_kcal: float | None = None
    ols_slope: float | None = None
    ols_intercept: float | None = None

    if n_m >= 2:
        x_arr = np.asarray([float(m["docking_score"]) for m in matched], dtype=float)
        y_arr = np.asarray([float(m["dg_exp_kcal_mol"]) for m in matched], dtype=float)
        if score_metric in ("vina_kcal_mol", "vinardo_kcal_mol"):
            diff = x_arr - y_arr
            raw_rmse = float(np.sqrt(np.mean(diff * diff)))
            raw_mae = float(np.mean(np.abs(diff)))
            if math.isfinite(raw_rmse):
                rmse_kcal = round(raw_rmse, 3)
            if math.isfinite(raw_mae):
                mae_kcal = round(raw_mae, 3)

        if n_m >= 3 and float(np.ptp(x_arr)) > 1e-12 and float(np.ptp(y_arr)) > 1e-12:
            try:
                sp = spearmanr(x_arr, y_arr)
                pr = pearsonr(x_arr, y_arr)
                if math.isfinite(float(sp.statistic)):
                    spearman_rho = round(float(sp.statistic), 4)
                if math.isfinite(float(sp.pvalue)):
                    spearman_p = round(float(sp.pvalue), 6)
                if math.isfinite(float(pr.statistic)):
                    pearson_r = round(float(pr.statistic), 4)
                    r_squared = round(float(pr.statistic) ** 2, 4)
                if math.isfinite(float(pr.pvalue)):
                    pearson_p = round(float(pr.pvalue), 6)
                slope_v, intercept_v = np.polyfit(x_arr, y_arr, 1)
                if math.isfinite(float(slope_v)) and math.isfinite(float(intercept_v)):
                    ols_slope = round(float(slope_v), 4)
                    ols_intercept = round(float(intercept_v), 4)
            except Exception as exc:
                warnings.append(f"Regression computation skipped due to numerical instability ({exc}).")
        else:
            warnings.append("Need >= 3 non-constant matched dry-wet compounds to compute Spearman/Pearson correlations.")
    else:
        warnings.append("Fewer than 2 dry-wet compounds matched; check ligand_id / construct_id naming.")

    # Pass UNROUNDED `_score_exact` to ROC/EF so rounding never fabricates artificial ties!
    enrichment = _compute_roc_and_enrichment(
        [float(m.pop("_score_exact", m["docking_score"])) for m in matched],
        [bool(m["is_active"]) for m in matched],
    )

    result: dict[str, Any] = {
        "schema": "figdock.sar_calibration.v1",
        "source_format": parsed["source_format"],
        "calibration_source": calibration_source,
        "selected_modality": parsed["selected_modality"],
        "modality_note": parsed["modality_note"],
        "score_metric": score_metric,
        "temperature_k": _TEMP_K,
        "rt_kcal_mol": round(RT_298K_KCAL_MOL, 4),
        "active_threshold_nm": float(effective_threshold_nm),
        "threshold_modality_basis": threshold_modality_basis,
        "modality_thresholds_nm": {
            "kd": kd_thr,
            "ki": ki_thr,
            "xc50": xc50_thr,
            "effective": float(effective_threshold_nm),
            "effective_modality": chosen_mod,
        },
        "matched_count": n_m,
        "live_matched_count": live_n,
        "embedded_matched_count": emb_n,
        "replicates_merged_count": parsed["replicates_merged_count"],
        "unmatched_wetlab_ids": unmatched_wetlab,
        "censored_count": parsed["censored_count"],
        "censored_right_count": parsed["censored_right_count"],
        "censored_left_count": parsed["censored_left_count"],
        "censored_records": annotated_censored,
        "excluded_count": len(parsed["excluded_records"]),
        "excluded_records": parsed["excluded_records"],
        "other_modality_separated_count": parsed["other_modality_separated_count"],
        "statistics": {
            "spearman_rho": spearman_rho,
            "spearman_p": spearman_p,
            "pearson_r": pearson_r,
            "pearson_p": pearson_p,
            "r_squared": r_squared,
            "rmse_kcal_mol": rmse_kcal,
            "mae_kcal_mol": mae_kcal,
            "ols_slope": ols_slope,
            "ols_intercept": ols_intercept,
            "sign_convention": "More negative docking score & more negative ΔG_exp both indicate stronger binding (positive ρ / r = stronger agreement).",
        },
        "enrichment": enrichment,
        "matched_compounds": matched,
        "warnings": warnings,
    }
    svg_text = render_sar_calibration_svg(result)
    result["calibration_svg"] = svg_text

    if output_dir is not None:
        out_p = validate_safe_path(output_dir, allow_dir=True)
        out_p.mkdir(parents=True, exist_ok=True)
        svg_file = out_p / "sar_calibration.svg"
        json_file = out_p / "sar_calibration_report.json"
        if svg_file.is_symlink() or json_file.is_symlink():
            raise PermissionError("Refusing to write calibration outputs through symlink targets.")
        svg_file.write_text(svg_text, encoding="utf-8", newline="\n")
        json_file.write_text(
            json.dumps({k: v for k, v in result.items() if k != "calibration_svg"}, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        result["svg_path"] = str(svg_file)
        result["report_path"] = str(json_file)

    return result
