"""Standard 16-tool MCP Server (`figdock-mcp`) for FigDock.

Security & compliance:
  - Every file/directory argument is checked via `validate_safe_path` (blocking traversal, dotfiles & OS credential dirs).
  - Never executes shell commands (`shell=False`) and never fabricates scores for unavailable engines.
  - Supports `--offline` / `FIGDOCK_OFFLINE=1` air-gap mode cleanly.
"""

from __future__ import annotations

import json
import math
import os
import sys
from typing import Any, Literal

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as _MCPServer

from figdock.engine import FigDockEngine
from figdock.security import validate_safe_path

mcp = _MCPServer("figdock")
_ENGINE: FigDockEngine | None = None


def _get_engine() -> FigDockEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = FigDockEngine()
    return _ENGINE


def _ok(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False, default=str)


@mcp.tool()
def check_engines() -> str:
    """Check honest local availability & licenses of Vina, Uni-Dock, Boltz-2, Chai-1, GNINA ext CLI, OpenMM & OpenFE."""
    return _ok(_get_engine().check_engines())


@mcp.tool()
def prepare_receptor(
    receptor_input: str = "",
    benchmark_id: str = "",
    output_dir: str = "",
    ph: float = 7.4,
    keep_metals: bool = True,
    keep_cofactors: bool = True,
    keep_bridge_waters: bool = False,
    protonation_method: Literal["auto", "pdb2pqr", "hydride", "reduce"] = "auto",
) -> str:
    """Clean receptor structure, protect catalytic metals/cofactors, protonate at target pH & compile Meeko PDBQT."""
    if not math.isfinite(ph) or not (1.0 <= ph <= 13.0):
        raise ValueError("`ph` must be finite and within [1.0, 13.0].")
    eng = _get_engine()
    out_p = validate_safe_path(output_dir, allow_dir=True, base_dir=eng.work_dir) if output_dir.strip() else None
    res = eng.run_prepare_receptor(
        receptor_input=receptor_input.strip() or None,
        benchmark_id=benchmark_id.strip() or None,
        output_dir=out_p,
        ph=ph,
        keep_metals=keep_metals,
        keep_cofactors=keep_cofactors,
        keep_bridge_waters=keep_bridge_waters,
        protonation_method=protonation_method,
        enforce_jail=True,
    )
    return _ok(res)


@mcp.tool()
def prepare_ligands(
    smiles_text: str = "",
    input_path: str = "",
    output_dir: str = "",
    ph: float = 7.4,
    ph_window: float = 0.5,
    enumerate_protonation: bool = True,
    enumerate_tautomers: bool = True,
    enumerate_stereoisomers: bool = True,
    num_conformers: int = 1,
    high_flex_mode: bool = False,
    exclude_pains: bool = False,
    exclude_brenk: bool = False,
    exclude_covalent_warheads: bool = False,
    seed: int = 2026,
) -> str:
    """Desalt, protonate at pH via Dimorphite-DL (Apache-2.0), embed 3D ETKDGv3/MMFF94s & compile Meeko PDBQT."""
    if len(smiles_text) > 5_000_000:
        raise ValueError("`smiles_text` exceeds 5 MB safety cap.")
    if not (1 <= num_conformers <= 16):
        raise ValueError("`num_conformers` must be in [1, 16].")
    if not math.isfinite(ph) or not (1.0 <= ph <= 13.0) or not math.isfinite(ph_window) or not (0.0 <= ph_window <= 3.0):
        raise ValueError("`ph` must be in [1.0, 13.0] and `ph_window` in [0.0, 3.0].")
    eng = _get_engine()
    out_p = validate_safe_path(output_dir, allow_dir=True, base_dir=eng.work_dir) if output_dir.strip() else None
    inp_p = validate_safe_path(input_path, must_exist=True, base_dir=eng.work_dir) if input_path.strip() else None
    res = eng.run_prepare_ligands(
        smiles_text=smiles_text.strip() or None,
        input_path=inp_p,
        output_dir=out_p,
        ph=ph,
        ph_window=ph_window,
        enumerate_protonation=enumerate_protonation,
        enumerate_tautomers=enumerate_tautomers,
        enumerate_stereoisomers=enumerate_stereoisomers,
        num_conformers=num_conformers,
        high_flex_mode=high_flex_mode,
        exclude_pains=exclude_pains,
        exclude_brenk=exclude_brenk,
        exclude_covalent_warheads=exclude_covalent_warheads,
        seed=seed,
        enforce_jail=True,
    )
    return _ok(res)


@mcp.tool()
def define_pocket_box(
    mode: Literal["reference_ligand", "residue_selection", "manual", "blind"] = "reference_ligand",
    residue_selectors: str = "",
    center_x: float | None = None,
    center_y: float | None = None,
    center_z: float | None = None,
    size_x: float = 20.0,
    size_y: float = 20.0,
    size_z: float = 20.0,
    padding_a: float = 4.0,
) -> str:
    """Define docking search box from reference ligand, residue selectors (e.g. A:766,A:769), manual coordinates, or blind cavity detection."""
    if not math.isfinite(padding_a) or not (0.5 <= padding_a <= 20.0):
        raise ValueError("`padding_a` must be in [0.5, 20.0] A.")
    center = [center_x, center_y, center_z] if (center_x is not None and center_y is not None and center_z is not None) else None
    size = [size_x, size_y, size_z] if mode == "manual" else None
    if center is not None and not all(math.isfinite(v) for v in center):
        raise ValueError("Box center coordinates must be finite numbers.")
    if size is not None and not all(math.isfinite(v) and 0.0 < v <= 80.0 for v in size):
        raise ValueError("Box sizes must be finite and within (0, 80] A.")
    return _ok(
        _get_engine().define_pocket(
            mode=mode,
            residue_selectors=residue_selectors.strip() or None,
            center=center,
            size=size,
            padding_a=padding_a,
        )
    )


@mcp.tool()
def detect_pockets(top_k: int = 5, padding_a: float = 4.0) -> str:
    """Detect druggable pockets automatically on the prepared receptor (fpocket/P2Rank or 3D geometric cavity search)."""
    if not (1 <= top_k <= 12):
        raise ValueError("`top_k` must be within [1, 12].")
    if not math.isfinite(padding_a) or not (0.5 <= padding_a <= 20.0):
        raise ValueError("`padding_a` must be within [0.5, 20.0] A.")
    return _ok(_get_engine().define_pocket(mode="blind", top_k=top_k, padding_a=padding_a))


@mcp.tool()
def submit_docking_job(
    engine: Literal["auto", "vina", "unidock", "boltz2", "chai1", "gnina_ext_cli"] = "auto",
    backend_mode: Literal["auto", "local", "remote_bundle"] = "auto",
    scoring: Literal["vina", "vinardo"] = "vina",
    exhaustiveness: int = 8,
    num_modes: int = 9,
    num_starts: int = 1,
    seed: int = 2026,
    slurm_partition: str = "gpu",
    gpu_profile: Literal["cpu", "rtx3080", "rtx4090", "a100", "auto"] = "rtx4090",
    run_sync: bool = False,
) -> str:
    """Submit a docking or AI co-folding job to the persistent SQLite queue (or export HPC/Slurm remote_bundle)."""
    if not (1 <= exhaustiveness <= 64) or not (1 <= num_modes <= 20) or not (1 <= num_starts <= 8):
        raise ValueError("`exhaustiveness` must be in [1, 64], `num_modes` in [1, 20], and `num_starts` in [1, 8].")
    return _ok(
        _get_engine().submit_docking_job(
            engine=engine,
            backend_mode=backend_mode,
            scoring=scoring,
            exhaustiveness=exhaustiveness,
            num_modes=num_modes,
            num_starts=num_starts,
            seed=seed,
            slurm_partition=slurm_partition,
            gpu_profile=gpu_profile,
            run_sync=run_sync,
        )
    )


@mcp.tool()
def get_job_status(job_id: str) -> str:
    """Query persistent SQLite status, progress, log tail & output paths of a submitted docking job."""
    rec = _get_engine().job_store.get_job(job_id)
    if rec is None:
        return _ok({"found": False, "job_id": job_id})
    return _ok({"found": True, **rec.to_dict()})


@mcp.tool()
def list_jobs(limit: int = 25) -> str:
    """List recent docking/co-folding jobs stored in the SQLite ledger."""
    if not (1 <= limit <= 200):
        raise ValueError("`limit` must be within [1, 200].")
    return _ok({"jobs": [r.to_dict() for r in _get_engine().job_store.list_jobs(limit=limit)]})


@mcp.tool()
def cancel_job(job_id: str) -> str:
    """Request cancellation of a queued or running FigDock job."""
    rec = _get_engine().job_store.cancel_job(job_id)
    return _ok({"canceled": rec is not None, "job": rec.to_dict() if rec else None})


@mcp.tool()
def validate_poses(hard_pb_gate: bool = True, max_poses_to_bust: int = 20) -> str:
    """Run real PoseBusters v0.6.5 physical plausibility gating, symmetry-aware RMSD & interface descriptors."""
    if not (1 <= max_poses_to_bust <= 100):
        raise ValueError("`max_poses_to_bust` must be within [1, 100].")
    return _ok(_get_engine().run_validate_and_rank(hard_pb_gate=hard_pb_gate, max_poses_to_bust=max_poses_to_bust))


@mcp.tool()
def rank_consensus(hard_pb_gate: bool = True) -> str:
    """Return honest scale-separated Pareto frontier & rank-average consensus leaderboard (never blends incompatible units)."""
    return _ok(_get_engine().run_validate_and_rank(hard_pb_gate=hard_pb_gate))


@mcp.tool()
def export_openfe_network(
    output_dir: str = "",
    topology: Literal["mst", "star", "mst_cycle_closure"] = "mst",
    hub_ligand_id: str = "",
    slurm_partition: str = "gpu",
    partition_by_charge: bool = False,
    allow_solvent_only: bool = False,
) -> str:
    """Build an OpenFE RBFE perturbation network with cycle-closure audit, net-charge partitioning & cluster scripts."""
    eng = _get_engine()
    out_p = validate_safe_path(output_dir, allow_dir=True, base_dir=eng.work_dir) if output_dir.strip() else None
    res = eng.run_openfe_export(
        output_dir=out_p,
        topology=topology,
        hub_ligand_id=hub_ligand_id.strip() or None,
        slurm_partition=slurm_partition,
        partition_by_charge=partition_by_charge,
        allow_solvent_only=allow_solvent_only,
        enforce_jail=True,
    )
    return _ok({k: v for k, v in res.items() if k != "network_svg"})


@mcp.tool()
def calibrate_sar(
    assay_text: str = "",
    assay_path: str = "",
    modality: Literal["auto", "kd", "ki", "xc50"] = "auto",
    score_metric: Literal["vina_kcal_mol", "vinardo_kcal_mol", "boltz2_affinity_pred"] = "vina_kcal_mol",
    active_threshold_nm: float | None = None,
    active_kd_nm: float | None = None,
    active_ki_nm: float | None = None,
    active_xc50_nm: float | None = None,
    respect_qc_gates: bool = True,
    allow_embedded_fallback: bool = False,
    output_dir: str = "",
) -> str:
    """Calibrate FigDock poses against read-only AssayLink wet-lab Kd/Ki/IC50 data (Spearman, Pearson, ROC-AUC, EF@10/20% & SVG)."""
    if len(assay_text) > 5_000_000:
        raise ValueError("`assay_text` exceeds 5 MB safety cap.")
    for t_name, t_val in (
        ("active_threshold_nm", active_threshold_nm),
        ("active_kd_nm", active_kd_nm),
        ("active_ki_nm", active_ki_nm),
        ("active_xc50_nm", active_xc50_nm),
    ):
        if t_val is not None and (not math.isfinite(t_val) or t_val <= 0.0):
            raise ValueError(f"`{t_name}` must be finite and > 0 nM.")
    eng = _get_engine()
    out_p = validate_safe_path(output_dir, allow_dir=True, base_dir=eng.work_dir) if output_dir.strip() else None
    in_p = validate_safe_path(assay_path, must_exist=True, base_dir=eng.work_dir) if assay_path.strip() else None
    res = eng.run_sar_calibration(
        assay_text=assay_text.strip() or None,
        assay_path=in_p,
        modality=modality,
        score_metric=score_metric,
        active_threshold_nm=active_threshold_nm,
        active_kd_nm=active_kd_nm,
        active_ki_nm=active_ki_nm,
        active_xc50_nm=active_xc50_nm,
        respect_qc_gates=respect_qc_gates,
        allow_embedded_fallback=allow_embedded_fallback,
        output_dir=out_p,
        enforce_jail=True,
    )
    return _ok({k: v for k, v in res.items() if k != "calibration_svg"})


@mcp.tool()
def collect_remote_bundle(
    bundle_dir: str,
    require_output_seal: bool = True,
    merge_into_session: bool = True,
) -> str:
    """Verify SHA-256 checksum integrity (`outputs/outputs.sha256`) of a returned remote_bundle, parse poses without mutating `outputs/`, and merge for dual-paradigm consensus."""
    eng = _get_engine()
    res = eng.ingest_remote_bundle(
        bundle_dir=bundle_dir.strip(),
        require_output_seal=require_output_seal,
        merge_into_session=merge_into_session,
        enforce_jail=True,
    )
    return _ok(res)


@mcp.tool()
def export_figmol_bundle(output_dir: str = "", top_n: int = 20) -> str:
    """Export Top-N poses into a standard FigMOL Studio triage bundle (.cif + .sdf + metrics + formula-safe CSV + SAR SVG + recipe)."""
    if not (1 <= top_n <= 100):
        raise ValueError("`top_n` must be within [1, 100].")
    eng = _get_engine()
    out_p = validate_safe_path(output_dir, allow_dir=True, base_dir=eng.work_dir) if output_dir.strip() else None
    res = eng.run_export_figmol_bundle(output_dir=out_p, top_n=top_n, enforce_jail=True)
    return _ok({k: v for k, v in res.items() if k != "sar_svg"})


@mcp.tool()
def export_report(output_dir: str = "", top_n: int = 20) -> str:
    """Export reproducible delivery pack (docking_recipe.yaml, methods.txt, formula-safe CSV leaderboard & SAR scatter SVG)."""
    if not (1 <= top_n <= 100):
        raise ValueError("`top_n` must be within [1, 100].")
    eng = _get_engine()
    out_p = validate_safe_path(output_dir, allow_dir=True, base_dir=eng.work_dir) if output_dir.strip() else None
    res = eng.run_export_figmol_bundle(output_dir=out_p, top_n=top_n, enforce_jail=True)
    return _ok(
        {
            "bundle_dir": res["bundle_dir"],
            "recipe_yaml": res["recipe_yaml"],
            "methods_txt": res["methods_txt"],
            "leaderboard_csv": res["leaderboard_csv"],
            "sar_svg_path": res["sar_svg_path"],
            "exported_count": res["exported_count"],
        }
    )


def main() -> None:
    if "--offline" in sys.argv:
        os.environ["FIGDOCK_OFFLINE"] = "1"
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
