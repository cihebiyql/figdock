"""Standard 14-tool MCP Server (`figdock-mcp`) for FigDock.

Security & compliance:
  - Every file/directory argument is checked via `validate_safe_path` (blocking traversal, dotfiles & OS credential dirs).
  - Never executes shell commands (`shell=False`) and never fabricates scores for unavailable engines.
  - Supports `--offline` / `FIGDOCK_OFFLINE=1` air-gap mode cleanly.
"""

from __future__ import annotations

import json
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
    seed: int = 2026,
) -> str:
    """Desalt, protonate at pH via Dimorphite-DL (Apache-2.0), embed 3D ETKDGv3/MMFF94s & compile Meeko PDBQT."""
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
    center = [center_x, center_y, center_z] if (center_x is not None and center_y is not None and center_z is not None) else None
    size = [size_x, size_y, size_z] if mode == "manual" else None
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
    return _ok(_get_engine().define_pocket(mode="blind", top_k=top_k, padding_a=padding_a))


@mcp.tool()
def submit_docking_job(
    engine: Literal["auto", "vina", "unidock", "boltz2", "chai1", "gnina_ext_cli"] = "auto",
    backend_mode: Literal["auto", "local", "remote_bundle"] = "auto",
    scoring: Literal["vina", "vinardo"] = "vina",
    exhaustiveness: int = 8,
    num_modes: int = 9,
    seed: int = 2026,
    slurm_partition: str = "gpu",
    run_sync: bool = False,
) -> str:
    """Submit a docking or AI co-folding job to the persistent SQLite queue (or export HPC/Slurm remote_bundle)."""
    return _ok(
        _get_engine().submit_docking_job(
            engine=engine,
            backend_mode=backend_mode,
            scoring=scoring,
            exhaustiveness=exhaustiveness,
            num_modes=num_modes,
            seed=seed,
            slurm_partition=slurm_partition,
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
    return _ok({"jobs": [r.to_dict() for r in _get_engine().job_store.list_jobs(limit=limit)]})


@mcp.tool()
def cancel_job(job_id: str) -> str:
    """Request cancellation of a queued or running FigDock job."""
    rec = _get_engine().job_store.cancel_job(job_id)
    return _ok({"canceled": rec is not None, "job": rec.to_dict() if rec else None})


@mcp.tool()
def validate_poses(hard_pb_gate: bool = True, max_poses_to_bust: int = 20) -> str:
    """Run real PoseBusters v0.6.5 physical plausibility gating, symmetry-aware RMSD & interface descriptors."""
    return _ok(_get_engine().run_validate_and_rank(hard_pb_gate=hard_pb_gate, max_poses_to_bust=max_poses_to_bust))


@mcp.tool()
def rank_consensus(hard_pb_gate: bool = True) -> str:
    """Return honest scale-separated Pareto frontier & rank-average consensus leaderboard (never blends incompatible units)."""
    return _ok(_get_engine().run_validate_and_rank(hard_pb_gate=hard_pb_gate))


@mcp.tool()
def export_openfe_network(
    output_dir: str = "",
    topology: Literal["mst", "star", "lomap"] = "mst",
    hub_ligand_id: str = "",
    slurm_partition: str = "gpu",
) -> str:
    """Build an OpenFE RBFE perturbation network with automatic net-charge/macrocycle red-light alerts & cluster scripts."""
    eng = _get_engine()
    out_p = validate_safe_path(output_dir, allow_dir=True, base_dir=eng.work_dir) if output_dir.strip() else None
    res = eng.run_openfe_export(
        output_dir=out_p,
        topology=topology,
        hub_ligand_id=hub_ligand_id.strip() or None,
        slurm_partition=slurm_partition,
        enforce_jail=True,
    )
    return _ok({k: v for k, v in res.items() if k != "network_svg"})


@mcp.tool()
def export_figmol_bundle(output_dir: str = "", top_n: int = 20) -> str:
    """Export Top-N poses into a standard FigMOL Studio triage bundle (.cif + .sdf + metrics + formula-safe CSV + SAR SVG + recipe)."""
    eng = _get_engine()
    out_p = validate_safe_path(output_dir, allow_dir=True, base_dir=eng.work_dir) if output_dir.strip() else None
    res = eng.run_export_figmol_bundle(output_dir=out_p, top_n=top_n, enforce_jail=True)
    return _ok({k: v for k, v in res.items() if k != "sar_svg"})


@mcp.tool()
def export_report(output_dir: str = "", top_n: int = 20) -> str:
    """Export reproducible delivery pack (docking_recipe.yaml, methods.txt, formula-safe CSV leaderboard & SAR scatter SVG)."""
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
