"""Typer CLI for FigDock (`figdock`)."""

from __future__ import annotations

import json
import os
import webbrowser
from pathlib import Path
from typing import Any, Literal

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from figdock._version import __version__
from figdock.engine import FigDockEngine
from figdock.science.figmol_handoff import export_figmol_triage_bundle
from figdock.science.ligand_prep import prepare_ligands
from figdock.science.openfe_bridge import export_openfe_project
from figdock.science.pocket_box import box_from_reference_ligand, box_from_residues, detect_pockets_blind
from figdock.science.receptor_prep import prepare_receptor
from figdock.science.validation_rank import validate_and_rank_poses
from figdock.server.app import create_app

app = typer.Typer(
    name="figdock",
    help="FigDock — Local-first AI-native molecular docking, virtual screening & CADD affinity funnel workbench (MIT, zero GPL).",
    no_args_is_help=True,
)
console = Console()


@app.command("version")
def cmd_version() -> None:
    """Show FigDock version."""
    typer.echo(f"figdock {__version__}")


@app.command("engines")
def cmd_engines(json_out: bool = typer.Option(False, "--json", help="Emit JSON output.")) -> None:
    """Check local availability of Vina, Uni-Dock, Boltz-2, Chai-1, OpenMM, OpenFE & compute hardware."""
    eng = FigDockEngine()
    try:
        info = eng.check_engines()
    finally:
        eng.close()
    if json_out:
        typer.echo(json.dumps(info, indent=2, ensure_ascii=False))
        return
    table = Table(title=f"FigDock v{__version__} Engine & Hardware Status")
    table.add_column("Engine")
    table.add_column("Category")
    table.add_column("Available")
    table.add_column("License")
    table.add_column("Version / Path")
    for _k, v in info["engines"].items():
        table.add_row(
            v["display_name"],
            v["category"],
            "[green]YES[/green]" if v["available"] else "[yellow]NO (remote_bundle ready)[/yellow]",
            v["license"],
            str(v.get("version") or v.get("executable_path") or "-"),
        )
    console.print(table)


@app.command("open")
def cmd_open(
    port: int = typer.Option(8767, "--port", help="Localhost port (binds strictly to 127.0.0.1)."),
    offline: bool = typer.Option(False, "--offline", help="Disable all outbound network fetches (air-gap mode)."),
    no_browser: bool = typer.Option(False, "--no-browser", help="Start server without opening browser."),
    work_dir: Path | None = typer.Option(None, "--work-dir", help="Optional persistent workspace directory."),
) -> None:
    """Launch the local-first FigDock Web Studio strictly on 127.0.0.1."""
    if offline:
        os.environ["FIGDOCK_OFFLINE"] = "1"
    eng = FigDockEngine(work_dir=work_dir)
    web_app = create_app(engine=eng)
    url = f"http://127.0.0.1:{port}/"
    console.print(f"[bold teal]FigDock Studio v{__version__}[/bold teal] listening on {url} (offline={offline})")
    if not no_browser:
        webbrowser.open(url)
    uvicorn.run(web_app, host="127.0.0.1", port=port, log_level="warning")


@app.command("prep-receptor")
def cmd_prep_receptor(
    receptor: str = typer.Argument(..., help="Local PDB/mmCIF path or 4-letter RCSB PDB ID."),
    out_dir: Path = typer.Option(Path("./figdock_receptor"), "--out", "-o"),
    ph: float = typer.Option(7.4, "--ph"),
    keep_metals: bool = typer.Option(True, "--keep-metals/--drop-metals"),
    keep_cofactors: bool = typer.Option(True, "--keep-cofactors/--drop-cofactors"),
    keep_bridge_waters: bool = typer.Option(False, "--keep-bridge-waters"),
    protonation: Literal["auto", "pdb2pqr", "hydride", "reduce"] = typer.Option("auto", "--protonation"),
) -> None:
    """Clean, protect catalytic metals/cofactors, protonate at target pH & compile Meeko PDBQT."""
    res = prepare_receptor(
        receptor_input=receptor,
        output_dir=out_dir,
        ph=ph,
        keep_metals=keep_metals,
        keep_cofactors=keep_cofactors,
        keep_bridge_waters=keep_bridge_waters,
        protonation_method=protonation,
    )
    typer.echo(json.dumps(res["outputs"], indent=2, ensure_ascii=False))


@app.command("prep-ligands")
def cmd_prep_ligands(
    input_file: Path = typer.Argument(..., help="Input SMILES/CSV/TSV/SDF/MOL2 file."),
    out_dir: Path = typer.Option(Path("./figdock_ligands"), "--out", "-o"),
    ph: float = typer.Option(7.4, "--ph"),
    ph_window: float = typer.Option(0.5, "--ph-window"),
    seed: int = typer.Option(2026, "--seed"),
) -> None:
    """Desalt, protonate via Dimorphite-DL, embed 3D ETKDGv3/MMFF94s & compile Meeko PDBQT."""
    res = prepare_ligands(output_dir=out_dir, input_path=input_file, ph=ph, ph_window=ph_window, seed=seed)
    typer.echo(
        json.dumps(
            {
                "prepared_variants": res["prepared_variants_count"],
                "rejected": res["rejected_count"],
                "combined_sdf": res["combined_sdf"],
                "pdbqt_dir": res["pdbqt_dir"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


@app.command("pocket")
def cmd_pocket(
    receptor: Path = typer.Argument(..., help="Clean receptor CIF/PDB."),
    ref_ligand: Path | None = typer.Option(None, "--ref-ligand"),
    residues: str | None = typer.Option(None, "--residues", help="e.g. A:766,A:769,A:831"),
    blind: bool = typer.Option(False, "--blind", help="Detect top pockets automatically."),
    padding: float = typer.Option(4.0, "--padding"),
) -> None:
    """Define docking box from reference ligand, residue selection, or blind cavity detection."""
    if blind:
        out: Any = detect_pockets_blind(receptor, padding_a=padding)
    elif ref_ligand is not None:
        out = box_from_reference_ligand(receptor, ref_ligand, padding_a=padding).to_dict()
    elif residues is not None:
        out = box_from_residues(receptor, residues, padding_a=padding).to_dict()
    else:
        raise typer.BadParameter("Specify one of --ref-ligand, --residues, or --blind.")
    typer.echo(json.dumps(out, indent=2, ensure_ascii=False))


@app.command("dock")
def cmd_dock(
    receptor: Path = typer.Option(..., "--receptor", "-r", help="Receptor PDB/mmCIF file."),
    ligands: Path = typer.Option(..., "--ligands", "-l", help="Ligands SMILES/CSV/SDF file."),
    out_dir: Path = typer.Option(Path("./figdock_run"), "--out", "-o"),
    engine: Literal["auto", "vina", "unidock", "boltz2", "chai1", "gnina_ext_cli"] = typer.Option("auto", "--engine", "-e"),
    mode: Literal["auto", "local", "remote_bundle"] = typer.Option("auto", "--mode"),
    scoring: Literal["vina", "vinardo"] = typer.Option("vina", "--scoring"),
    exhaustiveness: int = typer.Option(8, "--exhaustiveness"),
    seed: int = typer.Option(2026, "--seed"),
) -> None:
    """Run end-to-end prep -> pocket -> docking/co-folding -> PoseBusters gate."""
    eng = FigDockEngine(work_dir=out_dir)
    try:
        eng.run_prepare_receptor(receptor_input=receptor)
        eng.run_prepare_ligands(input_path=ligands, seed=seed)
        if eng.pocket_box is None:
            eng.define_pocket(mode="blind")
        job = eng.submit_docking_job(
            engine=engine,
            backend_mode=mode,
            scoring=scoring,
            exhaustiveness=exhaustiveness,
            seed=seed,
            run_sync=True,
        )
        typer.echo(json.dumps(job, indent=2, ensure_ascii=False))
    finally:
        eng.close()


@app.command("validate")
def cmd_validate(
    receptor: Path = typer.Option(..., "--receptor", "-r"),
    pose_sdf: Path = typer.Option(..., "--pose", "-p"),
    ref_sdf: Path | None = typer.Option(None, "--ref"),
) -> None:
    """Run real PoseBusters physical validation & symmetry-aware RMSD on a pose SDF."""
    res = validate_and_rank_poses(
        poses=[{"ligand_id": pose_sdf.stem, "parent_id": pose_sdf.stem, "engine": "external", "pose_rank": 1, "sdf_path": str(pose_sdf)}],
        receptor_path=receptor,
        ref_ligand_sdf=ref_sdf,
        hard_pb_gate=True,
    )
    typer.echo(json.dumps(res, indent=2, ensure_ascii=False))


@app.command("consensus")
def cmd_consensus(
    receptor: Path = typer.Option(..., "--receptor", "-r"),
    pose_sdfs: list[Path] = typer.Argument(..., help="Pose SDF files to gate through PoseBusters & rank."),
    ref_sdf: Path | None = typer.Option(None, "--ref"),
    hard_pb_gate: bool = typer.Option(True, "--hard-pb-gate/--no-hard-pb-gate"),
) -> None:
    """Validate poses with PoseBusters + real FreeSASA and emit honest scale-separated consensus ranking."""
    poses = [
        {"ligand_id": p.stem, "parent_id": p.stem, "engine": "external", "pose_rank": i, "sdf_path": str(p)}
        for i, p in enumerate(pose_sdfs, start=1)
    ]
    res = validate_and_rank_poses(poses=poses, receptor_path=receptor, ref_ligand_sdf=ref_sdf, hard_pb_gate=hard_pb_gate)
    typer.echo(json.dumps(res, indent=2, ensure_ascii=False))


@app.command("openfe-export")
def cmd_openfe_export(
    ligands_sdf: list[Path] = typer.Argument(..., help="2+ ligand SDF files for RBFE network planning."),
    receptor: Path | None = typer.Option(None, "--receptor", "-r"),
    out_dir: Path = typer.Option(Path("./figdock_openfe"), "--out", "-o"),
    topology: Literal["mst", "star", "lomap"] = typer.Option("mst", "--topology"),
) -> None:
    """Export an OpenFE RBFE perturbation network with automatic net-charge red-light alerts."""
    res = export_openfe_project(output_dir=out_dir, receptor_path=receptor, ligand_sdf_paths=list(ligands_sdf), topology=topology)
    typer.echo(
        json.dumps(
            {
                "project_dir": res["project_dir"],
                "active_mapper": res["active_mapper"],
                "has_red_light_alerts": res["has_red_light_alerts"],
                "red_alerts": res["red_alerts"],
                "svg_path": res["svg_path"],
                "slurm_script": res["slurm_script"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


@app.command("handoff-figmol")
def cmd_handoff_figmol(
    receptor: Path = typer.Option(..., "--receptor", "-r"),
    pose_sdfs: list[Path] = typer.Argument(..., help="Docked pose SDF files."),
    out_dir: Path = typer.Option(Path("./figdock_triage_bundle"), "--out", "-o"),
    skip_validate: bool = typer.Option(False, "--skip-validate", help="Skip PoseBusters gating (marks pb_valid=NOT_EVALUATED, never True)."),
) -> None:
    """Package docked poses into a standard FigMOL Studio triage bundle (runs real PoseBusters validation by default)."""
    raw_poses = [
        {"consensus_rank": i, "ligand_id": p.stem, "parent_id": p.stem, "engine": "vina", "sdf_path": str(p), "pb_valid": None}
        for i, p in enumerate(pose_sdfs, start=1)
    ]
    if skip_validate:
        ranked_poses = raw_poses
    else:
        ranked_poses = validate_and_rank_poses(poses=raw_poses, receptor_path=receptor, hard_pb_gate=True)["ranked_poses"]
    res = export_figmol_triage_bundle(output_dir=out_dir, receptor_path=receptor, ranked_poses=ranked_poses)
    typer.echo(json.dumps({k: v for k, v in res.items() if k != "sar_svg"}, indent=2, ensure_ascii=False))


@app.command("mcp-install")
def cmd_mcp_install(
    client: Literal["claude", "cursor", "codex"] = typer.Argument("claude", help="Target MCP client."),
) -> None:
    """Print copy-pasteable MCP client configuration for `figdock-mcp`."""
    cfg = {
        "mcpServers": {
            "figdock": {
                "command": "figdock-mcp",
                "args": [],
                "env": {"FIGDOCK_OFFLINE": "0"},
            }
        }
    }
    typer.echo(f"# Configuration snippet for {client}:\n" + json.dumps(cfg, indent=2))
