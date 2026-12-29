"""AutoDock Vina v1.2.7 (Apache-2.0) docking engine adapter.

Cross-platform execution strategy (zero GPL, zero mock scores):
  1. Linux/macOS: uses the `vina` Python package when installed, or `vina` binary on PATH / `FIGDOCK_VINA_BIN`.
  2. Windows: auto-detects official Apache-2.0 `vina.exe` via `FIGDOCK_VINA_BIN`, `~/.figdock/bin/vina.exe`, or PATH
     using `subprocess.run(argv, shell=False)` (never `shell=True`) with ASCII staging for non-ASCII Windows paths.
  3. Unavailable locally: honestly returns `available=False` and provides `export_remote_bundle()` for HPC/Slurm.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import shlex
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Literal

import meeko
from rdkit import Chem

from figdock.compat import safe_write_sdf
from figdock.engines.base import BaseDockingEngine, EngineStatus, PoseResult
from figdock.jobs.compute_backend import ComputeBackend, plan_staged_input_names
from figdock.science.validation_rank import compute_symmetric_heavy_atom_rmsd, infer_parent_id
from figdock.security import resolve_executable, run_safe_subprocess, sanitize_identifier, validate_safe_path

_VINA_REMARK_RE = re.compile(
    r"REMARK\s+VINA\s+RESULT:\s*([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)",
    flags=re.IGNORECASE,
)


def _find_vina_binary() -> Path | None:
    home_bin = Path.home() / ".figdock" / "bin"
    candidates: list[str | Path] = [
        home_bin / "vina.exe",
        home_bin / "vina_1.2.7_win.exe",
        home_bin / "vina",
        "vina",
        "vina.exe",
    ]
    return resolve_executable(candidates, env_var="FIGDOCK_VINA_BIN", allowed_basenames={"vina"})


def _get_vina_version(binary: Path) -> str | None:
    try:
        res = run_safe_subprocess([str(binary), "--version"], timeout_s=10)
        txt = (res.stdout or res.stderr or "").strip()
        if txt:
            return txt.splitlines()[0].strip()
    except Exception:
        pass
    return None


def parse_vina_pdbqt_scores(pdbqt_text: str) -> list[dict[str, float]]:
    """Extract Vina affinity (kcal/mol), rmsd_lb, rmsd_ub from each MODEL in an output PDBQT string."""
    scores: list[dict[str, float]] = []
    for m in _VINA_REMARK_RE.finditer(pdbqt_text):
        scores.append(
            {
                "affinity_kcal_mol": float(m.group(1)),
                "rmsd_lb_a": float(m.group(2)),
                "rmsd_ub_a": float(m.group(3)),
            }
        )
    return scores


def pdbqt_poses_to_sdf(
    pdbqt_path: Path,
    out_sdf_path: Path,
    *,
    ligand_id: str,
    parent_id: str,
    scoring: str = "vina",
) -> list[PoseResult]:
    """Convert Vina multi-model output PDBQT to a 3D SDF via Meeko RDKitMolCreate (preserving bond orders & chirality)."""
    pdbqt_text = pdbqt_path.read_text(encoding="utf-8", errors="replace")
    scores = parse_vina_pdbqt_scores(pdbqt_text)
    if not pdbqt_text.strip():
        return []

    out_sdf_path.parent.mkdir(parents=True, exist_ok=True)
    poses: list[PoseResult] = []

    pmol = meeko.PDBQTMolecule(pdbqt_text, name=ligand_id, skip_typing=True)
    rdmols = meeko.RDKitMolCreate.from_pdbqt_mol(pmol)
    # Meeko returns a list of RDKit molecules (one per ligand component, with one conformer per pose)
    base_mol = next((m for m in rdmols if m is not None), None)
    if base_mol is None:
        raise ValueError(f"Meeko failed to reconstruct RDKit molecule from Vina output PDBQT: {pdbqt_path.name}")

    all_single_mols: list[Chem.Mol] = []
    n_confs = base_mol.GetNumConformers()
    for idx in range(n_confs):
        pose_rank = idx + 1
        sc = scores[idx] if idx < len(scores) else {}
        aff = sc.get("affinity_kcal_mol")
        rmsd_lb = sc.get("rmsd_lb_a")
        rmsd_ub = sc.get("rmsd_ub_a")

        single_mol = Chem.Mol(base_mol)
        keep_cid = base_mol.GetConformer(idx).GetId()
        for cid in [c.GetId() for c in single_mol.GetConformers() if c.GetId() != keep_cid]:
            single_mol.RemoveConformer(cid)

        single_mol.SetProp("_Name", f"{ligand_id}_pose{pose_rank}")
        single_mol.SetProp("ligand_id", ligand_id)
        single_mol.SetProp("parent_id", parent_id)
        single_mol.SetProp("pose_rank", str(pose_rank))
        if aff is not None:
            single_mol.SetProp(f"{scoring}_kcal_mol", f"{aff:.3f}")
        all_single_mols.append(single_mol)

        pose_file = out_sdf_path.parent / f"{ligand_id}_pose{pose_rank}.sdf"
        safe_write_sdf([single_mol], pose_file)

        poses.append(
            PoseResult(
                ligand_id=ligand_id,
                parent_id=parent_id,
                engine="vina",
                pose_rank=pose_rank,
                sdf_path=str(pose_file),
                vina_kcal_mol=aff if scoring == "vina" else None,
                vinardo_kcal_mol=aff if scoring == "vinardo" else None,
                rmsd_lb_a=rmsd_lb,
                rmsd_ub_a=rmsd_ub,
                extra_metrics={"scoring_function": scoring, "combined_sdf": str(out_sdf_path)},
            )
        )
    safe_write_sdf(all_single_mols, out_sdf_path)
    return poses


def _merge_multistart_poses(
    poses: list[PoseResult],
    *,
    keep_n: int,
    rmsd_cutoff_a: float = 0.5,
) -> list[PoseResult]:
    """Shared local/remote multi-start pose merger: score-sort, heavy-atom RMSD dedup (< 0.5 A) & clean rank reset."""
    sorted_p = sorted(
        poses,
        key=lambda p: (
            p.vina_kcal_mol
            if p.vina_kcal_mol is not None
            else (p.vinardo_kcal_mol if p.vinardo_kcal_mol is not None else 999.0)
        ),
    )
    deduped: list[PoseResult] = []
    for p_obj in sorted_p:
        is_dup = False
        if p_obj.sdf_path and Path(p_obj.sdf_path).exists():
            for kept_p in deduped:
                if kept_p.sdf_path and Path(kept_p.sdf_path).exists():
                    rmsd = compute_symmetric_heavy_atom_rmsd(p_obj.sdf_path, kept_p.sdf_path)
                    if rmsd is not None and rmsd < rmsd_cutoff_a:
                        is_dup = True
                        break
        if not is_dup:
            deduped.append(p_obj)
        if len(deduped) >= keep_n:
            break
    for new_rank, p_obj in enumerate(deduped, start=1):
        p_obj.extra_metrics["start_local_pose_rank"] = p_obj.pose_rank
        p_obj.pose_rank = new_rank
        # Start-local rmsd_lb/ub are relative to each individual seed's rank-1, not the global merged rank-1
        p_obj.rmsd_lb_a = None
        p_obj.rmsd_ub_a = None
    return deduped


class VinaEngine(BaseDockingEngine):
    """AutoDock Vina v1.2.7 (Apache-2.0) local + remote-bundle engine."""

    engine_name = "vina"

    def check_available(self) -> EngineStatus:
        py_vina = importlib.util.find_spec("vina") is not None
        bin_path = _find_vina_binary()
        version: str | None = None
        if bin_path is not None:
            version = _get_vina_version(bin_path)
        elif py_vina:
            try:
                import vina as _v

                version = f"vina-python {getattr(_v, '__version__', 'installed')}"
            except Exception:
                version = "vina-python"

        installed = bool(bin_path is not None or py_vina)
        return EngineStatus(
            name="vina",
            display_name="AutoDock Vina",
            category="classic_cpu",
            license="Apache-2.0",
            installed=installed,
            available=installed,
            version=version,
            executable_path=str(bin_path) if bin_path else ("python:vina" if py_vina else None),
            bundled=False,
            supports_local=installed,
            supports_remote_bundle=True,
            score_unit="kcal/mol (empirical Vina/Vinardo score; more negative is stronger)",
            notes=(
                "Supports rigid and flexible-sidechain docking with Vina/Vinardo scoring and deterministic seed."
                if installed
                else "Not installed locally. Place official Apache-2.0 vina binary on PATH, set FIGDOCK_VINA_BIN, or use export_remote_bundle()."
            ),
            install_hint=(
                "Linux/macOS: `pip install vina` or `conda install -c conda-forge autodock-vina`; "
                "Windows: download official Apache-2.0 `vina_1.2.7_win.exe` to `~/.figdock/bin/vina.exe` or set `FIGDOCK_VINA_BIN`."
            ),
        )

    def prepare_inputs(
        self,
        *,
        receptor_pdbqt: str | Path,
        ligand_pdbqts: list[dict[str, str]],
        box_center: list[float],
        box_size: list[float],
        output_dir: str | Path,
        flex_pdbqt: str | Path | None = None,
        scoring: Literal["vina", "vinardo"] = "vina",
        exhaustiveness: int = 8,
        num_modes: int = 9,
        energy_range: float = 3.0,
        seed: int = 2026,
        cpu: int = 0,
    ) -> dict[str, Any]:
        rec = validate_safe_path(receptor_pdbqt, must_exist=True, allowed_suffixes={".pdbqt"})
        out = validate_safe_path(output_dir, allow_dir=True)
        out.mkdir(parents=True, exist_ok=True)
        flex = validate_safe_path(flex_pdbqt, must_exist=True, allowed_suffixes={".pdbqt"}) if flex_pdbqt else None

        if len(box_center) != 3 or len(box_size) != 3:
            raise ValueError("box_center and box_size must each contain exactly 3 floats [x, y, z].")
        c_vals = [float(x) for x in box_center]
        s_vals = [float(s) for s in box_size]
        e_range = float(energy_range)
        if not all(math.isfinite(v) for v in (*c_vals, *s_vals, e_range)):
            raise ValueError("box_center, box_size, and energy_range must all be finite numbers (no NaN/Inf).")
        if any(s <= 0.0 or s > 80.0 for s in s_vals):
            raise ValueError("All box_size dimensions must be strictly in (0, 80] A.")
        if e_range <= 0.0 or e_range > 50.0:
            raise ValueError("energy_range must be strictly in (0, 50] kcal/mol.")
        if scoring not in ("vina", "vinardo"):
            raise ValueError(f"Unsupported Vina scoring function `{scoring}`; use 'vina' or 'vinardo'.")

        valid_ligs: list[dict[str, str]] = []
        for item in ligand_pdbqts:
            lp = validate_safe_path(item["pdbqt_path"], must_exist=True, allowed_suffixes={".pdbqt"})
            lid = sanitize_identifier(item.get("ligand_id") or lp.stem, fallback=lp.stem)
            pid = sanitize_identifier(item.get("parent_id") or lid, fallback=lid)
            valid_ligs.append({"ligand_id": lid, "parent_id": pid, "pdbqt_path": str(lp)})

        if not valid_ligs:
            raise ValueError("No valid ligand PDBQT files provided for Vina docking.")

        cfg_lines = [
            f"center_x = {float(box_center[0]):.3f}",
            f"center_y = {float(box_center[1]):.3f}",
            f"center_z = {float(box_center[2]):.3f}",
            f"size_x = {float(box_size[0]):.3f}",
            f"size_y = {float(box_size[1]):.3f}",
            f"size_z = {float(box_size[2]):.3f}",
            f"scoring = {scoring}",
            f"exhaustiveness = {max(1, min(int(exhaustiveness), 64))}",
            f"num_modes = {max(1, min(int(num_modes), 20))}",
            f"energy_range = {float(energy_range):.2f}",
            f"seed = {int(seed)}",
        ]
        if int(cpu) > 0:
            cfg_lines.append(f"cpu = {int(cpu)}")
        cfg_path = out / "vina_box.cfg"
        cfg_path.write_text("\n".join(cfg_lines) + "\n", encoding="utf-8", newline="\n")

        return {
            "receptor_pdbqt": str(rec),
            "flex_pdbqt": str(flex) if flex else None,
            "ligands": valid_ligs,
            "box_center": [float(x) for x in box_center],
            "box_size": [float(x) for x in box_size],
            "scoring": scoring,
            "exhaustiveness": max(1, min(int(exhaustiveness), 64)),
            "num_modes": max(1, min(int(num_modes), 20)),
            "energy_range": float(energy_range),
            "seed": int(seed),
            "cpu": int(cpu),
            "output_dir": str(out),
            "config_path": str(cfg_path),
        }

    def run_local(
        self,
        *,
        receptor_pdbqt: str | Path,
        ligand_pdbqts: list[dict[str, str]],
        box_center: list[float],
        box_size: list[float],
        output_dir: str | Path,
        flex_pdbqt: str | Path | None = None,
        scoring: Literal["vina", "vinardo"] = "vina",
        exhaustiveness: int = 8,
        num_modes: int = 9,
        energy_range: float = 3.0,
        seed: int = 2026,
        num_starts: int = 1,
        cpu: int = 0,
        timeout_per_ligand_s: int = 600,
        progress_cb: Any | None = None,
        cancel_check: Any | None = None,
    ) -> dict[str, Any]:
        status = self.check_available()
        if not status.available:
            raise RuntimeError(
                f"AutoDock Vina is not installed locally ({status.install_hint}). "
                "Use `export_remote_bundle()` to run on an HPC cluster instead of fabricating scores."
            )

        prep = self.prepare_inputs(
            receptor_pdbqt=receptor_pdbqt,
            ligand_pdbqts=ligand_pdbqts,
            box_center=box_center,
            box_size=box_size,
            output_dir=output_dir,
            flex_pdbqt=flex_pdbqt,
            scoring=scoring,
            exhaustiveness=exhaustiveness,
            num_modes=num_modes,
            energy_range=energy_range,
            seed=seed,
            cpu=cpu,
        )
        out_dir = Path(prep["output_dir"])
        bin_path = _find_vina_binary()

        all_poses: list[PoseResult] = []
        failed_ligands: list[dict[str, str]] = []
        succeeded_ligand_ids: set[str] = set()
        total = len(prep["ligands"])
        n_starts = max(1, min(int(num_starts), 8))
        seed_schedule = [int(prep["seed"]) + 101 * s_i for s_i in range(n_starts)]

        # On Windows, stage inputs/outputs in a pure-ASCII temp dir if target paths contain non-ASCII chars
        # so Vina's C++ std::ifstream/std::ofstream never fails on Chinese/Unicode paths.
        needs_ascii_stage = sys.platform == "win32" and (
            not str(prep["receptor_pdbqt"]).isascii()
            or not str(out_dir).isascii()
            or any(not str(x["pdbqt_path"]).isascii() for x in prep["ligands"])
        )

        stage_ctx = tempfile.TemporaryDirectory(prefix="figdock_vina_") if needs_ascii_stage else None
        try:
            stage_root = Path(stage_ctx.name) if stage_ctx is not None else None
            if stage_root is not None:
                rec_run = stage_root / "receptor.pdbqt"
                shutil.copy2(prep["receptor_pdbqt"], rec_run)
                flex_run: Path | None = None
                if prep["flex_pdbqt"]:
                    flex_run = stage_root / "flex.pdbqt"
                    shutil.copy2(prep["flex_pdbqt"], flex_run)
            else:
                rec_run = Path(prep["receptor_pdbqt"])
                flex_run = Path(prep["flex_pdbqt"]) if prep["flex_pdbqt"] else None

            for idx, lig in enumerate(prep["ligands"], start=1):
                if cancel_check is not None and cancel_check():
                    raise InterruptedError("Vina docking job canceled by user.")
                lid = lig["ligand_id"]
                pid = lig["parent_id"]
                if progress_cb is not None:
                    progress_cb(round(5.0 + 90.0 * (idx - 1) / max(1, total), 1), f"Vina docking {lid} ({idx}/{total})")

                lig_poses_accum: list[PoseResult] = []
                for start_i, run_seed in enumerate(seed_schedule, start=1):
                    if cancel_check is not None and cancel_check():
                        raise InterruptedError("Vina docking job canceled by user.")
                    start_tag = f"{lid}_s{start_i}" if n_starts > 1 else lid
                    out_pdbqt = out_dir / f"{start_tag}_vina_out.pdbqt"
                    out_sdf = out_dir / f"{start_tag}_vina_poses.sdf"

                    try:
                        if stage_root is not None:
                            lig_run = stage_root / f"lig_{idx}.pdbqt"
                            res_run = stage_root / f"out_{idx}_{start_i}.pdbqt"
                            if start_i == 1:
                                shutil.copy2(lig["pdbqt_path"], lig_run)
                        else:
                            lig_run = Path(lig["pdbqt_path"])
                            res_run = out_pdbqt

                        if bin_path is not None:
                            argv = [
                                str(bin_path),
                                "--receptor",
                                str(rec_run),
                                "--ligand",
                                str(lig_run),
                                "--center_x",
                                f"{prep['box_center'][0]:.3f}",
                                "--center_y",
                                f"{prep['box_center'][1]:.3f}",
                                "--center_z",
                                f"{prep['box_center'][2]:.3f}",
                                "--size_x",
                                f"{prep['box_size'][0]:.3f}",
                                "--size_y",
                                f"{prep['box_size'][1]:.3f}",
                                "--size_z",
                                f"{prep['box_size'][2]:.3f}",
                                "--scoring",
                                str(prep["scoring"]),
                                "--exhaustiveness",
                                str(prep["exhaustiveness"]),
                                "--num_modes",
                                str(prep["num_modes"]),
                                "--energy_range",
                                f"{prep['energy_range']:.2f}",
                                "--seed",
                                str(run_seed),
                                "--out",
                                str(res_run),
                            ]
                            if flex_run is not None:
                                argv.extend(["--flex", str(flex_run)])
                            if prep["cpu"] > 0:
                                argv.extend(["--cpu", str(prep["cpu"])])

                            proc = run_safe_subprocess(argv, timeout_s=timeout_per_ligand_s, cancel_check=cancel_check)
                            if proc.returncode != 0 or not res_run.exists():
                                err_txt = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()[:600]
                                failed_ligands.append({"ligand_id": start_tag, "reason": f"Vina failed: {err_txt}"})
                                continue
                            if stage_root is not None:
                                shutil.copy2(res_run, out_pdbqt)
                        else:
                            # Python `vina` package path (Linux/macOS)
                            from vina import Vina

                            v = Vina(sf_name=str(prep["scoring"]), cpu=int(prep["cpu"]), seed=int(run_seed), verbosity=0)
                            if flex_run is not None:
                                v.set_receptor(str(rec_run), str(flex_run))
                            else:
                                v.set_receptor(str(rec_run))
                            v.set_ligand_from_file(str(lig_run))
                            v.compute_vina_maps(center=prep["box_center"], box_size=prep["box_size"])
                            v.dock(exhaustiveness=int(prep["exhaustiveness"]), n_poses=int(prep["num_modes"]))
                            v.write_poses(str(out_pdbqt), n_poses=int(prep["num_modes"]), overwrite=True)

                        poses = pdbqt_poses_to_sdf(
                            out_pdbqt,
                            out_sdf,
                            ligand_id=start_tag,
                            parent_id=pid,
                            scoring=str(prep["scoring"]),
                        )
                        for p_obj in poses:
                            p_obj.extra_metrics["vina_seed"] = run_seed
                            p_obj.extra_metrics["start_index"] = start_i
                        lig_poses_accum.extend(poses)
                    except InterruptedError:
                        raise
                    except Exception as exc:
                        failed_ligands.append({"ligand_id": start_tag, "reason": str(exc)})

                if n_starts > 1 and lig_poses_accum:
                    keep_n = max(int(prep["num_modes"]), n_starts * 3)
                    all_poses.extend(_merge_multistart_poses(lig_poses_accum, keep_n=keep_n, rmsd_cutoff_a=0.5))
                    succeeded_ligand_ids.add(lid)
                elif lig_poses_accum:
                    all_poses.extend(lig_poses_accum)
                    succeeded_ligand_ids.add(lid)
        finally:
            if stage_ctx is not None:
                stage_ctx.cleanup()

        if progress_cb is not None:
            progress_cb(100.0, f"Vina finished: {len(all_poses)} poses across {len(succeeded_ligand_ids)}/{total} ligands.")

        return {
            "mode": "local",
            "engine": "vina",
            "engine_version": status.version,
            "scoring": scoring,
            "seed": seed,
            "num_starts": n_starts,
            "exhaustiveness": exhaustiveness,
            "box_center": prep["box_center"],
            "box_size": prep["box_size"],
            "output_dir": str(out_dir),
            "pose_count": len(all_poses),
            "poses": [p.to_dict() for p in all_poses],
            "failed_ligands": failed_ligands,
        }

    def export_remote_bundle(
        self,
        *,
        receptor_pdbqt: str | Path,
        ligand_pdbqts: list[dict[str, str]],
        box_center: list[float],
        box_size: list[float],
        output_dir: str | Path,
        flex_pdbqt: str | Path | None = None,
        scoring: Literal["vina", "vinardo"] = "vina",
        exhaustiveness: int = 8,
        num_modes: int = 9,
        num_starts: int = 1,
        seed: int = 2026,
        slurm_partition: str = "cpu",
    ) -> dict[str, Any]:
        prep = self.prepare_inputs(
            receptor_pdbqt=receptor_pdbqt,
            ligand_pdbqts=ligand_pdbqts,
            box_center=box_center,
            box_size=box_size,
            output_dir=output_dir,
            flex_pdbqt=flex_pdbqt,
            scoring=scoring,
            exhaustiveness=exhaustiveness,
            num_modes=num_modes,
            seed=seed,
        )
        n_starts = max(1, min(int(num_starts), 8))
        seed_schedule = [int(prep["seed"]) + 101 * s_i for s_i in range(n_starts)]
        rec_p = Path(prep["receptor_pdbqt"])
        cfg_p = Path(prep["config_path"])
        input_files = [rec_p, cfg_p]
        if prep["flex_pdbqt"]:
            input_files.append(Path(prep["flex_pdbqt"]))
        lig_paths = [Path(lig["pdbqt_path"]) for lig in prep["ligands"]]
        input_files.extend(lig_paths)

        planned = plan_staged_input_names(input_files)
        rec_staged = shlex.quote(planned[0][1])
        cfg_staged = shlex.quote(planned[1][1])
        offset = 2
        flex_flag = ""
        if prep["flex_pdbqt"]:
            flex_flag = f" --flex {shlex.quote(planned[2][1])}"
            offset = 3

        cmd_lines: list[str] = []
        parent_map: dict[str, str] = {}
        start_tag_map: dict[str, str] = {}
        for idx, lig in enumerate(prep["ligands"]):
            lig_staged = shlex.quote(planned[offset + idx][1])
            parent_map[lig["ligand_id"]] = lig["parent_id"]
            for start_i, run_seed in enumerate(seed_schedule, start=1):
                tag = f"{lig['ligand_id']}_s{start_i}" if n_starts > 1 else lig["ligand_id"]
                start_tag_map[tag] = lig["ligand_id"]
                parent_map[tag] = lig["parent_id"]
                out_rel = shlex.quote(f"outputs/{tag}_vina_out.pdbqt")
                cmd_lines.append(
                    f"vina --config {cfg_staged} --seed {run_seed} --receptor {rec_staged}{flex_flag} --ligand {lig_staged} --out {out_rel}"
                )

        backend = ComputeBackend(mode="remote_bundle", slurm_partition=slurm_partition, gpus=0)
        return backend.build_remote_bundle(
            out_dir=Path(output_dir),
            engine_name="vina",
            job_name="figdock_vina",
            input_files=input_files,
            command_lines=cmd_lines,
            metadata={
                "scoring": scoring,
                "box_center": prep["box_center"],
                "box_size": prep["box_size"],
                "seed": seed,
                "num_modes": prep["num_modes"],
                "num_starts": n_starts,
                "seed_schedule": seed_schedule,
                "parent_map": parent_map,
                "start_tag_map": start_tag_map,
            },
        )

    def parse_outputs(self, output_dir: Path, **kwargs: Any) -> list[PoseResult]:
        safe_dir = validate_safe_path(output_dir, must_exist=True, allow_dir=True)
        scoring = str(kwargs.get("scoring") or "vina")
        extract_dir_arg = kwargs.get("extract_dir")
        out_root = validate_safe_path(extract_dir_arg, allow_dir=True) if extract_dir_arg else safe_dir
        out_root.mkdir(parents=True, exist_ok=True)

        parent_map: dict[str, str] = dict(kwargs.get("parent_map") or {})
        start_tag_map: dict[str, str] = dict(kwargs.get("start_tag_map") or {})
        num_starts = int(kwargs.get("num_starts") or 1)
        num_modes = int(kwargs.get("num_modes") or 9)
        for cand_m in (safe_dir.parent / "bundle_manifest.json", safe_dir / "bundle_manifest.json"):
            if cand_m.exists():
                try:
                    meta = json.loads(cand_m.read_text(encoding="utf-8")).get("metadata") or {}
                    num_starts = max(num_starts, int(meta.get("num_starts") or 1))
                    num_modes = int(meta.get("num_modes") or num_modes)
                    for k, v in (meta.get("parent_map") or {}).items():
                        parent_map.setdefault(str(k), str(v))
                    for k, v in (meta.get("start_tag_map") or {}).items():
                        start_tag_map.setdefault(str(k), str(v))
                except Exception:
                    pass

        by_base_lig: dict[str, list[PoseResult]] = {}
        for pdbqt_file in sorted(safe_dir.glob("*_vina_out.pdbqt")):
            tag = pdbqt_file.name.removesuffix("_vina_out.pdbqt")
            base_lid = start_tag_map.get(tag) or (re.sub(r"_s\d+$", "", tag) if num_starts > 1 else tag)
            explicit_pid = parent_map.get(tag) or parent_map.get(base_lid)
            resolved_pid = infer_parent_id(base_lid, explicit_parent_id=explicit_pid)
            out_sdf = out_root / f"{tag}_vina_poses.sdf"
            parsed_start = pdbqt_poses_to_sdf(
                pdbqt_file,
                out_sdf,
                ligand_id=tag,
                parent_id=resolved_pid,
                scoring=scoring,
            )
            by_base_lig.setdefault(base_lid, []).extend(parsed_start)

        poses: list[PoseResult] = []
        keep_n = max(num_modes, num_starts * 3)
        for _base_lid, grp in by_base_lig.items():
            if num_starts > 1:
                poses.extend(_merge_multistart_poses(grp, keep_n=keep_n, rmsd_cutoff_a=0.5))
            else:
                poses.extend(grp)
        return poses
