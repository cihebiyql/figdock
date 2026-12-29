"""Uni-Dock (Apache-2.0) GPU high-throughput virtual screening adapter.

Supports local GPU execution when `unidock` is installed (Linux/WSL2 CUDA), AND self-contained
SSH/Slurm GPU batch bundle export for screening 1,000-100,000+ compounds. Zero mock scores.
"""

from __future__ import annotations

import shlex
import shutil
import sys
from pathlib import Path
from typing import Any, Literal

from figdock.compat import safe_read_sdf, safe_write_sdf
from figdock.engines.base import BaseDockingEngine, EngineStatus, PoseResult
from figdock.jobs.compute_backend import ComputeBackend, plan_staged_input_names
from figdock.science.validation_rank import infer_parent_id
from figdock.security import resolve_executable, run_safe_subprocess, sanitize_identifier, validate_safe_path


class UniDockEngine(BaseDockingEngine):
    """Apache-2.0 Uni-Dock GPU docking engine."""

    engine_name = "unidock"

    def check_available(self) -> EngineStatus:
        exe = None if sys.platform == "win32" else resolve_executable(["unidock"], env_var="FIGDOCK_UNIDOCK_BIN", allowed_basenames={"unidock"})
        version: str | None = None
        if exe is not None:
            try:
                res = run_safe_subprocess([str(exe), "--version"], timeout_s=10)
                txt = (res.stdout or res.stderr or "").strip()
                if txt:
                    version = txt.splitlines()[0].strip()
            except Exception:
                version = "installed"
        available = exe is not None
        return EngineStatus(
            name="unidock",
            display_name="Uni-Dock (GPU Batch Screening)",
            category="gpu_batch",
            license="Apache-2.0",
            installed=available,
            available=available,
            version=version,
            executable_path=str(exe) if exe else None,
            bundled=False,
            supports_local=available,
            supports_remote_bundle=True,
            score_unit="kcal/mol (Vina/Vinardo GPU-accelerated score; more negative is stronger)",
            notes=(
                "GPU-accelerated Vina/Vinardo docking (~1000x faster than CPU Vina for large libraries)."
                if available
                else "Not available natively on this host (Uni-Dock requires Linux/CUDA GPU). Use `export_remote_bundle()` (supports RTX 3080/4090/A100 profiles)."
            ),
            install_hint="Install on Linux/WSL2 CUDA GPU: `conda install -c conda-forge unidock` or set `FIGDOCK_UNIDOCK_BIN`.",
        )

    def prepare_inputs(
        self,
        *,
        receptor_pdbqt: str | Path,
        ligand_files: list[str | Path],
        box_center: list[float],
        box_size: list[float],
        output_dir: str | Path,
        scoring: Literal["vina", "vinardo"] = "vina",
        search_mode: Literal["fast", "balance", "detail"] = "balance",
        num_modes: int = 5,
        seed: int = 2026,
    ) -> dict[str, Any]:
        rec = validate_safe_path(receptor_pdbqt, must_exist=True, allowed_suffixes={".pdbqt"})
        out = validate_safe_path(output_dir, allow_dir=True)
        out.mkdir(parents=True, exist_ok=True)
        if len(box_center) != 3 or len(box_size) != 3:
            raise ValueError("box_center and box_size must each have 3 floats.")

        valid_ligs = [
            validate_safe_path(lp, must_exist=True, allowed_suffixes={".sdf", ".pdbqt"})
            for lp in ligand_files
        ]
        if not valid_ligs:
            raise ValueError("At least one SDF or PDBQT ligand file is required for Uni-Dock.")

        index_file = out / "ligand_index.txt"
        index_file.write_text("\n".join(str(p) for p in valid_ligs) + "\n", encoding="utf-8", newline="\n")
        return {
            "receptor_pdbqt": str(rec),
            "ligand_files": [str(p) for p in valid_ligs],
            "ligand_index": str(index_file),
            "box_center": [float(x) for x in box_center],
            "box_size": [float(x) for x in box_size],
            "scoring": scoring,
            "search_mode": search_mode,
            "num_modes": max(1, min(int(num_modes), 20)),
            "seed": int(seed),
            "output_dir": str(out),
        }

    def run_local(
        self,
        *,
        receptor_pdbqt: str | Path,
        ligand_files: list[str | Path],
        box_center: list[float],
        box_size: list[float],
        output_dir: str | Path,
        scoring: Literal["vina", "vinardo"] = "vina",
        search_mode: Literal["fast", "balance", "detail"] = "balance",
        num_modes: int = 5,
        seed: int = 2026,
        timeout_s: int = 3600,
        cancel_check: Any | None = None,
    ) -> dict[str, Any]:
        status = self.check_available()
        if not status.available or not status.executable_path:
            raise RuntimeError(
                f"Uni-Dock is not installed locally ({status.install_hint}). Use `export_remote_bundle()` instead."
            )
        prep = self.prepare_inputs(
            receptor_pdbqt=receptor_pdbqt,
            ligand_files=ligand_files,
            box_center=box_center,
            box_size=box_size,
            output_dir=output_dir,
            scoring=scoring,
            search_mode=search_mode,
            num_modes=num_modes,
            seed=seed,
        )
        out_poses_dir = Path(prep["output_dir"]) / "unidock_poses"
        if out_poses_dir.exists():
            shutil.rmtree(out_poses_dir, ignore_errors=True)
        out_poses_dir.mkdir(exist_ok=True)
        argv = [
            status.executable_path,
            "--receptor", prep["receptor_pdbqt"],
            "--ligand_index", prep["ligand_index"],
            "--center_x", f"{prep['box_center'][0]:.3f}",
            "--center_y", f"{prep['box_center'][1]:.3f}",
            "--center_z", f"{prep['box_center'][2]:.3f}",
            "--size_x", f"{prep['box_size'][0]:.3f}",
            "--size_y", f"{prep['box_size'][1]:.3f}",
            "--size_z", f"{prep['box_size'][2]:.3f}",
            "--scoring", scoring,
            "--search_mode", search_mode,
            "--num_modes", str(prep["num_modes"]),
            "--seed", str(prep["seed"]),
            "--dir", str(out_poses_dir),
        ]
        proc = run_safe_subprocess(argv, timeout_s=timeout_s, cancel_check=cancel_check)
        if proc.returncode != 0:
            raise RuntimeError(f"Uni-Dock failed: {(proc.stderr or proc.stdout)[:600]}")

        poses = self.parse_outputs(out_poses_dir, scoring=scoring)
        return {
            "mode": "local",
            "engine": "unidock",
            "engine_version": status.version,
            "scoring": scoring,
            "output_dir": str(out_poses_dir),
            "pose_count": len(poses),
            "poses": [p.to_dict() for p in poses],
        }

    def export_remote_bundle(
        self,
        *,
        receptor_pdbqt: str | Path,
        ligand_files: list[str | Path],
        box_center: list[float],
        box_size: list[float],
        output_dir: str | Path,
        scoring: Literal["vina", "vinardo"] = "vina",
        search_mode: Literal["fast", "balance", "detail"] = "balance",
        num_modes: int = 5,
        seed: int = 2026,
        slurm_partition: str = "gpu",
        gpu_profile: str = "rtx4090",
    ) -> dict[str, Any]:
        prep = self.prepare_inputs(
            receptor_pdbqt=receptor_pdbqt,
            ligand_files=ligand_files,
            box_center=box_center,
            box_size=box_size,
            output_dir=Path(output_dir) / "_staging",
            scoring=scoring,
            search_mode=search_mode,
            num_modes=num_modes,
            seed=seed,
        )
        rec_p = Path(prep["receptor_pdbqt"])
        lig_paths = [Path(p) for p in prep["ligand_files"]]
        remote_idx = Path(output_dir) / "_staging" / "remote_ligand_index.txt"
        remote_idx.write_text("", encoding="utf-8", newline="\n")

        all_in = [rec_p, remote_idx, *lig_paths]
        planned = plan_staged_input_names(all_in)
        rec_staged = planned[0][1]
        idx_staged = planned[1][1]
        lig_staged = [rel for _, rel in planned[2:]]
        remote_idx.write_text("\n".join(lig_staged) + "\n", encoding="utf-8", newline="\n")

        cmd = (
            f"unidock --receptor {shlex.quote(rec_staged)} "
            f"--ligand_index {shlex.quote(idx_staged)} "
            f"--center_x {prep['box_center'][0]:.3f} --center_y {prep['box_center'][1]:.3f} --center_z {prep['box_center'][2]:.3f} "
            f"--size_x {prep['box_size'][0]:.3f} --size_y {prep['box_size'][1]:.3f} --size_z {prep['box_size'][2]:.3f} "
            f"--scoring {shlex.quote(scoring)} --search_mode {shlex.quote(search_mode)} "
            f"--num_modes {prep['num_modes']} --seed {prep['seed']} --dir outputs"
        )
        backend = ComputeBackend(mode="remote_bundle", slurm_partition=slurm_partition, gpus=1, gpu_profile=gpu_profile)  # type: ignore[arg-type]
        return backend.build_remote_bundle(
            out_dir=Path(output_dir),
            engine_name="unidock",
            job_name="figdock_unidock",
            input_files=[rec_p, remote_idx, *lig_paths],
            command_lines=[cmd],
            metadata={"scoring": scoring, "search_mode": search_mode, "ligand_count": len(lig_paths)},
        )

    def parse_outputs(self, output_dir: Path, **kwargs: Any) -> list[PoseResult]:
        safe_dir = validate_safe_path(output_dir, must_exist=True, allow_dir=True)
        scoring = str(kwargs.get("scoring") or "vina")
        extract_dir_arg = kwargs.get("extract_dir")
        parsed_dir = validate_safe_path(extract_dir_arg, allow_dir=True) if extract_dir_arg else (safe_dir / "parsed_poses")
        parsed_dir.mkdir(parents=True, exist_ok=True)
        poses: list[PoseResult] = []
        for sdf_path in sorted(safe_dir.glob("*.sdf")):
            mols = safe_read_sdf(sdf_path, remove_hs=False, sanitize=True)
            lid = sanitize_identifier(sdf_path.stem.removesuffix("_out"), fallback=sdf_path.stem)
            for idx, mol in enumerate(mols, start=1):
                if mol is None:
                    continue
                energy: float | None = None
                for prop_key in ("ENERGY", "vina_affinity", "score", "MinimizedAffinity"):
                    if mol.HasProp(prop_key):
                        try:
                            energy = float(mol.GetProp(prop_key).split()[0])
                            break
                        except Exception:
                            pass
                single_sdf = parsed_dir / f"{lid}_unidock_pose{idx}.sdf"
                safe_write_sdf([mol], single_sdf)
                explicit_pid = mol.GetProp("parent_id").strip() if mol.HasProp("parent_id") else None
                poses.append(
                    PoseResult(
                        ligand_id=lid,
                        parent_id=infer_parent_id(lid, explicit_parent_id=explicit_pid),
                        engine="unidock",
                        pose_rank=idx,
                        sdf_path=str(single_sdf),
                        vina_kcal_mol=energy if scoring == "vina" else None,
                        vinardo_kcal_mol=energy if scoring == "vinardo" else None,
                        extra_metrics={"scoring_function": scoring},
                    )
                )
        return poses
