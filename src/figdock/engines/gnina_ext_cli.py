"""Strictly optional, user-installed external GNINA CLI subprocess adapter.

COMPLIANCE NOTICE (`BINARY-NO-GPL-BUNDLING`):
  - FigDock NEVER bundles, links, distributes, or pip-depends on `gnina` or `OpenBabel` (GPL-2.0).
  - This adapter ONLY invokes an external binary explicitly installed & configured by the user
    via `FIGDOCK_GNINA_BIN` (or PATH), strictly via `subprocess.run(argv, shell=False)`.
"""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

from figdock.compat import safe_read_sdf, safe_write_sdf
from figdock.engines.base import BaseDockingEngine, EngineStatus, PoseResult
from figdock.jobs.compute_backend import ComputeBackend, plan_staged_input_names
from figdock.science.validation_rank import infer_parent_id
from figdock.security import resolve_executable, run_safe_subprocess, sanitize_identifier, validate_safe_path


class GninaExternalCliEngine(BaseDockingEngine):
    """Optional external user-installed GNINA CLI wrapper (NEVER bundled)."""

    engine_name = "gnina_ext_cli"

    def check_available(self) -> EngineStatus:
        exe = resolve_executable(["gnina"], env_var="FIGDOCK_GNINA_BIN", allowed_basenames={"gnina"})
        version: str | None = None
        if exe is not None:
            try:
                res = run_safe_subprocess([str(exe), "--version"], timeout_s=10)
                txt = (res.stdout or res.stderr or "").strip()
                if txt:
                    version = txt.splitlines()[0].strip()
            except Exception:
                version = "external-cli"
        available = exe is not None
        return EngineStatus(
            name="gnina_ext_cli",
            display_name="GNINA (Optional External User CLI)",
            category="external_cli_optional",
            license="External user-installed CLI (GPL-2.0 OpenBabel; ZERO bundling by FigDock)",
            installed=available,
            available=available,
            version=version,
            executable_path=str(exe) if exe else None,
            bundled=False,
            supports_local=available,
            supports_remote_bundle=True,
            score_unit="CNNscore in [0, 1] + CNNaffinity (pK proxy); NOT blended with Vina kcal/mol",
            notes=(
                "User-installed external CLI detected; invoked strictly via shell=False subprocess."
                if available
                else "Not configured. FigDock does NOT bundle gnina (GPL-2.0 OpenBabel). Set FIGDOCK_GNINA_BIN or use remote Docker/Singularity."
            ),
            install_hint="User-managed external install only (e.g. official gnina container or user-built Linux binary via FIGDOCK_GNINA_BIN).",
        )

    def prepare_inputs(
        self,
        *,
        receptor_path: str | Path,
        ligand_sdf: str | Path,
        box_center: list[float],
        box_size: list[float],
        output_dir: str | Path,
        exhaustiveness: int = 8,
        num_modes: int = 9,
        seed: int = 2026,
    ) -> dict[str, Any]:
        rec = validate_safe_path(receptor_path, must_exist=True, allowed_suffixes={".pdb", ".pdbqt"})
        lig = validate_safe_path(ligand_sdf, must_exist=True, allowed_suffixes={".sdf", ".pdbqt"})
        out = validate_safe_path(output_dir, allow_dir=True)
        out.mkdir(parents=True, exist_ok=True)
        if len(box_center) != 3 or len(box_size) != 3:
            raise ValueError("box_center and box_size must each have 3 floats.")
        return {
            "receptor_path": str(rec),
            "ligand_sdf": str(lig),
            "box_center": [float(x) for x in box_center],
            "box_size": [float(x) for x in box_size],
            "exhaustiveness": max(1, min(int(exhaustiveness), 64)),
            "num_modes": max(1, min(int(num_modes), 20)),
            "seed": int(seed),
            "output_dir": str(out),
        }

    def run_local(
        self,
        *,
        receptor_path: str | Path,
        ligand_sdf: str | Path,
        box_center: list[float],
        box_size: list[float],
        output_dir: str | Path,
        exhaustiveness: int = 8,
        num_modes: int = 9,
        seed: int = 2026,
        timeout_s: int = 1200,
        cancel_check: Any | None = None,
    ) -> dict[str, Any]:
        status = self.check_available()
        if not status.available or not status.executable_path:
            raise RuntimeError(
                "External GNINA CLI is not configured (set FIGDOCK_GNINA_BIN). FigDock never bundles gnina or fabricates CNN scores."
            )
        prep = self.prepare_inputs(
            receptor_path=receptor_path,
            ligand_sdf=ligand_sdf,
            box_center=box_center,
            box_size=box_size,
            output_dir=output_dir,
            exhaustiveness=exhaustiveness,
            num_modes=num_modes,
            seed=seed,
        )
        out_dir = Path(prep["output_dir"])
        for old_sdf in out_dir.glob("*_gnina_out.sdf"):
            old_sdf.unlink(missing_ok=True)
        out_sdf = out_dir / f"{Path(prep['ligand_sdf']).stem}_gnina_out.sdf"
        argv = [
            status.executable_path,
            "-r", prep["receptor_path"],
            "-l", prep["ligand_sdf"],
            "--center_x", f"{prep['box_center'][0]:.3f}",
            "--center_y", f"{prep['box_center'][1]:.3f}",
            "--center_z", f"{prep['box_center'][2]:.3f}",
            "--size_x", f"{prep['box_size'][0]:.3f}",
            "--size_y", f"{prep['box_size'][1]:.3f}",
            "--size_z", f"{prep['box_size'][2]:.3f}",
            "--exhaustiveness", str(prep["exhaustiveness"]),
            "--num_modes", str(prep["num_modes"]),
            "--seed", str(prep["seed"]),
            "-o", str(out_sdf),
        ]
        proc = run_safe_subprocess(argv, timeout_s=timeout_s, cancel_check=cancel_check)
        if proc.returncode != 0 or not out_sdf.exists():
            raise RuntimeError(f"External GNINA CLI failed: {(proc.stderr or proc.stdout)[:600]}")
        poses = self.parse_outputs(Path(prep["output_dir"]))
        return {
            "mode": "local",
            "engine": "gnina_ext_cli",
            "engine_version": status.version,
            "output_dir": prep["output_dir"],
            "pose_count": len(poses),
            "poses": [p.to_dict() for p in poses],
        }

    def export_remote_bundle(
        self,
        *,
        receptor_path: str | Path,
        ligand_sdf: str | Path,
        box_center: list[float],
        box_size: list[float],
        output_dir: str | Path,
        exhaustiveness: int = 8,
        num_modes: int = 9,
        seed: int = 2026,
        slurm_partition: str = "gpu",
        gpu_profile: str = "rtx4090",
    ) -> dict[str, Any]:
        prep = self.prepare_inputs(
            receptor_path=receptor_path,
            ligand_sdf=ligand_sdf,
            box_center=box_center,
            box_size=box_size,
            output_dir=Path(output_dir) / "_staging",
            exhaustiveness=exhaustiveness,
            num_modes=num_modes,
            seed=seed,
        )
        rec_p = Path(prep["receptor_path"])
        lig_p = Path(prep["ligand_sdf"])
        planned = plan_staged_input_names([rec_p, lig_p])
        out_name = sanitize_identifier(lig_p.stem, fallback="ligand", max_len=64)
        cmd = (
            f"# Requires user-installed external gnina binary on remote node (not bundled by FigDock)\n"
            f"gnina -r {shlex.quote(planned[0][1])} -l {shlex.quote(planned[1][1])} "
            f"--center_x {prep['box_center'][0]:.3f} --center_y {prep['box_center'][1]:.3f} --center_z {prep['box_center'][2]:.3f} "
            f"--size_x {prep['box_size'][0]:.3f} --size_y {prep['box_size'][1]:.3f} --size_z {prep['box_size'][2]:.3f} "
            f"--exhaustiveness {prep['exhaustiveness']} --num_modes {prep['num_modes']} --seed {prep['seed']} "
            f"-o {shlex.quote(f'outputs/{out_name}_gnina_out.sdf')}"
        )
        backend = ComputeBackend(mode="remote_bundle", slurm_partition=slurm_partition, gpus=1, gpu_profile=gpu_profile)  # type: ignore[arg-type]
        return backend.build_remote_bundle(
            out_dir=Path(output_dir),
            engine_name="gnina_ext_cli",
            job_name="figdock_gnina_ext",
            input_files=[rec_p, lig_p],
            command_lines=[cmd],
        )

    def parse_outputs(self, output_dir: Path, **kwargs: Any) -> list[PoseResult]:
        safe_dir = validate_safe_path(output_dir, must_exist=True, allow_dir=True)
        poses: list[PoseResult] = []
        extract_dir_arg = kwargs.get("extract_dir")
        parsed_dir = validate_safe_path(extract_dir_arg, allow_dir=True) if extract_dir_arg else (safe_dir / "parsed_poses")
        parsed_dir.mkdir(parents=True, exist_ok=True)
        for sdf_path in sorted(safe_dir.glob("*_gnina_out.sdf")):
            lid = sanitize_identifier(sdf_path.name.removesuffix("_gnina_out.sdf"), fallback=sdf_path.stem)
            mols = safe_read_sdf(sdf_path, remove_hs=False, sanitize=True)
            for idx, mol in enumerate(mols, start=1):
                if mol is None:
                    continue
                cnn_sc = float(mol.GetProp("CNNscore")) if mol.HasProp("CNNscore") else None
                cnn_af = float(mol.GetProp("CNNaffinity")) if mol.HasProp("CNNaffinity") else None
                vina_sc = float(mol.GetProp("minimizedAffinity")) if mol.HasProp("minimizedAffinity") else None
                single = parsed_dir / f"{lid}_gnina_pose{idx}.sdf"
                safe_write_sdf([mol], single)
                explicit_pid = mol.GetProp("parent_id").strip() if mol.HasProp("parent_id") else None
                poses.append(
                    PoseResult(
                        ligand_id=lid,
                        parent_id=infer_parent_id(lid, explicit_parent_id=explicit_pid),
                        engine="gnina_ext_cli",
                        pose_rank=idx,
                        sdf_path=str(single),
                        vina_kcal_mol=vina_sc,
                        gnina_cnn_score=cnn_sc,
                        gnina_cnn_affinity=cnn_af,
                    )
                )
        return poses
