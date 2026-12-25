"""Heterogeneous ComputeBackend router (`local_cpu`, `local_gpu`, `wsl_gpu`, `remote_bundle`).

Honestly probes local CPU cores, NVIDIA GPU (`nvidia-smi`), and WSL2 Linux availability without
faking missing accelerators, and builds reproducible SSH/Slurm offline execution bundles when
heavy GPU engines (Uni-Dock / Boltz-2 / Chai-1 / OpenFE) are routed to a remote HPC cluster.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from figdock.security import resolve_executable, run_safe_subprocess, sanitize_identifier, validate_safe_path

BackendMode = Literal["local_cpu", "local_gpu", "wsl_gpu", "remote_bundle"]


@dataclass
class ComputeCapabilities:
    os_name: str
    python_version: str
    cpu_count: int
    nvidia_gpu_detected: bool
    gpu_name: str | None
    gpu_vram_mb: int | None
    wsl_available: bool
    wsl_distros: list[str]
    recommended_modes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_compute_capabilities() -> ComputeCapabilities:
    """Probe local CPU, NVIDIA GPU, and WSL2 distros safely (`shell=False`, short timeouts)."""
    gpu_detected = False
    gpu_name: str | None = None
    gpu_vram_mb: int | None = None

    nvidia_smi = resolve_executable(["nvidia-smi"], allowed_basenames={"nvidia-smi"})
    if nvidia_smi is not None:
        try:
            res = run_safe_subprocess(
                [str(nvidia_smi), "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                timeout_s=5,
            )
            if res.returncode == 0 and res.stdout.strip():
                first = res.stdout.strip().splitlines()[0]
                parts = [x.strip() for x in first.split(",")]
                if parts:
                    gpu_detected = True
                    gpu_name = parts[0]
                    if len(parts) > 1 and parts[1].isdigit():
                        gpu_vram_mb = int(parts[1])
        except Exception:
            pass

    wsl_distros: list[str] = []
    if sys.platform == "win32":
        wsl_exe = resolve_executable(["wsl"], allowed_basenames={"wsl"})
        if wsl_exe is not None:
            try:
                res = run_safe_subprocess([str(wsl_exe), "-l", "-q"], timeout_s=5)
                if res.returncode == 0:
                    cleaned = res.stdout.replace("\x00", "")
                    for line in cleaned.splitlines():
                        item = line.strip()
                        if item and "no installed" not in item.lower() and "subsystem" not in item.lower():
                            wsl_distros.append(item)
            except Exception:
                pass

    rec_modes = ["local_cpu"]
    if gpu_detected and sys.platform != "win32":
        rec_modes.append("local_gpu")
    if gpu_detected and sys.platform == "win32" and wsl_distros:
        rec_modes.append("wsl_gpu")
    rec_modes.append("remote_bundle")

    return ComputeCapabilities(
        os_name=f"{platform.system()} {platform.release()}",
        python_version=platform.python_version(),
        cpu_count=os.cpu_count() or 1,
        nvidia_gpu_detected=gpu_detected,
        gpu_name=gpu_name,
        gpu_vram_mb=gpu_vram_mb,
        wsl_available=bool(wsl_distros),
        wsl_distros=wsl_distros,
        recommended_modes=rec_modes,
    )


def plan_staged_input_names(input_files: list[Path]) -> list[tuple[Path, str]]:
    """Single source of truth mapping input Paths to deterministic, shell-safe `inputs/<name>` relative paths."""
    planned: list[tuple[Path, str]] = []
    used_names: set[str] = set()
    for idx, src in enumerate(input_files, start=1):
        safe_src = validate_safe_path(src, must_exist=True)
        clean_stem = sanitize_identifier(safe_src.stem, fallback=f"input_{idx:04d}", max_len=64)
        clean_suf = re.sub(r"[^A-Za-z0-9.]+", "", safe_src.suffix) or ".dat"
        staged_name = f"{clean_stem}{clean_suf}"
        if staged_name in used_names:
            staged_name = f"{clean_stem}_{idx:04d}{clean_suf}"
        used_names.add(staged_name)
        planned.append((safe_src, f"inputs/{staged_name}"))
    return planned


class ComputeBackend:
    """Unified compute target abstraction supporting local execution and Slurm/SSH remote bundle export."""

    def __init__(self, mode: BackendMode = "local_cpu", slurm_partition: str = "gpu", gpus: int = 1) -> None:
        self.mode: BackendMode = mode
        self.slurm_partition = sanitize_identifier(slurm_partition, fallback="gpu", max_len=40)
        self.gpus = max(0, min(int(gpus), 8))

    def build_remote_bundle(
        self,
        *,
        out_dir: Path,
        engine_name: str,
        job_name: str,
        input_files: list[Path],
        command_lines: list[str],
        metadata: dict[str, Any] | None = None,
        cpus: int = 8,
        mem_gb: int = 32,
        walltime: str = "04:00:00",
    ) -> dict[str, Any]:
        """Package inputs, manifest, local bash script, and Slurm sbatch script into a self-contained bundle."""
        target_dir = validate_safe_path(out_dir, allow_dir=True)
        target_dir.mkdir(parents=True, exist_ok=True)
        inputs_dir = target_dir / "inputs"
        outputs_dir = target_dir / "outputs"
        inputs_dir.mkdir(exist_ok=True)
        outputs_dir.mkdir(exist_ok=True)

        copied_inputs: list[str] = []
        manifest_rows: list[str] = ["staged_name\toriginal_name"]
        for safe_src, rel_staged in plan_staged_input_names(input_files):
            staged_name = Path(rel_staged).name
            dst = inputs_dir / staged_name
            if safe_src.resolve() != dst.resolve():
                shutil.copy2(safe_src, dst)
            copied_inputs.append(rel_staged)
            manifest_rows.append(f"{staged_name}\t{safe_src.name}")

        (inputs_dir / "manifest.tsv").write_text("\n".join(manifest_rows) + "\n", encoding="utf-8", newline="\n")

        safe_job = sanitize_identifier(job_name, fallback="figdock_job", max_len=48)
        body = "\n".join(command_lines)

        local_sh = target_dir / "run_local.sh"
        local_sh.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
            'cd "${SCRIPT_DIR}"\n'
            "mkdir -p outputs\n"
            f"{body}\n"
            'echo "[FigDock] Completed remote bundle execution."\n',
            encoding="utf-8",
            newline="\n",
        )

        slurm_lines = [
            "#!/usr/bin/env bash",
            f"#SBATCH --job-name={safe_job}",
            f"#SBATCH --partition={self.slurm_partition}",
            f"#SBATCH --cpus-per-task={max(1, min(int(cpus), 128))}",
            f"#SBATCH --mem={max(4, min(int(mem_gb), 512))}G",
            f"#SBATCH --time={walltime}",
            "#SBATCH --output=outputs/slurm-%j.out",
        ]
        if self.gpus > 0:
            slurm_lines.append(f"#SBATCH --gres=gpu:{self.gpus}")
        slurm_lines.extend(
            [
                "set -euo pipefail",
                "mkdir -p outputs",
                body,
                'echo "[FigDock] Slurm bundle finished cleanly."',
            ]
        )
        slurm_sh = target_dir / "run_slurm.sh"
        slurm_sh.write_text("\n".join(slurm_lines) + "\n", encoding="utf-8", newline="\n")

        manifest = {
            "schema": "figdock.remote_bundle.v1",
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "engine": engine_name,
            "job_name": safe_job,
            "backend_mode": "remote_bundle",
            "inputs": copied_inputs,
            "scripts": ["run_local.sh", "run_slurm.sh"],
            "outputs_dir": "outputs",
            "metadata": metadata or {},
        }
        manifest_path = target_dir / "bundle_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

        return {
            "mode": "remote_bundle",
            "bundle_dir": str(target_dir),
            "manifest_path": str(manifest_path),
            "slurm_script": str(slurm_sh),
            "local_script": str(local_sh),
            "inputs": copied_inputs,
        }
