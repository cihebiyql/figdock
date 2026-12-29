"""Heterogeneous ComputeBackend router (`local_cpu`, `local_gpu`, `wsl_gpu`, `remote_bundle`).

Features:
  - Honestly probes local CPU cores, NVIDIA GPU (`nvidia-smi`), and WSL2 Linux availability.
  - Builds reproducible, self-contained SSH/Slurm offline bundles with explicit GPU profiles
    (`rtx3080` 10 GB / `rtx4090` 24 GB / `a100` 80 GB / `cpu`), CUDA VRAM guardrails, executable
    `.sh` bits, SHA-256 input checksums (`checksums.sha256`), and deterministic sanitized staging.
  - Provides `verify_and_collect_remote_bundle()` to validate downloaded remote outputs & checksums
    strictly inside `outputs/` before ingesting poses back into FigDock.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import stat
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from figdock.security import resolve_executable, run_safe_subprocess, sanitize_identifier, validate_safe_path

BackendMode = Literal["local_cpu", "local_gpu", "wsl_gpu", "remote_bundle"]
GpuProfile = Literal["cpu", "rtx3080", "rtx4090", "a100", "auto"]

GPU_PROFILES: dict[str, dict[str, Any]] = {
    "cpu": {
        "label": "CPU-Only Node",
        "gpus": 0,
        "vram_gb": 0,
        "mem_gb": 16,
        "cpus": 8,
        "env_exports": ["export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}"],
        "notes": "Suitable for AutoDock Vina CPU batch screening.",
    },
    "rtx3080": {
        "label": "Single NVIDIA RTX 3080 (10 GB VRAM)",
        "gpus": 1,
        "vram_gb": 10,
        "mem_gb": 24,
        "cpus": 8,
        "env_exports": [
            'export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"',
            'export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,max_split_size_mb:128"',
            "export OMP_NUM_THREADS=4",
        ],
        "notes": "Single 10 GB card profile: uses conservative allocator split size to prevent OOM on Uni-Dock / medium Boltz-2 complexes.",
    },
    "rtx4090": {
        "label": "Single NVIDIA RTX 4090 (24 GB VRAM)",
        "gpus": 1,
        "vram_gb": 24,
        "mem_gb": 32,
        "cpus": 8,
        "env_exports": [
            'export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"',
            'export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"',
            "export OMP_NUM_THREADS=8",
        ],
        "notes": "Recommended single-GPU workstation/cloud profile for Boltz-2, Chai-1, Uni-Dock, and OpenFE.",
    },
    "a100": {
        "label": "Single NVIDIA A100/H100 (80 GB VRAM)",
        "gpus": 1,
        "vram_gb": 80,
        "mem_gb": 64,
        "cpus": 16,
        "env_exports": [
            'export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"',
            'export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"',
            "export OMP_NUM_THREADS=16",
        ],
        "notes": "High-VRAM cluster profile for large multimer co-folding and high-throughput GPU virtual screening.",
    },
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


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


def _set_executable_bit(path: Path) -> None:
    try:
        cur_mode = path.stat().st_mode
        path.chmod(cur_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except Exception:
        pass


class ComputeBackend:
    """Unified compute target abstraction supporting single-GPU 3080/4090/A100 & Slurm remote bundles."""

    def __init__(
        self,
        mode: BackendMode = "local_cpu",
        slurm_partition: str = "gpu",
        gpus: int = 1,
        gpu_profile: GpuProfile = "auto",
    ) -> None:
        self.mode: BackendMode = mode
        self.slurm_partition = sanitize_identifier(slurm_partition, fallback="gpu", max_len=40)
        resolved_prof = ("cpu" if gpus == 0 else "rtx4090") if gpu_profile == "auto" else gpu_profile
        self.gpu_profile: str = resolved_prof if resolved_prof in GPU_PROFILES else "rtx4090"
        prof_cfg = GPU_PROFILES[self.gpu_profile]
        self.gpus = max(0, min(int(prof_cfg["gpus"] if gpu_profile != "auto" else gpus), 8))

    def build_remote_bundle(
        self,
        *,
        out_dir: Path,
        engine_name: str,
        job_name: str,
        input_files: list[Path],
        command_lines: list[str],
        metadata: dict[str, Any] | None = None,
        cpus: int | None = None,
        mem_gb: int | None = None,
        walltime: str = "04:00:00",
    ) -> dict[str, Any]:
        """Package inputs, SHA-256 checksums, manifest & executable single-GPU/Slurm scripts into a verified bundle."""
        target_dir = validate_safe_path(out_dir, allow_dir=True)
        target_dir.mkdir(parents=True, exist_ok=True)
        inputs_dir = target_dir / "inputs"
        outputs_dir = target_dir / "outputs"
        inputs_dir.mkdir(exist_ok=True)
        outputs_dir.mkdir(exist_ok=True)

        prof_cfg = GPU_PROFILES[self.gpu_profile]
        eff_cpus = max(1, min(int(cpus if cpus is not None else prof_cfg["cpus"]), 128))
        eff_mem = max(4, min(int(mem_gb if mem_gb is not None else prof_cfg["mem_gb"]), 512))

        copied_inputs: list[str] = []
        manifest_rows: list[str] = ["staged_name\toriginal_name\tsha256"]
        checksum_lines: list[str] = []
        input_hashes: dict[str, str] = {}

        for safe_src, rel_staged in plan_staged_input_names(input_files):
            staged_name = Path(rel_staged).name
            dst = inputs_dir / staged_name
            if safe_src.resolve() != dst.resolve():
                shutil.copy2(safe_src, dst)
            digest = _sha256_file(dst)
            copied_inputs.append(rel_staged)
            input_hashes[rel_staged] = digest
            manifest_rows.append(f"{staged_name}\t{safe_src.name}\t{digest}")
            checksum_lines.append(f"{digest}  {rel_staged}")

        (inputs_dir / "manifest.tsv").write_text("\n".join(manifest_rows) + "\n", encoding="utf-8", newline="\n")
        checksum_path = target_dir / "checksums.sha256"
        checksum_path.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8", newline="\n")

        safe_job = sanitize_identifier(job_name, fallback="figdock_job", max_len=48)
        env_block = "\n".join(prof_cfg["env_exports"])
        gpu_preflight = (
            'if command -v nvidia-smi >/dev/null 2>&1; then\n'
            '  echo "[FigDock] Active GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1)"\n'
            "fi\n"
            if self.gpus > 0
            else ""
        )
        checksum_verify_block = (
            'if command -v sha256sum >/dev/null 2>&1; then\n'
            '  sha256sum -c checksums.sha256\n'
            "fi\n"
        )
        output_seal_block = (
            'if command -v sha256sum >/dev/null 2>&1; then\n'
            '  [ ! -L outputs/outputs.sha256 ] || { echo "Refusing symlink outputs/outputs.sha256" >&2; exit 1; }\n'
            '  _seal_tmp="$(mktemp outputs/.outputs.sha256.XXXXXX)"\n'
            '  find outputs -type f ! -name "outputs.sha256" ! -name ".outputs.sha256.*" -print0 | sort -z | xargs -0 -r sha256sum > "${_seal_tmp}"\n'
            '  mv -f "${_seal_tmp}" outputs/outputs.sha256\n'
            "fi\n"
        )
        body = "\n".join(command_lines)

        local_sh = target_dir / "run_local.sh"
        local_sh.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            f"# FigDock Remote Bundle ({prof_cfg['label']})\n"
            'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
            'cd "${SCRIPT_DIR}"\n'
            "mkdir -p outputs\n"
            f"{env_block}\n"
            f"{gpu_preflight}"
            f"{checksum_verify_block}"
            f"{body}\n"
            f"{output_seal_block}"
            'echo "[FigDock] Completed remote bundle execution."\n',
            encoding="utf-8",
            newline="\n",
        )
        _set_executable_bit(local_sh)

        slurm_lines = [
            "#!/usr/bin/env bash",
            f"#SBATCH --job-name={safe_job}",
            f"#SBATCH --partition={self.slurm_partition}",
            f"#SBATCH --cpus-per-task={eff_cpus}",
            f"#SBATCH --mem={eff_mem}G",
            f"#SBATCH --time={walltime}",
            "#SBATCH --output=slurm-%j.out",
        ]
        if self.gpus > 0:
            slurm_lines.append(f"#SBATCH --gres=gpu:{self.gpus}")
        slurm_lines.extend(
            [
                "set -euo pipefail",
                f"# Target GPU profile: {prof_cfg['label']} ({prof_cfg['notes']})",
                "# Submit from inside the bundle directory: cd <bundle_dir> && sbatch run_slurm.sh",
                'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
                'if [ -f "${SCRIPT_DIR}/bundle_manifest.json" ]; then',
                '  cd "${SCRIPT_DIR}"',
                'elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/bundle_manifest.json" ]; then',
                '  cd "${SLURM_SUBMIT_DIR}"',
                "fi",
                "mkdir -p outputs",
                'exec > >(tee -a "slurm-${SLURM_JOB_ID:-local}.log") 2>&1',
                env_block,
                gpu_preflight.rstrip("\n"),
                checksum_verify_block.rstrip("\n"),
                body,
                output_seal_block.rstrip("\n"),
                'echo "[FigDock] Slurm bundle finished cleanly."',
            ]
        )
        slurm_sh = target_dir / "run_slurm.sh"
        slurm_sh.write_text("\n".join(ln for ln in slurm_lines if ln) + "\n", encoding="utf-8", newline="\n")
        _set_executable_bit(slurm_sh)

        manifest = {
            "schema": "figdock.remote_bundle.v2",
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "engine": engine_name,
            "job_name": safe_job,
            "backend_mode": "remote_bundle",
            "gpu_profile": self.gpu_profile,
            "gpu_profile_label": prof_cfg["label"],
            "gpus": self.gpus,
            "cpus": eff_cpus,
            "mem_gb": eff_mem,
            "inputs": copied_inputs,
            "input_sha256": input_hashes,
            "scripts": ["run_local.sh", "run_slurm.sh"],
            "checksums_file": "checksums.sha256",
            "outputs_dir": "outputs",
            "metadata": metadata or {},
        }
        manifest_path = target_dir / "bundle_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

        return {
            "mode": "remote_bundle",
            "gpu_profile": self.gpu_profile,
            "gpu_profile_label": prof_cfg["label"],
            "bundle_dir": str(target_dir),
            "manifest_path": str(manifest_path),
            "checksums_path": str(checksum_path),
            "slurm_script": str(slurm_sh),
            "local_script": str(local_sh),
            "inputs": copied_inputs,
        }


def _strict_child_path(parent: Path, raw_child: str | Path, *, allow_equal: bool = False) -> Path:
    """Strictly confine a path inside `parent`, ignoring `FIGDOCK_ALLOWED_ROOTS` and rejecting symlinks at EVERY segment."""
    parent_res = parent.resolve()
    raw_p = Path(raw_child)
    if raw_p.is_absolute():
        cand = raw_p
    else:
        cand = parent_res / raw_p
    # Check symlink on every segment from parent down to candidate (no-follow!)
    try:
        rel_parts = Path(os.path.normpath(str(cand))).relative_to(parent_res).parts
    except Exception as exc:
        raise PermissionError(f"Path `{raw_child}` escapes strict bundle boundary `{parent_res.name}`.") from exc
    if ".." in rel_parts:
        raise PermissionError(f"Path traversal forbidden inside bundle: `{raw_child}`.")
    cur = parent_res
    for part in rel_parts:
        cur = cur / part
        if cur.is_symlink():
            raise PermissionError(f"Symlink forbidden inside remote bundle: `{cur.name}`.")
    resolved = cand.resolve()
    if not resolved.is_relative_to(parent_res):
        raise PermissionError(f"Resolved path `{raw_child}` escapes bundle boundary `{parent_res.name}`.")
    if not allow_equal and resolved == parent_res:
        raise PermissionError(f"Target path `{raw_child}` must be a strict child inside `{parent_res.name}`.")
    return resolved


def _resolve_outputs_dir_strict(root: Path, raw_outputs_dir: str) -> Path:
    """Resolve `outputs_dir` strictly as a dedicated real child directory inside `root` (never `.`, `..`, or `inputs`)."""
    out_dir = _strict_child_path(root, raw_outputs_dir or "outputs", allow_equal=False)
    inputs_dir = (root / "inputs").resolve()
    if out_dir == inputs_dir or out_dir.is_relative_to(inputs_dir):
        raise PermissionError("`outputs_dir` cannot point to or inside `inputs/`.")
    return out_dir


def seal_remote_bundle_outputs(bundle_dir: str | Path) -> dict[str, Any]:
    """Generate a deterministic SHA-256 integrity checksum file (`outputs/outputs.sha256`) covering every regular file in `outputs/`.

    Note: SHA-256 checksums verify accidental corruption and out-of-band file modifications; for adversarial
    authenticity against an attacker with write access to the entire bundle, combine with signed/authenticated transport.
    """
    root = validate_safe_path(bundle_dir, must_exist=True, allow_dir=True)
    if root.is_symlink():
        raise PermissionError("Refusing to seal a symlinked bundle directory.")
    manifest_p = _strict_child_path(root, "bundle_manifest.json")
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Missing regular bundle_manifest.json in {root.name}")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    outputs_dir = _resolve_outputs_dir_strict(root, str(manifest.get("outputs_dir") or "outputs"))
    if not outputs_dir.is_dir():
        raise FileNotFoundError(f"Missing outputs directory in {root.name}")

    lines: list[str] = []
    sealed_files: list[str] = []
    for f in sorted(outputs_dir.rglob("*")):
        if f.name == "outputs.sha256" or f.name.startswith(".outputs.sha256."):
            continue
        if f.is_symlink():
            raise PermissionError(f"Refusing to seal symlink inside outputs/: {f.name}")
        if not f.is_file():
            continue
        safe_f = _strict_child_path(outputs_dir, f.relative_to(outputs_dir))
        if safe_f.stat().st_size == 0:
            raise ValueError(f"Refusing to seal empty output file: {safe_f.relative_to(root).as_posix()}")
        rel_posix = safe_f.relative_to(root).as_posix()
        lines.append(f"{_sha256_file(safe_f)}  {rel_posix}")
        sealed_files.append(rel_posix)

    if not lines:
        raise ValueError(f"No output files found under {outputs_dir.name}/ to seal.")

    seal_path = outputs_dir / "outputs.sha256"
    if seal_path.is_symlink():
        raise PermissionError("Refusing to write outputs.sha256 through a symlink.")
    # Atomic temp-file write + replace (no-follow safe)
    tmp_seal = outputs_dir / f".outputs.sha256.{os.getpid()}.tmp"
    if tmp_seal.is_symlink():
        raise PermissionError("Refusing to write temp seal through a symlink.")
    tmp_seal.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp_seal, seal_path)
    return {
        "seal_path": str(seal_path),
        "integrity_mode": "sha256_checksum_integrity",
        "sealed_count": len(sealed_files),
        "sealed_files": sealed_files,
    }


_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def verify_and_collect_remote_bundle(
    bundle_dir: str | Path,
    *,
    require_output_seal: bool = False,
) -> dict[str, Any]:
    """Verify SHA-256 checksum integrity of bundle inputs and outputs strictly inside `outputs_dir` (rejecting symlinks & unsealed files).

    Integrity scope: verifies SHA-256 checksum consistency against `bundle_manifest.json` and `outputs/outputs.sha256`
    (detects transfer corruption and out-of-band file modifications; not an authenticated cryptographic signature).
    """
    root = validate_safe_path(bundle_dir, must_exist=True, allow_dir=True)
    if root.is_symlink():
        raise PermissionError("Refusing to verify a symlinked remote bundle directory.")
    manifest_p = _strict_child_path(root, "bundle_manifest.json")
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Missing regular bundle_manifest.json in {root.name}")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    if str(manifest.get("schema") or "") != "figdock.remote_bundle.v2":
        raise ValueError(
            f"Unsupported or missing bundle schema `{manifest.get('schema')}`; expected `figdock.remote_bundle.v2`."
        )
    input_sha_map = manifest.get("input_sha256")
    if not isinstance(input_sha_map, dict) or not input_sha_map:
        raise ValueError("Bundle manifest is missing a non-empty `input_sha256` map; refusing vacuous verification.")

    # 1. Verify all staged inputs strictly inside `root` (ignoring FIGDOCK_ALLOWED_ROOTS, rejecting symlinks!)
    input_mismatches: list[dict[str, str]] = []
    for rel_inp, expected_sha in input_sha_map.items():
        try:
            fp = _strict_child_path(root, str(rel_inp))
        except Exception as exc:
            input_mismatches.append({"file": str(rel_inp), "reason": f"unsafe_path: {exc}"})
            continue
        if not fp.is_file():
            input_mismatches.append({"file": str(rel_inp), "reason": "missing_or_not_regular_file"})
            continue
        if _sha256_file(fp).lower() != str(expected_sha).lower():
            input_mismatches.append({"file": str(rel_inp), "reason": "sha256_mismatch"})

    # 2. Strictly validate outputs_dir as a dedicated child directory (never `.`, `..`, `inputs/`, or symlink!)
    output_mismatches: list[dict[str, str]] = []
    try:
        outputs_dir = _resolve_outputs_dir_strict(root, str(manifest.get("outputs_dir") or "outputs"))
    except Exception as exc:
        return {
            "ok": False,
            "engine": manifest.get("engine"),
            "gpu_profile": manifest.get("gpu_profile"),
            "bundle_dir": str(root),
            "outputs_dir": "",
            "integrity_mode": "sha256_checksum_integrity",
            "require_output_seal": bool(require_output_seal),
            "inputs_verified": len(manifest.get("input_sha256") or {}) - len(input_mismatches),
            "output_seal_verified": False,
            "input_mismatches": input_mismatches,
            "output_mismatches": [{"file": str(manifest.get("outputs_dir") or "outputs"), "reason": f"unsafe_outputs_dir: {exc}"}],
            "collected_count": 0,
            "collected_files": [],
            "metadata": manifest.get("metadata") or {},
        }

    out_seal = outputs_dir / "outputs.sha256"
    output_seal_verified = False
    sealed_rel_paths: set[str] = set()
    seal_present = out_seal.exists() or out_seal.is_symlink()

    if seal_present:
        if out_seal.is_symlink() or not out_seal.is_file():
            output_mismatches.append({"file": "outputs/outputs.sha256", "reason": "symlink_or_non_regular_seal"})
        else:
            raw_seal_lines = [ln.strip() for ln in out_seal.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            if not raw_seal_lines:
                output_mismatches.append({"file": "outputs/outputs.sha256", "reason": "empty_output_seal"})
            for ln in raw_seal_lines:
                parts = ln.split(None, 1)
                if len(parts) != 2 or not _SHA256_HEX_RE.match(parts[0].strip()):
                    output_mismatches.append({"file": "outputs/outputs.sha256", "reason": f"malformed_seal_entry: {ln[:80]}"})
                    continue
                exp_hash = parts[0].strip().lower()
                rel_out = parts[1].strip().lstrip("*").replace("\\", "/")
                try:
                    # Strictly confine sealed entry inside `outputs_dir` (ignoring FIGDOCK_ALLOWED_ROOTS & rejecting symlinks!)
                    cand_root = _strict_child_path(root, rel_out)
                    if not cand_root.is_relative_to(outputs_dir) or cand_root == outputs_dir:
                        raise PermissionError("Sealed path escapes outputs_dir.")
                    cand = _strict_child_path(outputs_dir, cand_root.relative_to(outputs_dir))
                except Exception as exc:
                    output_mismatches.append({"file": rel_out, "reason": f"unsafe_seal_path: {exc}"})
                    continue
                canon_rel = cand.relative_to(root).as_posix()
                sealed_rel_paths.add(canon_rel)
                if not cand.is_file():
                    output_mismatches.append({"file": canon_rel, "reason": "missing_or_not_regular_file"})
                else:
                    try:
                        actual_h = _sha256_file(cand).lower()
                    except OSError as exc:
                        output_mismatches.append({"file": canon_rel, "reason": f"read_error: {exc}"})
                    else:
                        if actual_h != exp_hash:
                            output_mismatches.append({"file": canon_rel, "reason": "sha256_mismatch"})
    elif require_output_seal:
        output_mismatches.append({"file": "outputs/outputs.sha256", "reason": "missing_output_seal"})

    collected_files: list[dict[str, Any]] = []
    if outputs_dir.is_dir():
        for f in sorted(outputs_dir.rglob("*")):
            if f.name == "outputs.sha256" or f.name.startswith(".outputs.sha256."):
                continue
            if f.is_symlink():
                output_mismatches.append({"file": f.name, "reason": "symlink_inside_outputs"})
                continue
            if not f.is_file():
                continue
            try:
                safe_f = _strict_child_path(outputs_dir, f.relative_to(outputs_dir))
                rel_posix = safe_f.relative_to(root).as_posix()
                sz = safe_f.stat().st_size
                if sz == 0:
                    output_mismatches.append({"file": rel_posix, "reason": "empty_file"})
                    continue
                if (seal_present or require_output_seal) and rel_posix not in sealed_rel_paths:
                    output_mismatches.append({"file": rel_posix, "reason": "unsealed_output_file"})
                    continue
                collected_files.append(
                    {
                        "rel_path": rel_posix,
                        "size_bytes": sz,
                        "sha256": _sha256_file(safe_f),
                    }
                )
            except Exception as exc:
                output_mismatches.append({"file": str(f.name), "reason": f"unsafe_output_file: {exc}"})

    if seal_present and len(sealed_rel_paths) > 0 and len(output_mismatches) == 0:
        output_seal_verified = True

    ok = (
        len(input_mismatches) == 0
        and len(output_mismatches) == 0
        and len(collected_files) > 0
        and (not require_output_seal or output_seal_verified)
    )
    return {
        "ok": ok,
        "engine": manifest.get("engine"),
        "gpu_profile": manifest.get("gpu_profile"),
        "bundle_dir": str(root),
        "outputs_dir": str(outputs_dir),
        "integrity_mode": "sha256_checksum_integrity" if output_seal_verified else "unsealed_inputs_only",
        "unsealed": not output_seal_verified,
        "require_output_seal": bool(require_output_seal),
        "inputs_verified": len(manifest.get("input_sha256") or {}) - len(input_mismatches),
        "output_seal_verified": output_seal_verified,
        "input_mismatches": input_mismatches,
        "output_mismatches": output_mismatches,
        "collected_count": len(collected_files),
        "collected_files": collected_files,
        "metadata": manifest.get("metadata") or {},
    }
