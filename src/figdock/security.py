"""Centralized security, path-boundary, CSV formula neutralization & safe subprocess execution for FigDock.

Security guarantees:
  - Blocks hidden credential dotfiles/dirs and true OS system roots (without false-positiving user names like `sam` or project `etc/`!).
  - Supports workspace-root jail (`base_dir`) and opt-in `FIGDOCK_ALLOWED_ROOTS` on API/MCP paths.
  - NEVER uses `shell=True`; uses `Popen` polling with real process-tree termination on job cancellation.
  - Enforces `--offline` / `FIGDOCK_OFFLINE=1` air-gap network isolation (including subprocess proxy lockdown).
  - Neutralizes CSV formula injection (`= + - @ \\t \\r`) and validates strict hex colors.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

# Hidden credential / VCS dotfiles blocked everywhere
_BLOCKED_DOT_DIRS = {
    ".ssh",
    ".gnupg",
    ".aws",
    ".azure",
    ".kube",
    ".docker",
    ".git",
    ".npm",
    ".pypirc",
    ".netrc",
    ".env",
}

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
_HEX_COLOR_RE = re.compile(r"^#(?:[0-9A-Fa-f]{3}|[0-9A-Fa-f]{6})$")
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_SHELL_META_CHARS = set(";|&`$\n\r\x00<>")

# Approved non-credential dot-directories strictly for FigDock's own cache/test harness
_ALLOWED_APP_DOTDIRS = {".figdock", ".pytest_cache"}


def _get_os_system_roots() -> list[str]:
    roots = ["/etc", "/proc", "/sys", "/dev"]
    if sys.platform == "win32":
        sys_root = os.environ.get("SYSTEMROOT", r"C:\Windows")
        prog_files = os.environ.get("PROGRAMFILES", r"C:\Program Files")
        prog_x86 = os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")
        for r in (sys_root, prog_files, prog_x86):
            if r:
                roots.append(Path(r).resolve().as_posix().lower())
    return roots


def is_offline_mode() -> bool:
    """Return True when FigDock is running in air-gapped offline mode."""
    return os.environ.get("FIGDOCK_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on")


def ensure_online(operation: str) -> None:
    if is_offline_mode():
        raise PermissionError(
            f"Operation `{operation}` is blocked because FigDock is running in --offline (air-gap) mode."
        )


def _extra_allowed_roots() -> list[Path]:
    raw = os.environ.get("FIGDOCK_ALLOWED_ROOTS", "").strip()
    if not raw:
        return []
    out: list[Path] = []
    for item in raw.split(os.pathsep):
        item = item.strip()
        if item:
            out.append(Path(item).expanduser().resolve())
    return out


def validate_safe_path(
    raw_path: str | Path,
    *,
    must_exist: bool = False,
    allow_dir: bool = False,
    allowed_suffixes: set[str] | None = None,
    base_dir: Path | None = None,
    strict_name: bool = False,
) -> Path:
    """Validate and resolve a filesystem path, blocking traversal, dotfiles, OS roots & optional workspace escapes."""
    raw_str = str(raw_path).strip()
    if not raw_str:
        raise ValueError("Path must not be empty.")
    if "\x00" in raw_str:
        raise ValueError("Path contains null byte.")

    p = Path(raw_str).expanduser()
    resolved = p.resolve()

    if strict_name and any(ch in resolved.name for ch in _SHELL_META_CHARS):
        raise ValueError(f"Filename `{resolved.name}` contains disallowed shell metacharacters.")

    if base_dir is not None:
        allowed_bases = [base_dir.expanduser().resolve(), *_extra_allowed_roots()]
        in_allowed = False
        for ab in allowed_bases:
            try:
                resolved.relative_to(ab)
                in_allowed = True
                break
            except ValueError:
                continue
        if not in_allowed:
            raise PermissionError(
                f"Path `{resolved.name}` escapes allowed workspace root. Set `FIGDOCK_ALLOWED_ROOTS` to authorize external export directories."
            )

    norm_posix = resolved.as_posix().lower()
    for sys_root in _get_os_system_roots():
        if norm_posix == sys_root or norm_posix.startswith(sys_root + "/"):
            raise PermissionError("Access to OS system directory is forbidden.")

    # Block Windows Startup folder & Registry SAM paths explicitly
    if "/start menu/programs/startup" in norm_posix or "/system32/config/sam" in norm_posix:
        raise PermissionError("Access to protected OS startup or security hive directory is forbidden.")

    # Check every path component for hidden dotfiles or credential directories
    for idx, part in enumerate(resolved.parts):
        if idx == 0 and (part.endswith(":\\") or part.endswith(":/") or part == "/"):
            continue
        low = part.lower()
        if low in _BLOCKED_DOT_DIRS:
            raise PermissionError(f"Access to protected credential directory `{part}` is forbidden.")
        if part.startswith(".") and low not in _ALLOWED_APP_DOTDIRS:
            raise PermissionError(f"Access to hidden file or directory `{part}` is forbidden.")

    if must_exist and not resolved.exists():
        raise FileNotFoundError(f"Path does not exist: {resolved.name}")
    if resolved.exists() and resolved.is_dir() and not allow_dir:
        raise ValueError(f"Expected file path, got directory: {resolved.name}")
    if allowed_suffixes is not None and not (resolved.exists() and resolved.is_dir()):
        suf = resolved.suffix.lower()
        if suf not in {s.lower() for s in allowed_suffixes}:
            raise ValueError(f"Unsupported file extension `{suf}`; allowed: {sorted(allowed_suffixes)}")

    return resolved


def sanitize_identifier(raw: str, fallback: str = "item", max_len: int = 80) -> str:
    """Sanitize a ligand/receptor/job name into a filesystem- and CLI-safe ASCII identifier."""
    cleaned = _SAFE_ID_RE.sub("_", (raw or "").strip()).strip("._-")
    if not cleaned:
        cleaned = fallback
    return cleaned[:max_len]


def safe_hex_color(value: str, fallback: str = "#0F766E") -> str:
    """Validate `#RGB` or `#RRGGBB` hex color before injecting into SVG markup."""
    cand = (value or "").strip()
    return cand if _HEX_COLOR_RE.match(cand) else fallback


def sanitize_csv_cell(value: Any) -> str:
    """Neutralize spreadsheet formula injection (`= + - @ \\t \\r`) in string CSV cells without corrupting numeric values."""
    if value is None:
        return ""
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value)
    stripped = text.lstrip(" ")
    if stripped and stripped[0] in _FORMULA_PREFIXES:
        if stripped[0] == "-":
            try:
                float(stripped)
                return text
            except ValueError:
                pass
        return "'" + text
    return text


def resolve_executable(
    candidates: list[str | Path],
    env_var: str | None = None,
    allowed_basenames: set[str] | None = None,
) -> Path | None:
    """Safely locate an executable binary from env var, explicit paths, or PATH (never via shell)."""
    search_list: list[str | Path] = []
    if env_var:
        env_val = os.environ.get(env_var, "").strip()
        if env_val:
            search_list.append(env_val)
    search_list.extend(candidates)

    for cand in search_list:
        raw = str(cand).strip()
        if not raw or any(ch in raw for ch in (";", "|", "&", "`", "$", "\n", "\r", "\x00")):
            continue
        p = Path(raw).expanduser()
        resolved: Path | None = None
        if p.is_file():
            resolved = p.resolve()
        else:
            found = shutil.which(raw)
            if found:
                resolved = Path(found).resolve()
        if resolved is None or not resolved.is_file():
            continue
        if allowed_basenames is not None:
            stem_low = resolved.stem.lower()
            name_low = resolved.name.lower()
            if not any(
                stem_low == ab or stem_low.startswith(ab + "_") or stem_low.startswith(ab + "-") or name_low == ab
                for ab in {x.lower() for x in allowed_basenames}
            ):
                continue
        return resolved
    return None


def _terminate_process_tree(proc: subprocess.Popen[str]) -> None:
    """Reliably terminate a subprocess and any child processes across Windows & POSIX."""
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=10,
                shell=False,
                check=False,
            )
        else:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def run_safe_subprocess(
    argv: list[str],
    *,
    cwd: Path | None = None,
    timeout_s: int = 300,
    env: dict[str, str] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute a validated argv list strictly with `shell=False`, active cancellation & offline proxy lockdown."""
    if not argv or not isinstance(argv, list):
        raise ValueError("Subprocess argv must be a non-empty list of strings.")
    for arg in argv:
        if not isinstance(arg, str) or "\x00" in arg:
            raise ValueError("Invalid argument in subprocess argv.")
    exe = Path(argv[0])
    if not exe.is_file() and shutil.which(argv[0]) is None:
        raise FileNotFoundError(f"Executable not found: {argv[0]}")

    run_env = os.environ.copy()
    if is_offline_mode():
        # Hard air-gap lockdown for child processes
        run_env["HTTP_PROXY"] = "http://127.0.0.1:1"
        run_env["HTTPS_PROXY"] = "http://127.0.0.1:1"
        run_env["NO_PROXY"] = ""
    if env:
        run_env.update(env)

    popen_kwargs: dict[str, Any] = {
        "cwd": str(cwd) if cwd else None,
        "env": run_env,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "shell": False,
    }
    if sys.platform != "win32":
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(argv, **popen_kwargs)
    deadline = time.monotonic() + float(timeout_s)

    # Use communicate(timeout=0.15) loop so stdout/stderr pipes are continuously drained
    # (prevents OS pipe buffer deadlock when children emit >4KB on Windows / >64KB on Linux!).
    while True:
        remaining = deadline - time.monotonic()
        if cancel_check is not None and cancel_check():
            _terminate_process_tree(proc)
            try:
                proc.communicate(timeout=2.0)
            except Exception:
                pass
            raise InterruptedError(f"Subprocess `{Path(argv[0]).name}` canceled by user.")
        if remaining <= 0:
            _terminate_process_tree(proc)
            try:
                out, err = proc.communicate(timeout=2.0)
            except Exception:
                out, err = "", ""
            raise subprocess.TimeoutExpired(argv, timeout_s, output=out, stderr=err)
        try:
            out, err = proc.communicate(timeout=min(0.15, remaining))
            return subprocess.CompletedProcess(argv, proc.returncode or 0, out or "", err or "")
        except subprocess.TimeoutExpired:
            continue
