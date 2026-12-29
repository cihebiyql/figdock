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
import threading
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
    """Reliably terminate a subprocess and its entire process tree across Windows & POSIX."""
    try:
        if sys.platform == "win32":
            res = subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=10,
                shell=False,
                check=False,
            )
            if res.returncode != 0:
                proc.kill()
        else:
            pgid: int | None = None
            try:
                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, signal.SIGTERM)
            except Exception:
                proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                if pgid is not None:
                    try:
                        os.killpg(pgid, signal.SIGKILL)
                    except Exception:
                        proc.kill()
                else:
                    proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _drain_stream_bounded(stream: Any, chunks: list[str], max_bytes: int) -> None:
    """Drain a text pipe in bounded chunks so noisy CLIs neither deadlock nor OOM the server."""
    if stream is None:
        return
    captured = 0
    truncated = False
    try:
        while True:
            buf = stream.read(8192)
            if not buf:
                break
            if captured < max_bytes:
                keep = buf[: max_bytes - captured]
                chunks.append(keep)
                captured += len(keep)
            elif not truncated:
                chunks.append("\n[... output truncated at safety cap ...]\n")
                truncated = True
    except Exception:
        pass
    finally:
        try:
            stream.close()
        except Exception:
            pass


def run_safe_subprocess(
    argv: list[str],
    *,
    cwd: Path | None = None,
    timeout_s: int = 300,
    env: dict[str, str] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    max_output_bytes: int = 4 * 1024 * 1024,
) -> subprocess.CompletedProcess[str]:
    """Execute a validated argv list strictly with `shell=False`, bounded streaming pipes, active tree-cancel & offline lockdown."""
    if not argv or not isinstance(argv, list):
        raise ValueError("Subprocess argv must be a non-empty list of strings.")
    for arg in argv:
        if not isinstance(arg, str) or "\x00" in arg:
            raise ValueError("Invalid argument in subprocess argv.")
    exe = Path(argv[0])
    if not exe.is_file() and shutil.which(argv[0]) is None:
        raise FileNotFoundError(f"Executable not found: {argv[0]}")

    run_env = os.environ.copy()
    if env:
        run_env.update(env)
    # Enforce air-gap proxy lockdown AFTER caller env merge so caller env can NEVER bypass `--offline`!
    if is_offline_mode():
        run_env["HTTP_PROXY"] = "http://127.0.0.1:1"
        run_env["HTTPS_PROXY"] = "http://127.0.0.1:1"
        run_env["ALL_PROXY"] = "http://127.0.0.1:1"
        run_env["NO_PROXY"] = ""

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
    out_chunks: list[str] = []
    err_chunks: list[str] = []
    t_out = threading.Thread(target=_drain_stream_bounded, args=(proc.stdout, out_chunks, max_output_bytes), daemon=True)
    t_err = threading.Thread(target=_drain_stream_bounded, args=(proc.stderr, err_chunks, max_output_bytes), daemon=True)
    t_out.start()
    t_err.start()

    deadline = time.monotonic() + float(timeout_s)
    while True:
        rc = proc.poll()
        if rc is not None:
            t_out.join(timeout=2.0)
            t_err.join(timeout=2.0)
            return subprocess.CompletedProcess(argv, rc, "".join(out_chunks), "".join(err_chunks))
        if cancel_check is not None and cancel_check():
            _terminate_process_tree(proc)
            t_out.join(timeout=2.0)
            t_err.join(timeout=2.0)
            raise InterruptedError(f"Subprocess `{Path(argv[0]).name}` canceled by user.")
        if time.monotonic() > deadline:
            _terminate_process_tree(proc)
            t_out.join(timeout=2.0)
            t_err.join(timeout=2.0)
            raise subprocess.TimeoutExpired(argv, timeout_s, output="".join(out_chunks), stderr="".join(err_chunks))
        time.sleep(0.1)
