"""Cross-platform compatibility helpers (Windows non-ASCII RDKit C++ path handling & safe SDF I/O)."""

from __future__ import annotations

import ctypes
import shutil
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path

from rdkit import Chem

_RDKIT_PATCHED = False


def _windows_short_path(path: Path) -> str | None:
    if sys.platform != "win32":
        return None
    try:
        buf = ctypes.create_unicode_buffer(1024)
        res = ctypes.windll.kernel32.GetShortPathNameW(str(path), buf, 1024)
        if res > 0 and buf.value and buf.value.isascii():
            return buf.value
    except Exception:
        pass
    return None


def _ascii_temp_root() -> Path | None:
    for cand in (Path(tempfile.gettempdir()), Path.home() / ".figdock" / "tmp"):
        if str(cand).isascii():
            cand.mkdir(parents=True, exist_ok=True)
            return cand
    return None


def ensure_rdkit_ascii_data_dir() -> str:
    """Ensure RDKit's C++ `RDConfig.RDDataDir` points to an ASCII-safe path on Windows before importing PoseBusters."""
    global _RDKIT_PATCHED
    from rdkit import RDConfig

    if _RDKIT_PATCHED:
        return str(RDConfig.RDDataDir)

    cur = Path(RDConfig.RDDataDir)
    if str(cur).isascii():
        _RDKIT_PATCHED = True
        return str(cur)

    short = _windows_short_path(cur)
    if short:
        RDConfig.RDDataDir = short
        _RDKIT_PATCHED = True
        return short

    candidates = [
        Path.home() / ".figdock" / "rdkit_data",
        Path(tempfile.gettempdir()) / "figdock_rdkit_data",
    ]
    for target in candidates:
        if not str(target).isascii():
            continue
        try:
            target.mkdir(parents=True, exist_ok=True)
            # Copy all .fdef and small data definition files so every RDKit feature factory works
            for src in cur.glob("*"):
                if src.is_file() and src.stat().st_size <= 5 * 1024 * 1024:
                    dst = target / src.name
                    if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                        shutil.copy2(src, dst)
            RDConfig.RDDataDir = str(target)
            _RDKIT_PATCHED = True
            return str(target)
        except Exception:
            continue

    _RDKIT_PATCHED = True
    return str(cur)


def ascii_safe_path_for_cpp(path: Path) -> Path:
    """Return an ASCII path (Windows 8.3 short path when available) for C++ readers."""
    if str(path).isascii() or sys.platform != "win32":
        return path
    short = _windows_short_path(path)
    if short:
        return Path(short)
    return path


def safe_write_sdf(mols: Iterable[Chem.Mol], target_path: str | Path) -> Path:
    """Write RDKit molecule(s) to SDF safely even when `target_path` contains non-ASCII characters on Windows."""
    dst = Path(target_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    mol_list = [m for m in mols if m is not None]

    if sys.platform != "win32" or str(dst).isascii():
        writer = Chem.SDWriter(str(dst))
        for m in mol_list:
            writer.write(m)
        writer.close()
        return dst

    tmp_root = _ascii_temp_root()
    with tempfile.TemporaryDirectory(prefix="figdock_sdf_", dir=str(tmp_root) if tmp_root else None) as td:
        tmp_sdf = Path(td) / "out.sdf"
        writer = Chem.SDWriter(str(tmp_sdf))
        for m in mol_list:
            writer.write(m)
        writer.close()
        shutil.copy2(tmp_sdf, dst)
    return dst


def safe_read_sdf(
    sdf_path: str | Path,
    *,
    remove_hs: bool = False,
    sanitize: bool = True,
) -> list[Chem.Mol | None]:
    """Read all records from an SDF file safely even when `sdf_path` contains non-ASCII characters on Windows."""
    src = Path(sdf_path)
    if sys.platform != "win32" or str(src).isascii():
        suppl = Chem.SDMolSupplier(str(src), removeHs=remove_hs, sanitize=sanitize)
        return list(suppl)

    short = _windows_short_path(src)
    if short and short.isascii():
        suppl = Chem.SDMolSupplier(short, removeHs=remove_hs, sanitize=sanitize)
        return list(suppl)

    tmp_root = _ascii_temp_root()
    with tempfile.TemporaryDirectory(prefix="figdock_rsdf_", dir=str(tmp_root) if tmp_root else None) as td:
        tmp_sdf = Path(td) / "in.sdf"
        shutil.copy2(src, tmp_sdf)
        suppl = Chem.SDMolSupplier(str(tmp_sdf), removeHs=remove_hs, sanitize=sanitize)
        return list(suppl)


def safe_read_pdb_mol(
    pdb_path: str | Path,
    *,
    remove_hs: bool = True,
    sanitize: bool = True,
    proximity_bonding: bool = True,
) -> Chem.Mol | None:
    """Read an RDKit Mol from PDB safely on Windows even when `pdb_path` has non-ASCII characters."""
    safe_p = ascii_safe_path_for_cpp(Path(pdb_path))
    if sys.platform != "win32" or str(safe_p).isascii():
        return Chem.MolFromPDBFile(str(safe_p), removeHs=remove_hs, sanitize=sanitize, proximityBonding=proximity_bonding)
    txt = Path(pdb_path).read_text(encoding="utf-8", errors="replace")
    return Chem.MolFromPDBBlock(txt, removeHs=remove_hs, sanitize=sanitize, proximityBonding=proximity_bonding)


def safe_read_mol2_mol(
    mol2_path: str | Path,
    *,
    remove_hs: bool = False,
    sanitize: bool = True,
) -> Chem.Mol | None:
    """Read an RDKit Mol from MOL2 safely on Windows even when `mol2_path` has non-ASCII characters."""
    safe_p = ascii_safe_path_for_cpp(Path(mol2_path))
    if sys.platform != "win32" or str(safe_p).isascii():
        return Chem.MolFromMol2File(str(safe_p), sanitize=sanitize, removeHs=remove_hs)
    txt = Path(mol2_path).read_text(encoding="utf-8", errors="replace")
    return Chem.MolFromMol2Block(txt, sanitize=sanitize, removeHs=remove_hs)
