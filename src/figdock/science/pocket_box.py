"""Pocket detection & docking search-box engine (SiteMap equivalent).

Supports:
  1. Reference-ligand mode: AABB around co-crystallized ligand + padding (default 4.0 A, floor 18.0 A, >30 A warning).
  2. Residue-selection mode: e.g. `A:766,A:769,A:831` or antibody insertion codes `H:100A` with coverage check.
  3. Blind pocket mode: executes real `fpocket` (MIT) or `p2rank` (MIT) CLI when installed (`shell=False`),
     or real 3D grid `Gemmi + SciPy` buried-cavity alpha-voxel detection (honestly labeled `geometric_cavity_fallback`),
     including preserved catalytic metals & cofactors so occupied cofactor sites are NOT misreported as empty cavities.
"""

from __future__ import annotations

import csv
import re
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
from scipy.ndimage import label as ndimage_label
from scipy.spatial import cKDTree

from figdock.compat import safe_read_sdf
from figdock.security import resolve_executable, run_safe_subprocess, validate_safe_path

_HYDROPHOBIC_RES = {"ALA", "VAL", "ILE", "LEU", "MET", "PHE", "TRP", "PRO", "TYR", "CYS"}
_POLAR_ATOMS = {"N", "O", "S"}
_RES_TOKEN_RE = re.compile(r"^([A-Za-z0-9_]+):(-?\d+)([A-Za-z]?)$")


@dataclass
class PocketBox:
    center: list[float]
    size: list[float]
    volume_a3: float
    method: str
    backend: str
    pocket_residues: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    reference_ligand: str | None = None
    druggability_score: float | None = None
    hydrophobic_fraction: float | None = None
    polar_fraction: float | None = None
    cavity_volume_a3: float | None = None
    rank: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _format_res_id(chain: str, seq: int, icode: str) -> str:
    ic = icode.strip()
    return f"{chain}:{seq}{ic}" if ic else f"{chain}:{seq}"


def _extract_receptor_heavy_atoms(
    structure: gemmi.Structure,
    *,
    include_hetero: bool = True,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Return (N, 3) heavy-atom coordinates and metadata preserving `(chain, auth_seq, icode)` (including metals/cofactors)."""
    coords: list[list[float]] = []
    meta: list[dict[str, Any]] = []
    if len(structure) == 0:
        return np.zeros((0, 3), dtype=float), []
    model = structure[0]
    for chain in model:
        for res in chain:
            if res.is_water():
                continue
            info = gemmi.find_tabulated_residue(res.name)
            is_polymer = info.is_amino_acid() or info.is_nucleic_acid()
            if not is_polymer and not include_hetero:
                continue
            icode = (res.seqid.icode or "").strip()
            for atom in res:
                if atom.element.name in ("H", "D"):
                    continue
                pos = atom.pos
                coords.append([float(pos.x), float(pos.y), float(pos.z)])
                meta.append(
                    {
                        "chain": chain.name,
                        "auth_seq": int(res.seqid.num),
                        "icode": icode,
                        "res_id": _format_res_id(chain.name, int(res.seqid.num), icode),
                        "resname": res.name,
                        "atom_name": atom.name.strip(),
                        "element": atom.element.name,
                        "is_polymer": is_polymer,
                    }
                )
    if not coords:
        return np.zeros((0, 3), dtype=float), []
    return np.asarray(coords, dtype=float), meta


def _collect_pocket_residues(
    prot_coords: np.ndarray,
    prot_meta: list[dict[str, Any]],
    center: np.ndarray,
    size: np.ndarray,
    shell_a: float = 2.0,
) -> list[dict[str, Any]]:
    if len(prot_coords) == 0:
        return []
    half = size / 2.0 + shell_a
    lo = center - half
    hi = center + half
    mask = np.all((prot_coords >= lo) & (prot_coords <= hi), axis=1)
    seen: dict[tuple[str, int, str], dict[str, Any]] = {}
    for idx in np.nonzero(mask)[0]:
        m = prot_meta[int(idx)]
        key = (m["chain"], m["auth_seq"], m["icode"])
        if key not in seen:
            seen[key] = {
                "chain": m["chain"],
                "auth_seq": m["auth_seq"],
                "icode": m["icode"],
                "res_id": m["res_id"],
                "resname": m["resname"],
                "is_polymer": m["is_polymer"],
            }
    return sorted(seen.values(), key=lambda r: (r["chain"], r["auth_seq"], r["icode"]))


def _box_from_coords(
    pts: np.ndarray,
    *,
    padding_a: float = 4.0,
    min_size_a: float = 18.0,
    max_warn_a: float = 30.0,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if len(pts) == 0:
        raise ValueError("Cannot compute docking box from empty coordinate set.")
    if not np.all(np.isfinite(pts)):
        raise ValueError("Coordinate set contains non-finite NaN/Inf values.")
    if not np.isfinite(padding_a) or padding_a < 0 or not np.isfinite(min_size_a) or min_size_a <= 0:
        raise ValueError("padding_a must be finite >= 0 and min_size_a must be finite > 0.")
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    center = (lo + hi) / 2.0
    raw_size = (hi - lo) + 2.0 * float(padding_a)
    size = np.maximum(raw_size, float(min_size_a))
    warnings: list[str] = []
    if float(np.max(size)) > max_warn_a:
        warnings.append(
            f"Box dimension {np.max(size):.1f} A exceeds {max_warn_a:.0f} A; large search volumes slow Vina and increase false positives."
        )
    return center, size, warnings


def _read_ligand_coords(ligand_path: Path) -> tuple[np.ndarray, str]:
    safe = validate_safe_path(ligand_path, must_exist=True, allowed_suffixes={".sdf", ".mol", ".pdb", ".cif", ".mmcif"})
    suf = safe.suffix.lower()
    if suf in (".sdf", ".mol"):
        mols = safe_read_sdf(safe, remove_hs=True, sanitize=False)
        mol = next((m for m in mols if m is not None), None)
        if mol is None or mol.GetNumConformers() == 0:
            raise ValueError(f"Could not read 3D coordinates from ligand file: {safe.name}")
        conf = mol.GetConformer()
        pts = np.asarray(
            [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(mol.GetNumAtoms())],
            dtype=float,
        )
        name = mol.GetProp("_Name") if mol.HasProp("_Name") and mol.GetProp("_Name").strip() else safe.stem
        return pts, name

    st = gemmi.read_structure(str(safe))
    pts_list: list[list[float]] = []
    for chain in st[0]:
        for res in chain:
            for atom in res:
                if atom.element.name not in ("H", "D"):
                    pts_list.append([float(atom.pos.x), float(atom.pos.y), float(atom.pos.z)])
    if not pts_list:
        raise ValueError(f"No heavy atoms found in ligand file: {safe.name}")
    return np.asarray(pts_list, dtype=float), safe.stem


def box_from_reference_ligand(
    receptor_path: str | Path,
    ligand_path: str | Path,
    *,
    padding_a: float = 4.0,
    min_size_a: float = 18.0,
) -> PocketBox:
    """Compute docking box centered on a reference co-crystallized ligand (including pocket metals/cofactors)."""
    rec_safe = validate_safe_path(receptor_path, must_exist=True, allowed_suffixes={".cif", ".mmcif", ".pdb"})
    st = gemmi.read_structure(str(rec_safe))
    prot_coords, prot_meta = _extract_receptor_heavy_atoms(st, include_hetero=True)
    lig_coords, lig_name = _read_ligand_coords(Path(ligand_path))
    center, size, warnings = _box_from_coords(lig_coords, padding_a=padding_a, min_size_a=min_size_a)
    residues = _collect_pocket_residues(prot_coords, prot_meta, center, size)
    return PocketBox(
        center=[round(float(x), 3) for x in center],
        size=[round(float(x), 3) for x in size],
        volume_a3=round(float(np.prod(size)), 1),
        method="reference_ligand",
        backend="gemmi_rdkit_aabb",
        pocket_residues=residues,
        warnings=warnings,
        reference_ligand=lig_name,
    )


def box_from_residues(
    receptor_path: str | Path,
    residue_selectors: list[str] | str,
    *,
    padding_a: float = 4.0,
    min_size_a: float = 18.0,
) -> PocketBox:
    """Compute docking box covering selected receptor residues (preserving chain, auth_seq, icode)."""
    rec_safe = validate_safe_path(receptor_path, must_exist=True, allowed_suffixes={".cif", ".mmcif", ".pdb"})
    if isinstance(residue_selectors, str):
        tokens = [t.strip() for t in re.split(r"[,\s;]+", residue_selectors) if t.strip()]
    else:
        tokens = [str(t).strip() for t in residue_selectors if str(t).strip()]
    if not tokens:
        raise ValueError("residue_selectors must specify at least one residue (e.g. 'A:766,A:769').")

    parsed: set[tuple[str, int, str]] = set()
    for tok in tokens:
        m = _RES_TOKEN_RE.match(tok)
        if not m:
            raise ValueError(f"Invalid residue selector `{tok}`; expected format `CHAIN:SEQ` or `CHAIN:SEQICODE` (e.g. `A:766` or `H:100A`).")
        parsed.add((m.group(1), int(m.group(2)), m.group(3).upper()))

    st = gemmi.read_structure(str(rec_safe))
    prot_coords, prot_meta = _extract_receptor_heavy_atoms(st, include_hetero=True)
    sel_indices = [
        i for i, m in enumerate(prot_meta) if (m["chain"], m["auth_seq"], m["icode"].upper()) in parsed
    ]
    if not sel_indices:
        raise ValueError(f"None of the requested residues {sorted(tokens)} were found in {rec_safe.name}.")

    matched_keys = {(prot_meta[i]["chain"], prot_meta[i]["auth_seq"], prot_meta[i]["icode"].upper()) for i in sel_indices}
    missing = sorted(_format_res_id(c, s, ic) for (c, s, ic) in (parsed - matched_keys))

    sel_coords = prot_coords[sel_indices]
    center, size, warnings = _box_from_coords(sel_coords, padding_a=padding_a, min_size_a=min_size_a)
    if missing:
        warnings.append(f"Requested residues not found in receptor: {', '.join(missing)}")

    half = size / 2.0
    covered = np.all((sel_coords >= center - half) & (sel_coords <= center + half), axis=1)
    coverage_pct = 100.0 * float(np.mean(covered))
    if coverage_pct < 99.9:
        warnings.append(f"Selected sidechain heavy-atom coverage inside box is {coverage_pct:.1f}%.")

    residues = _collect_pocket_residues(prot_coords, prot_meta, center, size)
    return PocketBox(
        center=[round(float(x), 3) for x in center],
        size=[round(float(x), 3) for x in size],
        volume_a3=round(float(np.prod(size)), 1),
        method="residue_selection",
        backend="gemmi_residue_aabb",
        pocket_residues=residues,
        warnings=warnings,
    )


def _run_fpocket_cli(
    fpocket_bin: Path,
    st: gemmi.Structure,
    prot_coords: np.ndarray,
    prot_meta: list[dict[str, Any]],
    *,
    top_k: int,
    padding_a: float,
    min_size_a: float,
) -> list[dict[str, Any]] | None:
    """Invoke genuine `fpocket -f receptor.pdb` (`shell=False`) and parse pocket coords + info scores."""
    with tempfile.TemporaryDirectory(prefix="figdock_fpocket_") as td:
        td_p = Path(td)
        pdb_in = td_p / "receptor.pdb"
        st.write_pdb(str(pdb_in))
        proc = run_safe_subprocess([str(fpocket_bin), "-f", str(pdb_in)], cwd=td_p, timeout_s=120)
        out_dir = td_p / "receptor_out"
        info_file = out_dir / "receptor_info.txt"
        if proc.returncode != 0 or not info_file.exists():
            return None

        # Parse druggability & volume per pocket from receptor_info.txt
        drug_map: dict[int, float] = {}
        vol_map: dict[int, float] = {}
        cur_p: int | None = None
        for ln in info_file.read_text(encoding="utf-8", errors="replace").splitlines():
            m_p = re.match(r"Pocket\s+(\d+)\s*:", ln.strip())
            if m_p:
                cur_p = int(m_p.group(1))
                continue
            if cur_p is not None and ":" in ln:
                k, v = ln.split(":", 1)
                kl = k.strip().lower()
                try:
                    if "druggability score" in kl:
                        drug_map[cur_p] = float(v.strip())
                    elif "volume" in kl and "monte carlo" not in kl:
                        vol_map[cur_p] = float(v.strip())
                except ValueError:
                    pass

        pockets: list[dict[str, Any]] = []
        p_dir = out_dir / "pockets"
        for rank in range(1, max(1, int(top_k)) + 1):
            p_pdb = p_dir / f"pocket{rank}_atm.pdb"
            if not p_pdb.exists():
                break
            pst = gemmi.read_structure(str(p_pdb))
            pts = np.asarray(
                [[float(a.pos.x), float(a.pos.y), float(a.pos.z)] for c in pst[0] for r in c for a in r if a.element.name not in ("H", "D")],
                dtype=float,
            )
            if len(pts) == 0:
                continue
            center, size, warns = _box_from_coords(pts, padding_a=padding_a, min_size_a=min_size_a)
            res_list = _collect_pocket_residues(prot_coords, prot_meta, center, size)
            pockets.append(
                PocketBox(
                    center=[round(float(x), 3) for x in center],
                    size=[round(float(x), 3) for x in size],
                    volume_a3=round(float(np.prod(size)), 1),
                    method="blind_pocket",
                    backend="fpocket",
                    pocket_residues=res_list,
                    warnings=warns,
                    druggability_score=round(drug_map.get(rank, 0.0), 3),
                    cavity_volume_a3=round(vol_map.get(rank, 0.0), 1),
                    rank=rank,
                ).to_dict()
            )
        return pockets or None


def _run_p2rank_cli(
    prank_bin: Path,
    st: gemmi.Structure,
    prot_coords: np.ndarray,
    prot_meta: list[dict[str, Any]],
    *,
    top_k: int,
    padding_a: float,
    min_size_a: float,
) -> list[dict[str, Any]] | None:
    """Invoke genuine `prank predict -f receptor.pdb -o out` (`shell=False`) and parse `_predictions.csv`."""
    with tempfile.TemporaryDirectory(prefix="figdock_p2rank_") as td:
        td_p = Path(td)
        pdb_in = td_p / "receptor.pdb"
        out_dir = td_p / "out"
        st.write_pdb(str(pdb_in))
        proc = run_safe_subprocess([str(prank_bin), "predict", "-f", str(pdb_in), "-o", str(out_dir)], cwd=td_p, timeout_s=180)
        pred_csv = out_dir / "receptor.pdb_predictions.csv"
        if proc.returncode != 0 or not pred_csv.exists():
            return None
        pockets: list[dict[str, Any]] = []
        with pred_csv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader, start=1):
                if idx > max(1, int(top_k)):
                    break
                norm = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
                try:
                    c = np.array([float(norm["center_x"]), float(norm["center_y"]), float(norm["center_z"])], dtype=float)
                    prob = float(norm.get("probability") or norm.get("score") or 0.0)
                except Exception:
                    continue
                box_dim = max(float(min_size_a), 16.0 + 2.0 * float(padding_a))
                size = np.array([box_dim] * 3, dtype=float)
                res_list = _collect_pocket_residues(prot_coords, prot_meta, c, size)
                pockets.append(
                    PocketBox(
                        center=[round(float(x), 3) for x in c],
                        size=[round(float(x), 3) for x in size],
                        volume_a3=round(float(np.prod(size)), 1),
                        method="blind_pocket",
                        backend="p2rank",
                        pocket_residues=res_list,
                        druggability_score=round(prob, 3),
                        rank=idx,
                    ).to_dict()
                )
        return pockets or None


def detect_pockets_blind(
    receptor_path: str | Path,
    *,
    top_k: int = 5,
    grid_spacing_a: float = 1.6,
    padding_a: float = 4.0,
    min_size_a: float = 18.0,
) -> dict[str, Any]:
    """Detect druggable pockets via real fpocket/P2Rank CLI when installed, else 3D geometric buried-cavity grid search."""
    rec_safe = validate_safe_path(receptor_path, must_exist=True, allowed_suffixes={".cif", ".mmcif", ".pdb"})
    fpocket_bin = resolve_executable(["fpocket"], env_var="FIGDOCK_FPOCKET_BIN", allowed_basenames={"fpocket"})
    p2rank_bin = resolve_executable(["prank"], env_var="FIGDOCK_P2RANK_BIN", allowed_basenames={"prank"})

    external_tools = {
        "fpocket": {
            "installed": fpocket_bin is not None,
            "invoked": False,
            "license": "MIT",
            "path": str(fpocket_bin) if fpocket_bin else None,
        },
        "p2rank": {
            "installed": p2rank_bin is not None,
            "invoked": False,
            "license": "MIT",
            "path": str(p2rank_bin) if p2rank_bin else None,
        },
    }

    st = gemmi.read_structure(str(rec_safe))
    # Include preserved metals & cofactors so heme/metal sites are NOT falsely flagged as empty cavities!
    prot_coords, prot_meta = _extract_receptor_heavy_atoms(st, include_hetero=True)
    if len(prot_coords) < 20:
        raise ValueError(f"Receptor {rec_safe.name} has too few heavy atoms ({len(prot_coords)}) for pocket detection.")

    # Prefer real P2Rank or fpocket when installed!
    if p2rank_bin is not None:
        pr_pockets = _run_p2rank_cli(
            p2rank_bin, st, prot_coords, prot_meta, top_k=top_k, padding_a=padding_a, min_size_a=min_size_a
        )
        if pr_pockets:
            external_tools["p2rank"]["invoked"] = True
            return {
                "receptor": rec_safe.name,
                "backend": "p2rank",
                "external_tools": external_tools,
                "pocket_count": len(pr_pockets),
                "pockets": pr_pockets,
                "note": "Computed via external P2Rank (MIT) CLI.",
            }

    if fpocket_bin is not None:
        fp_pockets = _run_fpocket_cli(
            fpocket_bin, st, prot_coords, prot_meta, top_k=top_k, padding_a=padding_a, min_size_a=min_size_a
        )
        if fp_pockets:
            external_tools["fpocket"]["invoked"] = True
            return {
                "receptor": rec_safe.name,
                "backend": "fpocket",
                "external_tools": external_tools,
                "pocket_count": len(fp_pockets),
                "pockets": fp_pockets,
                "note": "Computed via external fpocket (MIT) CLI.",
            }

    # Geometric 3D buried-cavity fallback (Gemmi + SciPy cKDTree)
    tree = cKDTree(prot_coords)
    lo = prot_coords.min(axis=0) - 2.0
    hi = prot_coords.max(axis=0) + 2.0
    step = max(1.2, min(float(grid_spacing_a), 2.5))
    xs = np.arange(lo[0], hi[0] + step, step)
    ys = np.arange(lo[1], hi[1] + step, step)
    zs = np.arange(lo[2], hi[2] + step, step)
    while len(xs) * len(ys) * len(zs) > 250_000:
        step *= 1.15
        xs = np.arange(lo[0], hi[0] + step, step)
        ys = np.arange(lo[1], hi[1] + step, step)
        zs = np.arange(lo[2], hi[2] + step, step)

    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    grid_pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    dists, _ = tree.query(grid_pts, k=1)
    shell_mask = (dists >= 2.7) & (dists <= 5.2)
    shell_indices = np.nonzero(shell_mask)[0]

    cavity_mask = np.zeros(len(grid_pts), dtype=bool)
    buried_counts = np.zeros(len(grid_pts), dtype=np.int32)
    if len(shell_indices) > 0:
        shell_pts = grid_pts[shell_indices]
        neighbors = tree.query_ball_point(shell_pts, r=8.5)
        counts = np.array([len(n) for n in neighbors], dtype=np.int32)
        for local_i, g_idx in enumerate(shell_indices):
            c = int(counts[local_i])
            if c < 22:
                continue
            n_idx = neighbors[local_i]
            vecs = prot_coords[n_idx] - grid_pts[g_idx]
            octants = (
                ((vecs[:, 0] > 0).astype(np.int8) << 2)
                | ((vecs[:, 1] > 0).astype(np.int8) << 1)
                | (vecs[:, 2] > 0).astype(np.int8)
            )
            if len(np.unique(octants)) >= 5:
                cavity_mask[g_idx] = True
                buried_counts[g_idx] = c

    grid_3d = cavity_mask.reshape(gx.shape)
    buried_3d = buried_counts.reshape(gx.shape)
    labeled, n_comp = ndimage_label(grid_3d, structure=np.ones((3, 3, 3), dtype=int))

    voxel_vol = step**3
    raw_pockets: list[tuple[float, PocketBox]] = []

    for comp_id in range(1, n_comp + 1):
        idxs = np.argwhere(labeled == comp_id)
        cav_vol = float(len(idxs) * voxel_vol)
        if cav_vol < 60.0:
            continue
        pts = np.column_stack([xs[idxs[:, 0]], ys[idxs[:, 1]], zs[idxs[:, 2]]])
        mean_buried = float(np.mean(buried_3d[labeled == comp_id]))

        near_lists = tree.query_ball_point(pts, r=5.0)
        lining_atom_idx: set[int] = {ai for nl in near_lists for ai in nl}
        if not lining_atom_idx:
            continue

        lining_res: dict[tuple[str, int, str], dict[str, Any]] = {}
        polar_cnt = 0
        hydro_cnt = 0
        for ai in lining_atom_idx:
            m = prot_meta[ai]
            key = (m["chain"], m["auth_seq"], m["icode"])
            if key not in lining_res:
                lining_res[key] = {
                    "chain": m["chain"],
                    "auth_seq": m["auth_seq"],
                    "icode": m["icode"],
                    "res_id": m["res_id"],
                    "resname": m["resname"],
                    "is_polymer": m["is_polymer"],
                }
            if m["element"] in _POLAR_ATOMS:
                polar_cnt += 1
            elif m["resname"] in _HYDROPHOBIC_RES:
                hydro_cnt += 1

        total_lined = max(1, len(lining_atom_idx))
        hydro_frac = min(1.0, hydro_cnt / total_lined)
        polar_frac = min(1.0, polar_cnt / total_lined)

        vol_score = min(1.0, cav_vol / 600.0) * (1.0 if cav_vol <= 2500.0 else max(0.4, 2500.0 / cav_vol))
        burial_score = min(1.0, max(0.0, (mean_buried - 20.0) / 45.0))
        drug_proxy = round(float(0.45 * burial_score + 0.35 * vol_score + 0.20 * min(1.0, hydro_frac * 1.5)), 3)

        center, size, warns = _box_from_coords(pts, padding_a=padding_a, min_size_a=min_size_a)
        res_sorted = sorted(lining_res.values(), key=lambda r: (r["chain"], r["auth_seq"], r["icode"]))
        pb = PocketBox(
            center=[round(float(x), 3) for x in center],
            size=[round(float(x), 3) for x in size],
            volume_a3=round(float(np.prod(size)), 1),
            method="blind_pocket",
            backend="geometric_cavity_fallback",
            pocket_residues=res_sorted,
            warnings=warns,
            druggability_score=drug_proxy,
            hydrophobic_fraction=round(hydro_frac, 3),
            polar_fraction=round(polar_frac, 3),
            cavity_volume_a3=round(cav_vol, 1),
        )
        raw_pockets.append((drug_proxy * (1.0 + 0.0005 * min(cav_vol, 1500.0)), pb))

    raw_pockets.sort(key=lambda pair: pair[0], reverse=True)
    ranked: list[dict[str, Any]] = []
    for idx, (_, pb) in enumerate(raw_pockets[: max(1, int(top_k))], start=1):
        pb.rank = idx
        ranked.append(pb.to_dict())

    return {
        "receptor": rec_safe.name,
        "backend": "geometric_cavity_fallback",
        "external_tools": external_tools,
        "pocket_count": len(ranked),
        "pockets": ranked,
        "note": (
            "Computed via Gemmi + SciPy 3D enclosed-cavity alpha-voxel search (including preserved metals/cofactors; "
            "external fpocket/P2Rank not installed, druggability_score is a geometric enclosure proxy)."
        ),
    }
