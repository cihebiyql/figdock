"""Receptor chemical preprocessing engine (Schrodinger PrepWizard commercial-safe equivalent).

Features:
  - Parses PDB / mmCIF via `gemmi` (MPL-2.0 unmodified wheel) or fetches public PDB IDs (strictly blocked under `--offline`).
  - Preserves `(chain, auth_seq, icode)` tuple keys everywhere (zero antibody insertion-code drift).
  - Resolves altlocs (highest occupancy -> 'A' -> alphabetical), selects Model 0 on multi-model NMR.
  - Filters 120+ crystallization buffers, cryoprotectants, detergents, and counter-ions while **explicitly protecting
    catalytic metals (`ZN/MG/CA/FE/MN/CU/NI/CO`) and core cofactors (`HEM/FAD/NAD/ATP/GTP/...`)** by default.
  - Extracts co-crystallized organic ligands into clean SDF/PDB files for Stage 2 pocket box & redocking benchmarks.
  - Optionally retains conserved pocket-bridging water molecules (<= 5.0 A of pocket with >= 2 polar H-bond contacts).
  - Runs real pH-aware protonation via `PDB2PQR>=3.0.0` (BSD-3) + `PROPKA` (LGPL-2.1 wheel) or `Hydride` (BSD-3),
    supports explicit per-residue protonation overrides (e.g. `A:835 -> HIP`, `A:797 -> CYM`), and outputs an auditable
    `protonation_table[]` + `prep_diff_report.json`.
  - Compiles rigid + optional flexible-sidechain `.pdbqt` via unmodified `Meeko>=0.9.0` (LGPL-2.1) wheel while
    preserving protected metals, cofactors, and bridging waters in BOTH `.cif`/`.pdb` and `.pdbqt`.
"""

from __future__ import annotations

import importlib.util
import io
import json
import math
import re
import tempfile
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import gemmi
import httpx
import meeko
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.spatial import cKDTree

from figdock.compat import safe_write_sdf
from figdock.security import (
    ensure_online,
    resolve_executable,
    run_safe_subprocess,
    sanitize_identifier,
    validate_safe_path,
)

# Catalytic & structural biological metals protected by default (NEVER silently stripped!)
PROTECTED_METALS: dict[str, tuple[float, str]] = {
    "ZN": (2.0, "Zn"),
    "MG": (2.0, "Mg"),
    "CA": (2.0, "Ca"),
    "FE": (2.0, "Fe"),
    "FE2": (2.0, "Fe"),
    "MN": (2.0, "Mn"),
    "CU": (2.0, "Cu"),
    "CU1": (1.0, "Cu"),
    "NI": (2.0, "Ni"),
    "CO": (2.0, "Co"),
}

# Core biological cofactors protected by default
PROTECTED_COFACTORS: set[str] = {
    "HEM", "HEC", "HEA", "HEB", "HDD", "DHE",
    "FAD", "FMN", "NAD", "NAI", "NAP", "NDP", "NHD",
    "ATP", "ADP", "AMP", "ANP", "ACP", "GTP", "GDP", "GMP", "GNP", "GCP",
    "SAM", "SAH", "PLP", "PMP", "COA", "ACO", "TPP", "THP",
    "SF4", "FES", "F3S", "MOS", "MGD", "B12", "CNC", "BH4", "THB",
}

# 120+ crystallization buffers, precipitants, cryoprotectants, detergents & non-catalytic salt ions
CRYSTALLIZATION_BUFFERS: set[str] = {
    "HOH", "WAT", "DOD", "H2O",
    "SO4", "PO4", "PI", "POP", "PYR", "NO3", "CO3", "HCO", "SCN", "AZI", "IOD", "BR", "CL", "F", "NA", "K", "LI", "CS", "RB", "NH4",
    "GOL", "EDO", "PEG", "PGE", "PG4", "1PE", "2PE", "P6G", "P33", "PE4", "PE5", "PE8", "PEU", "7PE", "XPE", "C8E", "C10",
    "MPD", "MRD", "DMS", "DMSO", "DMF", "ACT", "ACY", "FMT", "ACE", "EOH", "MOH", "IPA", "BU1", "BU2", "BU3", "PDO", "PGO", "PG0",
    "TRS", "EPE", "MES", "MOPS", "HEP", "HEPES", "B3P", "BIS", "BTB", "CIT", "FLC", "TAR", "TLA", "MLI", "MLT", "SUC", "SIN", "OXL", "MAL",
    "BME", "DTT", "DTU", "TCEP", "GSH", "CSS", "CSO",
    "BOG", "BGC", "LMT", "DDM", "LDA", "LDAO", "SDS", "OGA", "OLC", "OLA", "PLM", "STE", "MYR", "CLR", "CHD", "DXC", "TAU", "C14",
    "UNX", "UNL", "UNK", "DUM", "CAC", "ARS", "IMD", "URE", "GAI", "GUA", "PRO", "GLY", "SBT", "SOR", "MAN", "GAL", "GLC", "FUC", "NAG", "NDG", "BMA", "SIA",
    "TFA", "TFM", "ACN", "HEX", "OCT", "DEC", "BEN", "TOL", "DIO", "THF", "NMP", "SPD", "SPM", "PUT", "CAD", "NHE", "PIP",
}

# Standard heavy-atom counts for quick missing-heavy-atom StructLint detection
_STD_AA_HEAVY_COUNTS: dict[str, int] = {
    "ALA": 5, "ARG": 11, "ASN": 8, "ASP": 8, "CYS": 6,
    "GLN": 9, "GLU": 9, "GLY": 4, "HIS": 10, "ILE": 8,
    "LEU": 8, "LYS": 9, "MET": 8, "PHE": 11, "PRO": 7,
    "SER": 6, "THR": 7, "TRP": 14, "TYR": 12, "VAL": 7,
}

_TITRATABLE_AA = {"HIS", "HID", "HIE", "HIP", "HSD", "HSE", "HSP", "ASP", "ASH", "GLU", "GLH", "LYS", "LYN", "CYS", "CYM", "CYX"}
_OVERRIDE_MAP = {
    "HID": "HID", "HSD": "HID",
    "HIE": "HIE", "HSE": "HIE",
    "HIP": "HIP", "HSP": "HIP",
    "ASH": "ASH", "GLH": "GLH", "LYN": "LYN", "CYM": "CYM", "CYX": "CYX",
    "HIS": "HIS", "ASP": "ASP", "GLU": "GLU", "LYS": "LYS", "CYS": "CYS",
}
_PDB_ID_RE = re.compile(r"^[0-9][A-Za-z0-9]{3}$")


@dataclass
class ExtractedLigand:
    ligand_id: str
    chain: str
    auth_seq: int
    icode: str
    resname: str
    heavy_atom_count: int
    pdb_path: str
    sdf_path: str | None
    smiles: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _fmt_res(chain: str, seq: int, icode: str) -> str:
    ic = (icode or "").strip()
    return f"{chain}:{seq}{ic}" if ic else f"{chain}:{seq}"


def _fetch_rcsb_cif(pdb_id: str, out_dir: Path) -> Path:
    ensure_online(f"fetch RCSB PDB {pdb_id}")
    pid = pdb_id.strip().upper()
    if not _PDB_ID_RE.match(pid):
        raise ValueError(f"Invalid PDB ID `{pdb_id}`; expected 4-character RCSB ID (e.g. `1M17`).")
    dst = out_dir / f"{pid}.cif"
    if dst.exists() and dst.stat().st_size > 1000:
        return dst
    url = f"https://files.rcsb.org/download/{pid}.cif"
    resp = httpx.get(url, timeout=30.0, follow_redirects=True, headers={"User-Agent": "figdock/0.2"})
    resp.raise_for_status()
    dst.write_bytes(resp.content)
    return dst


def _resolve_altlocs_inplace(model: gemmi.Model) -> list[dict[str, Any]]:
    """Keep highest-occupancy altloc per residue (tie-break: blank/'A'/alphabetical) and clear altloc flags."""
    resolved: list[dict[str, Any]] = []
    for chain in model:
        for res in chain:
            alt_groups: dict[str, list[float]] = {}
            for atom in res:
                if atom.altloc != "\x00" and atom.altloc != " ":
                    alt_groups.setdefault(atom.altloc, []).append(float(atom.occ))
            if not alt_groups:
                continue
            # Rank altlocs: highest mean occupancy, then 'A' preferred, then alphabetical
            best_alt = sorted(
                alt_groups.keys(),
                key=lambda k: (-float(np.mean(alt_groups[k])), 0 if k == "A" else 1, k),
            )[0]
            dropped = [k for k in sorted(alt_groups.keys()) if k != best_alt]
            keep_atoms: list[gemmi.Atom] = []
            for atom in res:
                if atom.altloc in ("\x00", " ", best_alt):
                    cloned = atom.clone()
                    cloned.altloc = "\x00"
                    keep_atoms.append(cloned)
            # Replace residue atoms in place using safe cloned copies (never dangling C++ refs!)
            for i in range(len(res) - 1, -1, -1):
                del res[i]
            for a in keep_atoms:
                res.add_atom(a)
            resolved.append(
                {
                    "res_id": _fmt_res(chain.name, int(res.seqid.num), res.seqid.icode),
                    "resname": res.name,
                    "kept_altloc": best_alt,
                    "dropped_altlocs": dropped,
                }
            )
    return resolved


def _run_struct_lint(model: gemmi.Model) -> dict[str, Any]:
    """Run FigMOL-consistent StructLint diagnostics on polymer chains (chain breaks, missing heavy atoms, non-std AA)."""
    missing_heavy: list[dict[str, Any]] = []
    chain_breaks: list[dict[str, Any]] = []
    nonstandard_polymer: list[dict[str, Any]] = []

    for chain in model:
        prev_res: gemmi.Residue | None = None
        prev_c_pos: gemmi.Position | None = None
        for res in chain:
            info = gemmi.find_tabulated_residue(res.name)
            if not info.is_amino_acid():
                continue
            rid = _fmt_res(chain.name, int(res.seqid.num), res.seqid.icode)
            heavy_cnt = sum(1 for a in res if a.element.name not in ("H", "D"))
            expected = _STD_AA_HEAVY_COUNTS.get(res.name)
            if expected is None:
                nonstandard_polymer.append({"res_id": rid, "resname": res.name, "heavy_atoms": heavy_cnt})
            elif heavy_cnt < expected:
                missing_heavy.append(
                    {
                        "res_id": rid,
                        "resname": res.name,
                        "present_heavy": heavy_cnt,
                        "expected_heavy": expected,
                    }
                )
            n_atom = res.find_atom("N", "*")
            c_atom = res.find_atom("C", "*")
            if prev_res is not None and prev_c_pos is not None and n_atom is not None:
                dist = prev_c_pos.dist(n_atom.pos)
                if dist > 1.85:
                    chain_breaks.append(
                        {
                            "chain": chain.name,
                            "from_res": _fmt_res(chain.name, int(prev_res.seqid.num), prev_res.seqid.icode),
                            "to_res": rid,
                            "cn_distance_a": round(float(dist), 2),
                        }
                    )
            prev_res = res
            prev_c_pos = c_atom.pos if c_atom is not None else None

    return {
        "missing_heavy_residues": missing_heavy,
        "chain_breaks": chain_breaks,
        "nonstandard_polymer_residues": nonstandard_polymer,
    }


def _parse_cif_chem_comp_bonds(cif_path: Path) -> tuple[dict[str, list[tuple[str, str, str]]], dict[str, dict[str, int]]]:
    """Read `_chem_comp_bond` and `_chem_comp_atom` formal charges directly from an mmCIF file (100% offline)."""
    bonds_by_comp: dict[str, list[tuple[str, str, str]]] = {}
    charges_by_comp: dict[str, dict[str, int]] = {}
    if cif_path.suffix.lower() not in (".cif", ".mmcif"):
        return bonds_by_comp, charges_by_comp
    try:
        doc = gemmi.cif.read(str(cif_path))
        block = doc.sole_block()
        btab = block.find("_chem_comp_bond.", ["comp_id", "atom_id_1", "atom_id_2", "value_order"])
        for row in btab:
            comp_id = gemmi.cif.as_string(row[0]).strip().upper()
            a1 = gemmi.cif.as_string(row[1]).strip()
            a2 = gemmi.cif.as_string(row[2]).strip()
            order = gemmi.cif.as_string(row[3]).strip().upper()
            bonds_by_comp.setdefault(comp_id, []).append((a1, a2, order))
        atab = block.find("_chem_comp_atom.", ["comp_id", "atom_id", "charge"])
        for row in atab:
            comp_id = gemmi.cif.as_string(row[0]).strip().upper()
            aid = gemmi.cif.as_string(row[1]).strip()
            q_str = gemmi.cif.as_string(row[2]).strip()
            try:
                q_val = int(float(q_str))
            except Exception:
                q_val = 0
            if q_val != 0:
                charges_by_comp.setdefault(comp_id, {})[aid] = q_val
    except Exception:
        pass
    return bonds_by_comp, charges_by_comp


def _build_rdkit_mol_from_gemmi_residue(
    res: gemmi.Residue,
    cif_bonds: list[tuple[str, str, str]] | None,
    cif_charges: dict[str, int] | None,
    fallback_pdb: str,
) -> Chem.Mol | None:
    """Build an exact bond-ordered 3D RDKit Mol from a Gemmi residue using mmCIF `_chem_comp_bond` when available."""
    if cif_bonds:
        try:
            rw = Chem.RWMol()
            name_to_idx: dict[str, int] = {}
            coords: list[tuple[float, float, float]] = []
            for atom in res:
                if atom.element.name in ("H", "D"):
                    continue
                aname = atom.name.strip()
                if aname in name_to_idx:
                    continue
                rd_atom = Chem.Atom(atom.element.name)
                if cif_charges and aname in cif_charges:
                    rd_atom.SetFormalCharge(int(cif_charges[aname]))
                idx = rw.AddAtom(rd_atom)
                name_to_idx[aname] = idx
                coords.append((float(atom.pos.x), float(atom.pos.y), float(atom.pos.z)))

            bond_map = {
                "SING": Chem.BondType.SINGLE,
                "DOUB": Chem.BondType.DOUBLE,
                "TRIP": Chem.BondType.TRIPLE,
                "AROM": Chem.BondType.AROMATIC,
            }
            for a1, a2, order in cif_bonds:
                i1 = name_to_idx.get(a1)
                i2 = name_to_idx.get(a2)
                if i1 is None or i2 is None or i1 == i2:
                    continue
                if rw.GetBondBetweenAtoms(i1, i2) is not None:
                    continue
                rw.AddBond(i1, i2, bond_map.get(order[:4], Chem.BondType.SINGLE))

            mol = rw.GetMol()
            conf = Chem.Conformer(mol.GetNumAtoms())
            from rdkit.Geometry import Point3D

            for idx, (x, y, z) in enumerate(coords):
                conf.SetAtomPosition(idx, Point3D(x, y, z))
            mol.AddConformer(conf, assignId=True)
            Chem.SanitizeMol(mol)
            Chem.AssignStereochemistryFrom3D(mol)
            return mol
        except Exception:
            pass
    return Chem.MolFromPDBBlock(fallback_pdb, sanitize=True, removeHs=False, proximityBonding=True)


def _extract_ligand_to_files(
    chain_name: str,
    res: gemmi.Residue,
    out_dir: Path,
    st_template: gemmi.Structure,
    cif_bonds_map: dict[str, list[tuple[str, str, str]]] | None = None,
    cif_charges_map: dict[str, dict[str, int]] | None = None,
) -> ExtractedLigand:
    icode = (res.seqid.icode or "").strip()
    rid = _fmt_res(chain_name, int(res.seqid.num), icode)
    lid = sanitize_identifier(f"{res.name}_{chain_name}_{res.seqid.num}{icode}", fallback="LIG")
    heavy_cnt = sum(1 for a in res if a.element.name not in ("H", "D"))

    lig_st = gemmi.Structure()
    lig_st.name = lid
    lig_st.cell = st_template.cell
    lig_st.add_model(gemmi.Model("1"))
    c = gemmi.Chain(chain_name)
    c.add_residue(res.clone())
    lig_st[0].add_chain(c)

    pdb_path = out_dir / f"native_{lid}.pdb"
    pdb_text = lig_st.make_pdb_string()
    pdb_path.write_text(pdb_text, encoding="utf-8", newline="\n")

    sdf_path: Path | None = None
    smiles: str | None = None
    try:
        rkey = res.name.strip().upper()
        mol = _build_rdkit_mol_from_gemmi_residue(
            res,
            (cif_bonds_map or {}).get(rkey),
            (cif_charges_map or {}).get(rkey),
            pdb_text,
        )
        if mol is not None and mol.GetNumAtoms() > 0:
            mol_no_h = Chem.RemoveHs(mol)
            smiles = Chem.MolToSmiles(mol_no_h, canonical=True)
            mol.SetProp("_Name", lid)
            mol.SetProp("resname", res.name)
            mol.SetProp("res_id", rid)
            sdf_path = out_dir / f"native_{lid}.sdf"
            safe_write_sdf([mol], sdf_path)
    except Exception:
        sdf_path = None

    return ExtractedLigand(
        ligand_id=lid,
        chain=chain_name,
        auth_seq=int(res.seqid.num),
        icode=icode,
        resname=res.name,
        heavy_atom_count=heavy_cnt,
        pdb_path=str(pdb_path),
        sdf_path=str(sdf_path) if sdf_path else None,
        smiles=smiles,
    )


def _select_bridge_waters(
    waters: list[tuple[str, gemmi.Residue]],
    polar_prot_coords: np.ndarray,
    ref_lig_coords: np.ndarray | None,
    cutoff_a: float = 5.0,
) -> list[tuple[str, gemmi.Residue]]:
    """Retain waters within `cutoff_a` of pocket ligand that form >= 2 H-bond contacts (2.2-3.5 A) to polar protein atoms."""
    if not waters or len(polar_prot_coords) == 0 or ref_lig_coords is None or len(ref_lig_coords) == 0:
        return []
    prot_tree = cKDTree(polar_prot_coords)
    lig_tree = cKDTree(ref_lig_coords)
    kept: list[tuple[str, gemmi.Residue]] = []
    for ch_name, wres in waters:
        o_atom = next((a for a in wres if a.element.name == "O"), None)
        if o_atom is None:
            continue
        pt = np.array([float(o_atom.pos.x), float(o_atom.pos.y), float(o_atom.pos.z)], dtype=float)
        d_lig, _ = lig_tree.query(pt, k=1)
        if float(d_lig) > cutoff_a:
            continue
        near_polar = prot_tree.query_ball_point(pt, r=3.5)
        hbond_hits = 0
        for idx in near_polar:
            dist = float(np.linalg.norm(polar_prot_coords[idx] - pt))
            if 2.2 <= dist <= 3.5:
                hbond_hits += 1
        if hbond_hits >= 2:
            kept.append((ch_name, wres))
    return kept


def _synthesize_clash_free_water_hs(
    o_pt: np.ndarray,
    heavy_coords: np.ndarray | None,
    polar_coords: np.ndarray | None,
) -> list[tuple[float, float, float]]:
    """Orient tetrahedral water hydrogens (r=0.9572 A, 104.5 deg) to avoid heavy-atom clashes & face polar acceptors."""
    r_oh = 0.9572
    half_ang = float(np.radians(104.5 / 2.0))
    cos_h = float(np.cos(half_ang))
    sin_h = float(np.sin(half_ang))

    phi = (1.0 + np.sqrt(5.0)) / 2.0
    candidates: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(12):
        z = 1.0 - (2.0 * k + 1.0) / 12.0
        rad = np.sqrt(max(0.0, 1.0 - z * z))
        theta = 2.0 * np.pi * k / phi
        bis = np.array([rad * np.cos(theta), rad * np.sin(theta), z], dtype=float)
        ref = np.array([1.0, 0.0, 0.0]) if abs(bis[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u = np.cross(bis, ref)
        u /= max(1e-8, float(np.linalg.norm(u)))
        v = np.cross(bis, u)
        for perp in (u, v):
            h1 = o_pt + r_oh * (cos_h * bis + sin_h * perp)
            h2 = o_pt + r_oh * (cos_h * bis - sin_h * perp)
            candidates.append((h1, h2))

    heavy_tree = cKDTree(heavy_coords) if (heavy_coords is not None and len(heavy_coords) > 0) else None
    polar_tree = cKDTree(polar_coords) if (polar_coords is not None and len(polar_coords) > 0) else None

    best_pair = candidates[0]
    best_score = -1e9
    for h1, h2 in candidates:
        min_heavy = 99.0
        if heavy_tree is not None:
            d1, _ = heavy_tree.query(h1, k=1)
            d2, _ = heavy_tree.query(h2, k=1)
            min_heavy = min(float(d1), float(d2))
        clash_penalty = -100.0 * max(0.0, 1.55 - min_heavy)
        hbond_bonus = 0.0
        if polar_tree is not None:
            for hpt in (h1, h2):
                dp, _ = polar_tree.query(hpt, k=1)
                if 1.6 <= float(dp) <= 2.6:
                    hbond_bonus += 2.6 - float(dp)
        score = clash_penalty + hbond_bonus + 0.05 * min(min_heavy, 4.0)
        if score > best_score:
            best_score = score
            best_pair = (h1, h2)
    return [
        (float(best_pair[0][0]), float(best_pair[0][1]), float(best_pair[0][2])),
        (float(best_pair[1][0]), float(best_pair[1][1]), float(best_pair[1][2])),
    ]


# Expected metal coordination geometry baselines (Harding 2004 / CheckMyMetal literature standards; zero PDB ID hardcoding)
# Format: element_upper -> (ideal_min_a, ideal_max_a, clash_min_a, cutoff_a, min_apo_cn, max_cn)
# Notice `cutoff_a >= ideal_max_a + 0.25` for all 8 elements so `LONG_METAL_BONDS` (`> ideal_max + 0.15`) is reachable for every metal.
_METAL_COORD_SPECS: dict[str, tuple[float, float, float, float, int, int]] = {
    "ZN": (1.90, 2.35, 1.65, 2.65, 3, 6),
    "FE": (1.90, 2.45, 1.65, 2.75, 4, 6),
    "MG": (1.95, 2.35, 1.70, 2.65, 3, 6),
    "CA": (2.20, 2.70, 1.95, 2.95, 4, 8),
    "MN": (2.00, 2.45, 1.75, 2.75, 4, 6),
    "CU": (1.85, 2.35, 1.65, 2.65, 2, 5),
    "NI": (1.90, 2.40, 1.65, 2.70, 4, 6),
    "CO": (1.90, 2.40, 1.65, 2.70, 4, 6),
}


def _bond_angle_deg(p1: np.ndarray, center: np.ndarray, p2: np.ndarray) -> float:
    v1 = p1 - center
    v2 = p2 - center
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_val = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_val)))


def _classify_metal_geometry(
    element: str,
    cn: int,
    angles_deg: list[float],
) -> tuple[str, float | None]:
    """Classify coordination geometry from coordination number and sorted L-M-L angles (τ4 for CN=4, τ5 for CN=5)."""
    if cn == 0:
        return "uncoordinated", None
    if cn == 1:
        return "monodentate_under_coordinated", None
    if cn == 2:
        ang = angles_deg[0] if angles_deg else 0.0
        return ("linear" if ang >= 150.0 else "bent_under_coordinated"), None
    if cn == 3:
        mean_ang = float(np.mean(angles_deg)) if angles_deg else 0.0
        if element == "ZN" and 95.0 <= mean_ang <= 114.5:
            return "open_tetrahedral_active_site", None
        return ("trigonal_planar" if mean_ang >= 115.0 else "trigonal_pyramidal"), None
    if cn == 4:
        # Yang-Powell-Houser τ4 = (360 - (alpha + beta)) / 141; 1.0 = ideal tetrahedral, 0.0 = ideal square planar
        s_ang = sorted(angles_deg, reverse=True)
        alpha, beta = (s_ang[0], s_ang[1]) if len(s_ang) >= 2 else (109.5, 109.5)
        tau4 = round(max(0.0, min(1.0, (360.0 - (alpha + beta)) / 141.0)), 3)
        if tau4 >= 0.65:
            return "tetrahedral", tau4
        if tau4 <= 0.30:
            return "square_planar", tau4
        return "seesaw_or_distorted_4coord", tau4
    if cn == 5:
        # Addison τ5 = (beta - alpha) / 60; 0.0 = ideal square pyramidal (e.g. deoxy-heme), 1.0 = trigonal bipyramidal
        s_ang = sorted(angles_deg, reverse=True)
        beta, alpha = (s_ang[0], s_ang[1]) if len(s_ang) >= 2 else (170.0, 165.0)
        tau5 = round(max(0.0, min(1.0, (beta - alpha) / 60.0)), 3)
        return ("trigonal_bipyramidal" if tau5 >= 0.50 else "square_pyramidal"), tau5
    if cn == 6:
        trans_cnt = sum(1 for a in angles_deg if a >= 150.0)
        return ("octahedral" if trans_cnt >= 3 else "distorted_octahedral"), None
    if cn >= 7:
        return ("high_coord_calcium_like" if element == "CA" else "over_coordinated"), None
    return "irregular", None


def audit_metal_coordination(
    structure: gemmi.Structure | str | Path,
) -> dict[str, Any]:
    """General-purpose metalloenzyme coordination geometry QC for ZN/FE/MG/CA/MN/CU/NI/CO (zero PDB ID hardcoding).

    Validates paths, resolves alternate conformations cleanly on a cloned copy, computes coordination number (CN),
    exact donor bond lengths (A), L-M-L angles (deg), τ4/τ5 geometry classification, and flags short clashes,
    detached/uncoordinated ions, under/over-coordination, or severe bond/angle distortions.
    """
    if isinstance(structure, (str, Path)):
        safe_st = validate_safe_path(structure, must_exist=True, allowed_suffixes={".cif", ".mmcif", ".pdb"})
        st = gemmi.read_structure(str(safe_st))
    else:
        st = structure.clone()
    if len(st) == 0:
        return {
            "metal_center_count": 0,
            "red_alert_count": 0,
            "amber_alert_count": 0,
            "all_ok": True,
            "centers": [],
        }

    model = st[0]
    _resolve_altlocs_inplace(model)
    metal_atoms: list[dict[str, Any]] = []
    donor_atoms: list[dict[str, Any]] = []

    for chain in model:
        for res in chain:
            rname = res.name.upper()
            rid = _fmt_res(chain.name, int(res.seqid.num), res.seqid.icode)
            for atom in res:
                el = atom.element.name.upper()
                pt = np.array([float(atom.pos.x), float(atom.pos.y), float(atom.pos.z)], dtype=float)
                if el in _METAL_COORD_SPECS:
                    metal_atoms.append(
                        {
                            "metal_id": f"{rid}:{rname}:{atom.name.strip()}",
                            "res_id": rid,
                            "chain": chain.name,
                            "resname": rname,
                            "atom_name": atom.name.strip(),
                            "element": el,
                            "pt": pt,
                            "in_cofactor": rname in PROTECTED_COFACTORS,
                        }
                    )
                elif el in ("N", "O", "S", "SE"):
                    donor_atoms.append(
                        {
                            "res_id": rid,
                            "chain": chain.name,
                            "resname": rname,
                            "atom_name": atom.name.strip(),
                            "element": el,
                            "is_water": bool(res.is_water() or rname in ("HOH", "WAT")),
                            "pt": pt,
                        }
                    )

    if not metal_atoms:
        return {
            "metal_center_count": 0,
            "red_alert_count": 0,
            "amber_alert_count": 0,
            "all_ok": True,
            "centers": [],
        }

    donor_pts = np.asarray([d["pt"] for d in donor_atoms], dtype=float) if donor_atoms else np.zeros((0, 3))
    donor_tree = cKDTree(donor_pts) if len(donor_pts) > 0 else None

    centers: list[dict[str, Any]] = []
    total_red = 0
    total_amber = 0

    for m in metal_atoms:
        el = m["element"]
        ideal_min, ideal_max, clash_min, cutoff_a, min_apo_cn, max_cn = _METAL_COORD_SPECS[el]
        mpt = m["pt"]
        coordinating: list[dict[str, Any]] = []
        coord_pts: list[np.ndarray] = []

        if donor_tree is not None:
            cand_idxs = donor_tree.query_ball_point(mpt, r=cutoff_a)
            for di in cand_idxs:
                d = donor_atoms[di]
                dist = float(np.linalg.norm(d["pt"] - mpt))
                if dist < 0.05:
                    continue
                coordinating.append(
                    {
                        "res_id": d["res_id"],
                        "resname": d["resname"],
                        "atom_name": d["atom_name"],
                        "element": d["element"],
                        "is_water": d["is_water"],
                        "distance_a": round(dist, 3),
                        "within_ideal_range": ideal_min <= dist <= ideal_max,
                        "is_clash": dist < clash_min,
                    }
                )
                coord_pts.append(d["pt"])

        # Sort donors by distance
        order = sorted(range(len(coordinating)), key=lambda i: coordinating[i]["distance_a"])
        coordinating = [coordinating[i] for i in order]
        coord_pts = [coord_pts[i] for i in order]

        cn = len(coordinating)
        angles: list[float] = []
        inter_res_min_angle: float | None = None
        for i in range(cn):
            for j in range(i + 1, cn):
                ang = _bond_angle_deg(coord_pts[i], mpt, coord_pts[j])
                angles.append(round(ang, 1))
                # Track non-bidentate separate-residue minimum angle (bidentate Asp/Glu OD1-OD2 naturally sits at ~55-65 deg)
                if coordinating[i]["res_id"] != coordinating[j]["res_id"] and (
                    inter_res_min_angle is None or ang < inter_res_min_angle
                ):
                    inter_res_min_angle = ang

        geom_label, tau_param = _classify_metal_geometry(el, cn, angles)
        dists = [c["distance_a"] for c in coordinating]

        alerts: list[dict[str, str]] = []
        if cn == 0:
            alerts.append(
                {
                    "code": "MISSING_COORDINATION",
                    "severity": "RED",
                    "message": f"Metal {m['metal_id']} has 0 polar donors within {cutoff_a:.2f} A (detached or misplaced ion).",
                }
            )
        else:
            clashes = [c for c in coordinating if c["is_clash"]]
            if clashes:
                worst = clashes[0]
                alerts.append(
                    {
                        "code": "SHORT_METAL_BOND_CLASH",
                        "severity": "RED",
                        "message": (
                            f"Abnormally short {el}-{worst['element']} contact ({worst['distance_a']:.2f} A < {clash_min:.2f} A) "
                            f"with {worst['resname']} {worst['res_id']}:{worst['atom_name']}."
                        ),
                    }
                )
            if cn < min_apo_cn:
                alerts.append(
                    {
                        "code": "UNDER_COORDINATED",
                        "severity": "AMBER",
                        "message": f"Metal {m['metal_id']} has CN={cn} (< expected apo minimum {min_apo_cn} for {el}); verify missing waters/sidechains.",
                    }
                )
            elif cn > max_cn:
                alerts.append(
                    {
                        "code": "OVER_COORDINATED",
                        "severity": "AMBER",
                        "message": f"Metal {m['metal_id']} has CN={cn} (> typical maximum {max_cn} for {el}); check crowded site or altlocs.",
                    }
                )
            if inter_res_min_angle is not None and inter_res_min_angle < 62.0:
                alerts.append(
                    {
                        "code": "GEOMETRY_ANGLE_DISTORTION",
                        "severity": "AMBER",
                        "message": f"Tight inter-residue L-M-L angle ({inter_res_min_angle:.1f} deg < 62 deg) around {m['metal_id']}.",
                    }
                )
            long_outliers = [c for c in coordinating if c["distance_a"] > ideal_max + 0.15]
            if long_outliers and not any(c["within_ideal_range"] for c in coordinating):
                alerts.append(
                    {
                        "code": "LONG_METAL_BONDS",
                        "severity": "AMBER",
                        "message": f"No donors lie within ideal {el} bond range [{ideal_min:.2f}, {ideal_max:.2f}] A (min={min(dists):.2f} A).",
                    }
                )

        n_red = sum(1 for a in alerts if a["severity"] == "RED")
        n_amb = sum(1 for a in alerts if a["severity"] == "AMBER")
        total_red += n_red
        total_amber += n_amb
        status = "RED" if n_red > 0 else ("AMBER" if n_amb > 0 else "PASS")

        centers.append(
            {
                "metal_id": m["metal_id"],
                "res_id": m["res_id"],
                "resname": m["resname"],
                "element": el,
                "in_cofactor": m["in_cofactor"],
                "coordination_number": cn,
                "geometry": geom_label,
                "tau_parameter": tau_param,
                "ideal_bond_range_a": [ideal_min, ideal_max],
                "min_distance_a": round(min(dists), 3) if dists else None,
                "mean_distance_a": round(float(np.mean(dists)), 3) if dists else None,
                "max_distance_a": round(max(dists), 3) if dists else None,
                "lml_angles_deg": angles,
                "donors": coordinating,
                "status": status,
                "alerts": alerts,
            }
        )

    return {
        "metal_center_count": len(centers),
        "red_alert_count": total_red,
        "amber_alert_count": total_amber,
        "all_ok": total_red == 0 and total_amber == 0,
        "centers": centers,
    }


def _detect_metal_coordinated_overrides(
    poly_model: gemmi.Model,
    preserved_hets: list[tuple[str, gemmi.Residue, str]],
    cutoff_a: float = 2.8,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Detect HIS/CYS residues coordinating preserved catalytic metals (Zn2+, HEM-Fe, Ca2+) and lock physiological states."""
    metal_pts: list[tuple[np.ndarray, str]] = []
    for _ch, hres, kind in preserved_hets:
        if kind == "metal":
            for a in hres:
                metal_pts.append((np.array([float(a.pos.x), float(a.pos.y), float(a.pos.z)], dtype=float), hres.name.upper()))
        elif kind == "cofactor":
            for a in hres:
                if a.element.name.upper() in PROTECTED_METALS:
                    metal_pts.append((np.array([float(a.pos.x), float(a.pos.y), float(a.pos.z)], dtype=float), f"{hres.name.upper()}:{a.element.name.upper()}"))

    if not metal_pts:
        return {}, []

    auto_overrides: dict[str, str] = {}
    lock_records: list[dict[str, Any]] = []
    for chain in poly_model:
        for res in chain:
            rn = res.name.upper()
            if rn not in ("HIS", "HID", "HIE", "HIP", "CYS", "CYM"):
                continue
            rid = _fmt_res(chain.name, int(res.seqid.num), res.seqid.icode)
            if rn in ("HIS", "HID", "HIE", "HIP"):
                nd1 = res.find_atom("ND1", "*")
                ne2 = res.find_atom("NE2", "*")
                best_hit: tuple[float, str, str] | None = None
                for aname, atom in (("ND1", nd1), ("NE2", ne2)):
                    if atom is None:
                        continue
                    apt = np.array([float(atom.pos.x), float(atom.pos.y), float(atom.pos.z)], dtype=float)
                    for mpt, mlbl in metal_pts:
                        dist = float(np.linalg.norm(apt - mpt))
                        if dist <= cutoff_a and (best_hit is None or dist < best_hit[0]):
                            best_hit = (dist, aname, mlbl)
                if best_hit is not None:
                    dist, coord_atom, mlbl = best_hit
                    # Deprotonate the metal-binding lone-pair nitrogen: ND1->metal locks HIE; NE2->metal locks HID!
                    locked = "HIE" if coord_atom == "ND1" else "HID"
                    auto_overrides[rid] = locked
                    lock_records.append(
                        {
                            "res_id": rid,
                            "resname": rn,
                            "coordinating_atom": coord_atom,
                            "metal": mlbl,
                            "distance_a": round(dist, 2),
                            "locked_state": locked,
                        }
                    )
            elif rn in ("CYS", "CYM"):
                sg = res.find_atom("SG", "*")
                if sg is not None:
                    apt = np.array([float(sg.pos.x), float(sg.pos.y), float(sg.pos.z)], dtype=float)
                    for mpt, mlbl in metal_pts:
                        dist = float(np.linalg.norm(apt - mpt))
                        if dist <= cutoff_a:
                            auto_overrides[rid] = "CYM"
                            lock_records.append(
                                {
                                    "res_id": rid,
                                    "resname": rn,
                                    "coordinating_atom": "SG",
                                    "metal": mlbl,
                                    "distance_a": round(dist, 2),
                                    "locked_state": "CYM",
                                }
                            )
                            break
    return auto_overrides, lock_records


_PDBQT_CHAIN_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


def _build_pdbqt_chain_map(chain_names: Iterable[str]) -> tuple[dict[str, str], dict[str, str]]:
    """Build a collision-free deterministic 1-character chain map for PDBQT's 1-char chain column.

    Returns `(full_map, remapped_only)`. Raises `ValueError` if more than 62 distinct chains exist.
    """
    unique_chains: list[str] = []
    seen: set[str] = set()
    for raw in chain_names:
        ch = (raw or "").strip()
        if ch not in seen:
            seen.add(ch)
            unique_chains.append(ch)

    if len(unique_chains) > len(_PDBQT_CHAIN_ALPHABET):
        raise ValueError(
            f"PDBQT 1-character chain column supports at most {len(_PDBQT_CHAIN_ALPHABET)} distinct chains; "
            f"got {len(unique_chains)} chains."
        )

    full_map: dict[str, str] = {}
    remapped: dict[str, str] = {}
    used: set[str] = set()

    # Pass 1: preserve existing valid 1-char chains directly so they never move or collide
    for ch in unique_chains:
        if len(ch) == 1 and ch in _PDBQT_CHAIN_ALPHABET:
            full_map[ch] = ch
            used.add(ch)

    # Pass 2: deterministically assign unused 1-char IDs for multi-char or non-standard chains
    for ch in sorted(c for c in unique_chains if c not in full_map):
        candidate: str | None = None
        if ch and ch[0] in _PDBQT_CHAIN_ALPHABET and ch[0] not in used:
            candidate = ch[0]
        else:
            candidate = next((c for c in _PDBQT_CHAIN_ALPHABET if c not in used), None)
        if candidate is None:
            raise ValueError(
                f"PDBQT 1-character chain column exhausted ({len(_PDBQT_CHAIN_ALPHABET)} max); "
                f"cannot map chain `{ch}` without collision."
            )
        full_map[ch] = candidate
        used.add(candidate)
        remapped[ch] = candidate

    return full_map, remapped


def _remap_residue_selector(selector: str, chain_map: dict[str, str]) -> str:
    """Remap the chain prefix of a `CHAIN:SEQ[ICODE]` selector using `chain_map` (preserving already-mapped IDs)."""
    tok = selector.strip()
    if ":" not in tok:
        return tok
    ch_raw, rest = tok.split(":", 1)
    ch_key = ch_raw.strip()
    mapped = chain_map.get(ch_key, ch_key)
    return f"{mapped}:{rest.strip()}"


def _format_pdbqt_hetatm_line(
    *,
    serial: int,
    atom_name: str,
    resname: str,
    chain_id: str,
    seqnum: int,
    icode: str,
    x: float,
    y: float,
    z: float,
    b_iso: float,
    charge: float,
    ad_type: str,
) -> str:
    """Format a strictly fixed-width AutoDock4 PDBQT HETATM record, rejecting column overflows."""
    if not (0 <= serial <= 99999):
        raise ValueError(
            f"PDBQT HETATM atom serial {serial} exceeds fixed-width 5-digit column bounds (0..99999)."
        )
    if not (-999 <= seqnum <= 9999):
        raise ValueError(
            f"PDBQT HETATM residue sequence number {seqnum} for {resname} ({chain_id}) "
            "exceeds fixed-width 4-character column bounds (-999..9999)."
        )
    rn = resname.strip().upper()
    if not rn or len(rn) > 3:
        raise ValueError(
            f"PDBQT HETATM residue name `{resname}` exceeds fixed-width 3-character column limit."
        )
    an = atom_name.strip()
    if not an or len(an) > 4:
        raise ValueError(
            f"PDBQT HETATM atom name `{atom_name}` in {rn} ({chain_id}:{seqnum}) exceeds fixed-width 4-character limit."
        )
    if len(chain_id) != 1 or chain_id.isspace():
        raise ValueError(f"PDBQT HETATM chain ID `{chain_id}` must be exactly 1 non-whitespace character.")
    ic = (icode or " ").strip() or " "
    if len(ic) != 1:
        raise ValueError(f"PDBQT HETATM insertion code `{icode}` must be 1 character.")
    for axis, val in (("x", x), ("y", y), ("z", z)):
        if not math.isfinite(val) or val <= -999.9995 or val >= 9999.9995:
            raise ValueError(
                f"PDBQT HETATM coordinate {axis}={val} for {rn} ({chain_id}:{seqnum}) exceeds 8.3f column bounds."
            )
    b_val = float(b_iso) if math.isfinite(b_iso) else 20.0
    b_val = max(-99.99, min(999.99, b_val))
    q_val = float(charge) if math.isfinite(charge) else 0.0
    q_val = max(-9.999, min(9.999, q_val))
    ad = ad_type.strip()[:2] or "C"

    return (
        f"HETATM{serial:5d} {an:<4s} {rn:>3s} {chain_id:1s}{seqnum:4d}{ic:1s}   "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00{b_val:6.2f}    {q_val:+6.3f} {ad:<2s}"
    )


def _het_residues_to_pdbqt_block(
    het_items: list[tuple[str, gemmi.Residue, str]],
    start_serial: int,
    cif_bonds_map: dict[str, list[tuple[str, str, str]]] | None = None,
    cif_charges_map: dict[str, dict[str, int]] | None = None,
    env_heavy_coords: np.ndarray | None = None,
    env_polar_coords: np.ndarray | None = None,
    existing_chains: Iterable[str] | None = None,
    chain_remap_out: dict[str, str] | None = None,
) -> tuple[str, list[str]]:
    """Compile preserved catalytic metals, cofactors, and bridging waters into valid AutoDock4 PDBQT HETATM lines."""
    lines: list[str] = []
    warnings: list[str] = []
    serial = start_serial

    all_chain_names = list(existing_chains or []) + [ch_name for ch_name, _, _ in het_items]
    chain_map, remapped_chains = _build_pdbqt_chain_map(all_chain_names)
    if remapped_chains:
        if chain_remap_out is not None:
            chain_remap_out.update(remapped_chains)
        warnings.append(
            "Remapped multi-character chain ID(s) to collision-free 1-character PDBQT chain IDs: "
            + ", ".join(f"{src}->{dst}" for src, dst in sorted(remapped_chains.items()))
        )

    for ch_name, res, kind in het_items:
        resname = res.name.strip().upper()
        icode = (res.seqid.icode or " ").strip() or " "
        seqnum = int(res.seqid.num)
        pdbqt_chain = chain_map[(ch_name or "").strip()]

        if kind == "metal":
            q, ad_type = PROTECTED_METALS.get(resname, (2.0, resname.capitalize()[:2]))
            for atom in res:
                lines.append(
                    _format_pdbqt_hetatm_line(
                        serial=serial,
                        atom_name=atom.name,
                        resname=resname,
                        chain_id=pdbqt_chain,
                        seqnum=seqnum,
                        icode=icode,
                        x=float(atom.pos.x),
                        y=float(atom.pos.y),
                        z=float(atom.pos.z),
                        b_iso=float(atom.b_iso),
                        charge=q,
                        ad_type=ad_type,
                    )
                )
                serial += 1
            continue

        if kind == "water":
            o_atom = next((a for a in res if a.element.name.upper() == "O"), None)
            h_atoms = [a for a in res if a.element.name.upper() == "H"]
            if o_atom is not None:
                lines.append(
                    _format_pdbqt_hetatm_line(
                        serial=serial,
                        atom_name=o_atom.name,
                        resname="HOH",
                        chain_id=pdbqt_chain,
                        seqnum=seqnum,
                        icode=icode,
                        x=float(o_atom.pos.x),
                        y=float(o_atom.pos.y),
                        z=float(o_atom.pos.z),
                        b_iso=float(o_atom.b_iso),
                        charge=-0.834,
                        ad_type="OA",
                    )
                )
                serial += 1
                if h_atoms:
                    for ha in h_atoms[:2]:
                        lines.append(
                            _format_pdbqt_hetatm_line(
                                serial=serial,
                                atom_name=ha.name,
                                resname="HOH",
                                chain_id=pdbqt_chain,
                                seqnum=seqnum,
                                icode=icode,
                                x=float(ha.pos.x),
                                y=float(ha.pos.y),
                                z=float(ha.pos.z),
                                b_iso=float(ha.b_iso),
                                charge=0.417,
                                ad_type="HD",
                            )
                        )
                        serial += 1
                else:
                    # Synthesize clash-free tetrahedral water hydrogens oriented toward nearby polar acceptors!
                    o_pt = np.array([float(o_atom.pos.x), float(o_atom.pos.y), float(o_atom.pos.z)], dtype=float)
                    h_coords = _synthesize_clash_free_water_hs(o_pt, env_heavy_coords, env_polar_coords)
                    for hi, (hx, hy, hz) in enumerate(h_coords, start=1):
                        lines.append(
                            _format_pdbqt_hetatm_line(
                                serial=serial,
                                atom_name=f"H{hi}",
                                resname="HOH",
                                chain_id=pdbqt_chain,
                                seqnum=seqnum,
                                icode=icode,
                                x=hx,
                                y=hy,
                                z=hz,
                                b_iso=float(o_atom.b_iso),
                                charge=0.417,
                                ad_type="HD",
                            )
                        )
                        serial += 1
            continue

        # Organic/organometallic cofactor (e.g. HEM, FAD, NAD, ATP): perceive aromaticity, Gasteiger charges & polar donor Hs
        cof_lines: list[str] = []
        rd_charges: dict[int, float] = {}
        rd_aromatic: set[int] = set()
        rd_donor_idx: set[int] = set()
        added_polar_hs: list[tuple[str, float, float, float, float]] = []
        try:
            tmp_st = gemmi.Structure()
            tmp_st.add_model(gemmi.Model("1"))
            c = gemmi.Chain(ch_name)
            c.add_residue(res.clone())
            tmp_st[0].add_chain(c)
            rmol = _build_rdkit_mol_from_gemmi_residue(
                res,
                (cif_bonds_map or {}).get(resname),
                (cif_charges_map or {}).get(resname),
                tmp_st.make_pdb_string(),
            )
            if rmol is not None:
                try:
                    Chem.SanitizeMol(rmol)
                    rmol_h = Chem.AddHs(rmol, addCoords=True)
                    AllChem.ComputeGasteigerCharges(rmol_h)
                    conf_h = rmol_h.GetConformer()
                    n_base = rmol.GetNumAtoms()
                    for ai in range(n_base):
                        at = rmol_h.GetAtomWithIdx(ai)
                        val = float(at.GetDoubleProp("_GasteigerCharge"))
                        if np.isfinite(val):
                            rd_charges[ai] = val
                        if at.GetIsAromatic():
                            rd_aromatic.add(ai)
                        if at.GetSymbol() in ("N", "O", "S") and any(nb.GetSymbol() == "H" for nb in at.GetNeighbors()):
                            rd_donor_idx.add(ai)
                    for hi in range(n_base, rmol_h.GetNumAtoms()):
                        hat = rmol_h.GetAtomWithIdx(hi)
                        nbs = list(hat.GetNeighbors())
                        if nbs and nbs[0].GetSymbol() in ("N", "O", "S"):
                            hp = conf_h.GetAtomPosition(hi)
                            hq = float(hat.GetDoubleProp("_GasteigerCharge")) if hat.HasProp("_GasteigerCharge") else 0.25
                            if not np.isfinite(hq):
                                hq = 0.25
                            added_polar_hs.append((f"H{len(added_polar_hs)+1}", float(hp.x), float(hp.y), float(hp.z), hq))
                except Exception as exc:
                    warnings.append(f"Cofactor {resname} ({ch_name}:{seqnum}) fell back to empirical AD4 typing ({exc}).")
        except Exception as exc:
            warnings.append(f"Cofactor {resname} ({ch_name}:{seqnum}) typing fallback ({exc}).")

        if not rd_aromatic and resname in ("HEM", "HEC", "HEA", "HEB"):
            # Porphyrin pyrrole ring carbons (C1A..C4D, CHA..CHD) are aromatic conjugated sp2 in heme cofactors
            for ai, atom in enumerate(res):
                if atom.element.name.upper() == "C" and atom.name.strip().startswith(("C1", "C2", "C3", "C4", "CH")):
                    rd_aromatic.add(ai)

        for ai, atom in enumerate(res):
            el = atom.element.name.upper()
            if el in ("H", "D"):
                continue
            if el in PROTECTED_METALS:
                q, ad_type = PROTECTED_METALS[el]
            elif el == "O":
                q, ad_type = rd_charges.get(ai, -0.35), "OA"
            elif el == "N":
                # Distinguish donor N (with attached H -> 'N') from acceptor N ('NA')
                q = rd_charges.get(ai, -0.20)
                ad_type = "N" if ai in rd_donor_idx else "NA"
            elif el == "S":
                q, ad_type = rd_charges.get(ai, -0.10), "SA"
            elif el == "P":
                q, ad_type = rd_charges.get(ai, 0.50), "P"
            elif el == "C":
                q = rd_charges.get(ai, 0.05)
                ad_type = "A" if ai in rd_aromatic else "C"
            else:
                q, ad_type = rd_charges.get(ai, 0.0), el[:2]
            cof_lines.append(
                _format_pdbqt_hetatm_line(
                    serial=serial,
                    atom_name=atom.name,
                    resname=resname,
                    chain_id=pdbqt_chain,
                    seqnum=seqnum,
                    icode=icode,
                    x=float(atom.pos.x),
                    y=float(atom.pos.y),
                    z=float(atom.pos.z),
                    b_iso=float(atom.b_iso),
                    charge=q,
                    ad_type=ad_type,
                )
            )
            serial += 1
        for hname, hx, hy, hz, hq in added_polar_hs:
            cof_lines.append(
                _format_pdbqt_hetatm_line(
                    serial=serial,
                    atom_name=hname,
                    resname=resname,
                    chain_id=pdbqt_chain,
                    seqnum=seqnum,
                    icode=icode,
                    x=hx,
                    y=hy,
                    z=hz,
                    b_iso=20.0,
                    charge=hq,
                    ad_type="HD",
                )
            )
            serial += 1
        lines.extend(cof_lines)

    return ("\n".join(lines) + "\n") if lines else "", warnings


def _clean_atom_only_pdb(pdb_text: str) -> str:
    """Strip non-standard CRYST1/SCALE/HEADER lines that cause PDB2PQR strict parser errors."""
    kept = [
        ln
        for ln in pdb_text.splitlines()
        if ln.startswith(("ATOM  ", "HETATM", "TER", "END"))
    ]
    if not kept or not kept[-1].startswith("END"):
        kept.append("END")
    return "\n".join(kept) + "\n"


def _protonate_with_pdb2pqr(pdb_text: str, ph: float, *, disable_hbond_flip: bool = False) -> tuple[str, list[str]]:
    """Run real PDB2PQR>=3.0.0 + PROPKA titration at target pH (`disable_hbond_flip` prevents His flips around catalytic metals)."""
    import pdb2pqr

    warnings: list[str] = []
    clean_pdb = _clean_atom_only_pdb(pdb_text)
    with tempfile.TemporaryDirectory(prefix="figdock_p2p_") as td:
        td_p = Path(td)
        in_pdb = td_p / "rec_in.pdb"
        out_pqr = td_p / "rec_out.pqr"
        out_pdb = td_p / "rec_out.pdb"
        in_pdb.write_text(clean_pdb, encoding="utf-8", newline="\n")

        has_propka = importlib.util.find_spec("propka") is not None
        args = ["--ff=AMBER", "--pdb-output", str(out_pdb), "--keep-chain"]
        if disable_hbond_flip:
            # Prevent PDB2PQR H-bond optimizer from 180-deg flipping metal-coordinating HIS rings when HETATM metals are separated!
            args.append("--noopt")
        if has_propka:
            args.extend(["--titration-state-method=propka", f"--with-ph={float(ph):.2f}"])
        args.extend([str(in_pdb), str(out_pqr)])

        pdb2pqr.run_pdb2pqr(args)
        if not out_pdb.exists() or out_pdb.stat().st_size < 100:
            raise RuntimeError("PDB2PQR did not produce a valid protonated PDB output.")
        return out_pdb.read_text(encoding="utf-8", errors="replace"), warnings


_AMBER_TO_STD_AA = {
    "HID": "HIS", "HIE": "HIS", "HIP": "HIS", "HSD": "HIS", "HSE": "HIS", "HSP": "HIS",
    "ASH": "ASP", "GLH": "GLU", "LYN": "LYS", "CYM": "CYS", "CYX": "CYS",
}


def _protonate_with_hydride(pdb_text: str, ph: float) -> tuple[str, list[str]]:
    """Run real Biotite + Hydride pH-aware hydrogen addition."""
    import biotite.structure as struc
    import biotite.structure.io.pdb as b_pdb
    import hydride

    clean_lines: list[str] = []
    for ln in _clean_atom_only_pdb(pdb_text).splitlines():
        if ln.startswith("ATOM  ") and len(ln) >= 20:
            rn = ln[17:20].strip()
            if rn in _AMBER_TO_STD_AA:
                ln = ln[:17] + f"{_AMBER_TO_STD_AA[rn]:>3s}" + ln[20:]
        clean_lines.append(ln)
    clean_pdb = "\n".join(clean_lines) + "\n"

    f = b_pdb.PDBFile.read(io.StringIO(clean_pdb))
    atoms = b_pdb.get_structure(f, model=1, extra_fields=["charge"])
    atoms.bonds = struc.connect_via_residue_names(atoms)
    atoms.set_annotation("charge", hydride.estimate_amino_acid_charges(atoms, ph=float(ph)))
    atoms_h, _ = hydride.add_hydrogen(atoms)
    out_f = b_pdb.PDBFile()
    b_pdb.set_structure(out_f, atoms_h)
    buf = io.StringIO()
    out_f.write(buf)
    return buf.getvalue(), []


def _extract_protonation_table(pdb_text: str) -> list[dict[str, Any]]:
    """Inspect titratable residues (HIS/HID/HIE/HIP, ASP/ASH, GLU/GLH, LYS/LYN, CYS/CYM) after protonation."""
    st = gemmi.read_pdb_string(pdb_text)
    rows: list[dict[str, Any]] = []
    if len(st) == 0:
        return rows
    for chain in st[0]:
        for res in chain:
            rn = res.name.upper()
            if rn not in _TITRATABLE_AA:
                continue
            h_names = sorted(a.name.strip() for a in res if a.element.name == "H")
            state = rn
            if rn == "HIS":
                has_hd1 = any(h in ("HD1", "HND") for h in h_names)
                has_he2 = any(h in ("HE2", "HNE") for h in h_names)
                if has_hd1 and has_he2:
                    state = "HIP (+1)"
                elif has_hd1:
                    state = "HID (delta-H)"
                elif has_he2:
                    state = "HIE (epsilon-H)"
            rows.append(
                {
                    "chain": chain.name,
                    "auth_seq": int(res.seqid.num),
                    "icode": (res.seqid.icode or "").strip(),
                    "res_id": _fmt_res(chain.name, int(res.seqid.num), res.seqid.icode),
                    "resname": rn,
                    "state": state,
                    "hydrogen_count": len(h_names),
                }
            )
    return rows


def _apply_protonation_overrides(st: gemmi.Structure, overrides: dict[str, str]) -> list[dict[str, str]]:
    """Apply explicit user residue protonation overrides (e.g. `A:835 -> HIP`, `A:797 -> CYM`) prior to protonation."""
    applied: list[dict[str, str]] = []
    if not overrides or len(st) == 0:
        return applied
    norm_ov: dict[str, str] = {}
    for k, v in overrides.items():
        target_state = _OVERRIDE_MAP.get(v.strip().upper())
        if target_state is None:
            raise ValueError(f"Unsupported protonation override `{v}` for `{k}`; allowed: {sorted(_OVERRIDE_MAP.keys())}")
        norm_ov[k.strip()] = target_state

    for chain in st[0]:
        for res in chain:
            rid = _fmt_res(chain.name, int(res.seqid.num), res.seqid.icode)
            if rid in norm_ov:
                old = res.name
                res.name = norm_ov[rid]
                applied.append({"res_id": rid, "from": old, "to": res.name})
    return applied


def _enforce_post_protonation_overrides(
    pdb_text: str,
    overrides: dict[str, str],
) -> tuple[str, list[dict[str, str]], list[str]]:
    """Enforce explicit user protonation overrides AFTER PDB2PQR/PROPKA/Hydride and honestly report unadjusted protons."""
    if not overrides:
        return pdb_text, [], []
    st = gemmi.read_pdb_string(pdb_text)
    if len(st) == 0:
        return pdb_text, [], []

    norm_ov: dict[str, str] = {}
    for k, v in overrides.items():
        target = _OVERRIDE_MAP.get(v.strip().upper())
        if target is None:
            raise ValueError(f"Unsupported protonation override `{v}` for `{k}`.")
        norm_ov[k.strip()] = target

    def _add_ring_h(target_res: gemmi.Residue, parent_name: str, h_name: str, opp_a: str, opp_b: str) -> bool:
        if target_res.find_atom(h_name, "*") is not None:
            return True
        p_at = target_res.find_atom(parent_name, "*")
        a_at = target_res.find_atom(opp_a, "*")
        b_at = target_res.find_atom(opp_b, "*")
        if p_at is None or a_at is None or b_at is None:
            return False
        p_v = np.array([p_at.pos.x, p_at.pos.y, p_at.pos.z], dtype=float)
        mid = 0.5 * (
            np.array([a_at.pos.x, a_at.pos.y, a_at.pos.z], dtype=float)
            + np.array([b_at.pos.x, b_at.pos.y, b_at.pos.z], dtype=float)
        )
        vec = p_v - mid
        norm = float(np.linalg.norm(vec))
        if norm < 1e-4:
            return False
        h_pos = p_v + (vec / norm) * 1.01
        hat = gemmi.Atom()
        hat.name = h_name
        hat.element = gemmi.Element("H")
        hat.pos = gemmi.Position(float(h_pos[0]), float(h_pos[1]), float(h_pos[2]))
        hat.occ = 1.0
        hat.b_iso = 20.0
        target_res.add_atom(hat)
        return True

    def _remove_h(target_res: gemmi.Residue, h_names: tuple[str, ...]) -> int:
        removed = 0
        for ai in range(len(target_res) - 1, -1, -1):
            if target_res[ai].name.strip() in h_names:
                del target_res[ai]
                removed += 1
        return removed

    verified: list[dict[str, str]] = []
    warnings: list[str] = []
    for chain in st[0]:
        for res in chain:
            rid = _fmt_res(chain.name, int(res.seqid.num), res.seqid.icode)
            if rid not in norm_ov:
                continue
            want = norm_ov[rid]
            old_name = res.name
            res.name = want

            proton_ok = True
            if want == "HIP":
                ok1 = _add_ring_h(res, "ND1", "HD1", "CG", "CE1")
                ok2 = _add_ring_h(res, "NE2", "HE2", "CD2", "CE1")
                proton_ok = ok1 and ok2
            elif want == "HID":
                ok1 = _add_ring_h(res, "ND1", "HD1", "CG", "CE1")
                _remove_h(res, ("HE2", "HNE"))
                proton_ok = ok1
            elif want == "HIE":
                ok1 = _add_ring_h(res, "NE2", "HE2", "CD2", "CE1")
                _remove_h(res, ("HD1", "HND"))
                proton_ok = ok1
            elif want in ("CYM", "CYX"):
                _remove_h(res, ("HG", "HSG"))
            elif want == "LYN":
                # Neutral deprotonated lysine: remove HZ3 (or trim extra NZ hydrogens) leaving exactly 2 NZ hydrogens
                _remove_h(res, ("HZ3", "HNZ3"))
                hz_indices = [
                    ai
                    for ai, a in enumerate(res)
                    if a.element.name == "H" and a.name.strip().upper().startswith(("HZ", "HNZ"))
                ]
                while len(hz_indices) > 2:
                    del res[hz_indices.pop()]
                proton_ok = len(hz_indices) == 2
            elif want == "ASP":
                _remove_h(res, ("HD2", "HOD2"))
            elif want == "GLU":
                _remove_h(res, ("HE2", "HOE2"))
            elif want == "ASH":
                proton_ok = any(
                    a.element.name == "H" and a.name.strip().upper() in ("HD2", "HOD2", "HD1", "HOD1")
                    for a in res
                )
            elif want == "GLH":
                proton_ok = any(
                    a.element.name == "H" and a.name.strip().upper() in ("HE2", "HOE2", "HE1", "HOE1")
                    for a in res
                )
            elif want == "LYS":
                hz_count = sum(
                    1
                    for a in res
                    if a.element.name == "H" and a.name.strip().upper().startswith(("HZ", "HNZ"))
                )
                proton_ok = hz_count == 3
            elif want == "CYS":
                proton_ok = any(
                    a.element.name == "H" and a.name.strip().upper() in ("HG", "HSG")
                    for a in res
                )

            if proton_ok:
                verified.append(
                    {
                        "res_id": rid,
                        "from": old_name,
                        "to": want,
                        "status": "enforced",
                        "enforced_post_propka": "true",
                    }
                )
            else:
                verified.append(
                    {
                        "res_id": rid,
                        "from": old_name,
                        "to": want,
                        "status": "renamed_only_proton_not_adjusted",
                        "enforced_post_propka": "false",
                    }
                )
                warnings.append(
                    f"Protonation override `{rid} -> {want}` renamed residue only; sidechain proton could not be "
                    "automatically adjusted by the active protonation backend (`renamed_only_proton_not_adjusted`)."
                )

    return st.make_pdb_string(), verified, warnings


def _try_pdbfixer_repair(pdb_text: str) -> tuple[str, bool, str | None]:
    """Invoke genuine `pdbfixer` (MIT) when installed to repair missing heavy atoms & terminal caps."""
    if importlib.util.find_spec("pdbfixer") is None:
        return pdb_text, False, None
    try:
        from openmm.app import PDBFile
        from pdbfixer import PDBFixer

        fixer = PDBFixer(pdbfile=io.StringIO(pdb_text))
        fixer.findMissingResidues()
        fixer.missingResidues = {}  # Do not hallucinate giant missing loops silently
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        buf = io.StringIO()
        PDBFile.writeFile(fixer.topology, fixer.positions, buf, keepIds=True)
        return buf.getvalue(), True, None
    except Exception as exc:
        return pdb_text, False, f"PDBFixer repair skipped ({exc})."


def _try_reduce_protonate(
    reduce_bin: Path,
    pdb_text: str,
    *,
    disable_hbond_flip: bool = False,
) -> tuple[str | None, str | None]:
    """Invoke external MolProbity Reduce (Apache-2.0) binary (`shell=False`) when installed."""
    with tempfile.TemporaryDirectory(prefix="figdock_reduce_") as td:
        in_p = Path(td) / "in.pdb"
        in_p.write_text(_clean_atom_only_pdb(pdb_text), encoding="utf-8", newline="\n")
        argv = [str(reduce_bin), "-NOFLIP" if disable_hbond_flip else "-BUILD", "-Quiet", str(in_p)]
        proc = run_safe_subprocess(argv, timeout_s=120)
        if proc.returncode in (0, 1) and len(proc.stdout) > 200 and "ATOM" in proc.stdout:
            return proc.stdout, None
        return None, f"Reduce failed (exit {proc.returncode})."


def prepare_receptor(
    *,
    receptor_input: str | Path,
    output_dir: str | Path,
    ph: float = 7.4,
    keep_chains: list[str] | None = None,
    keep_metals: bool = True,
    keep_cofactors: bool = True,
    keep_bridge_waters: bool = False,
    bridge_water_cutoff_a: float = 5.0,
    exclude_resnames: list[str] | None = None,
    protonation_method: Literal["auto", "pdb2pqr", "hydride", "reduce"] = "auto",
    protonation_overrides: dict[str, str] | None = None,
    flex_residues: list[str] | None = None,
    strict_metal_qc: bool = False,
) -> dict[str, Any]:
    """Run full PrepWizard-grade receptor cleaning, metal/cofactor protection, pH protonation & Meeko PDBQT export."""
    out_dir = validate_safe_path(output_dir, allow_dir=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_str = str(receptor_input).strip()
    if _PDB_ID_RE.match(raw_str) and not Path(raw_str).exists():
        src_path = _fetch_rcsb_cif(raw_str, out_dir)
    else:
        src_path = validate_safe_path(receptor_input, must_exist=True, allowed_suffixes={".cif", ".mmcif", ".pdb"})

    st = gemmi.read_structure(str(src_path))
    if len(st) == 0:
        raise ValueError(f"Structure `{src_path.name}` contains no coordinate models.")
    cif_bonds_map, cif_charges_map = _parse_cif_chem_comp_bonds(src_path)

    model_count = len(st)
    while len(st) > 1:
        del st[len(st) - 1]
    model = st[0]

    # 1. Resolve altlocs cleanly before linting & filtering
    altloc_events = _resolve_altlocs_inplace(model)
    lint_report = _run_struct_lint(model)

    keep_chain_set = {c.strip() for c in keep_chains if c.strip()} if keep_chains else None
    extra_exclude = {r.strip().upper() for r in (exclude_resnames or []) if r.strip()}

    diff_kept: dict[str, list[dict[str, Any]]] = {"chains": [], "metals": [], "cofactors": [], "bridge_waters": []}
    diff_removed: dict[str, list[dict[str, Any]]] = {"chains": [], "buffers": [], "ligands": [], "waters_count": []}

    extracted_ligands: list[ExtractedLigand] = []
    preserved_hets: list[tuple[str, gemmi.Residue, str]] = []
    candidate_waters: list[tuple[str, gemmi.Residue]] = []
    polar_prot_pts: list[list[float]] = []

    # Build polymer-only structure for protonation + Meeko Polymer compilation
    poly_st = gemmi.Structure()
    poly_st.name = st.name or src_path.stem
    poly_st.cell = st.cell
    poly_st.add_model(gemmi.Model("1"))
    poly_model = poly_st[0]

    waters_removed_total = 0

    for chain in model:
        if keep_chain_set is not None and chain.name not in keep_chain_set:
            diff_removed["chains"].append({"chain": chain.name, "residue_count": len(chain)})
            continue

        poly_chain = gemmi.Chain(chain.name)
        aa_count = 0

        for res in chain:
            rname = res.name.upper()
            rid = _fmt_res(chain.name, int(res.seqid.num), res.seqid.icode)
            info = gemmi.find_tabulated_residue(rname)

            if res.is_water() or rname in ("HOH", "WAT", "DOD"):
                if keep_bridge_waters:
                    candidate_waters.append((chain.name, res.clone()))
                else:
                    waters_removed_total += 1
                continue

            if info.is_amino_acid() or info.is_nucleic_acid():
                # Strip pre-existing experimental Hs before fresh pH protonation
                clean_res = res.clone()
                for ai in range(len(clean_res) - 1, -1, -1):
                    if clean_res[ai].element.name in ("H", "D"):
                        del clean_res[ai]
                for atom in clean_res:
                    if atom.element.name in ("N", "O", "S"):
                        polar_prot_pts.append([float(atom.pos.x), float(atom.pos.y), float(atom.pos.z)])
                poly_chain.add_residue(clean_res)
                aa_count += 1
                continue

            # Explicit user exclusions take precedence
            if rname in extra_exclude:
                diff_removed["buffers"].append({"res_id": rid, "resname": rname, "reason": "user_excluded"})
                continue

            # Explicit catalytic metal protection
            if rname in PROTECTED_METALS:
                if keep_metals:
                    preserved_hets.append((chain.name, res.clone(), "metal"))
                    diff_kept["metals"].append({"res_id": rid, "resname": rname})
                else:
                    diff_removed["buffers"].append({"res_id": rid, "resname": rname, "reason": "metals_disabled"})
                continue

            # Explicit core cofactor protection
            if rname in PROTECTED_COFACTORS:
                if keep_cofactors:
                    preserved_hets.append((chain.name, res.clone(), "cofactor"))
                    diff_kept["cofactors"].append({"res_id": rid, "resname": rname, "heavy_atoms": len(res)})
                    for atom in res:
                        if atom.element.name in ("N", "O"):
                            polar_prot_pts.append([float(atom.pos.x), float(atom.pos.y), float(atom.pos.z)])
                else:
                    diff_removed["buffers"].append({"res_id": rid, "resname": rname, "reason": "cofactors_disabled"})
                continue

            # Crystallization buffer/detergent/salt filtering
            if rname in CRYSTALLIZATION_BUFFERS:
                diff_removed["buffers"].append({"res_id": rid, "resname": rname, "reason": "crystallization_buffer"})
                continue

            # Co-crystallized organic ligand (>= 6 heavy atoms): extract to native SDF/PDB and remove from receptor pocket
            heavy_cnt = sum(1 for a in res if a.element.name not in ("H", "D"))
            if heavy_cnt >= 6:
                ext = _extract_ligand_to_files(
                    chain.name,
                    res,
                    out_dir,
                    st,
                    cif_bonds_map=cif_bonds_map,
                    cif_charges_map=cif_charges_map,
                )
                extracted_ligands.append(ext)
                diff_removed["ligands"].append({"res_id": rid, "resname": rname, "heavy_atoms": heavy_cnt, "extracted_sdf": ext.sdf_path})
            else:
                diff_removed["buffers"].append({"res_id": rid, "resname": rname, "reason": "small_hetatm_lt6"})

        if aa_count > 0:
            poly_model.add_chain(poly_chain)
            diff_kept["chains"].append({"chain": chain.name, "polymer_residues": aa_count})

    if len(poly_model) == 0:
        raise ValueError(f"No polymer protein/nucleic chains remained in {src_path.name} after filtering.")

    # Optional pocket-bridging waters near primary extracted ligand
    ref_lig_pts: np.ndarray | None = None
    if extracted_ligands:
        prim = max(extracted_ligands, key=lambda x: x.heavy_atom_count)
        lst = gemmi.read_structure(prim.pdb_path)
        lpts = [[float(a.pos.x), float(a.pos.y), float(a.pos.z)] for c in lst[0] for r in c for a in r if a.element.name not in ("H", "D")]
        if lpts:
            ref_lig_pts = np.asarray(lpts, dtype=float)

    if keep_bridge_waters and candidate_waters:
        kept_w = _select_bridge_waters(
            candidate_waters,
            np.asarray(polar_prot_pts, dtype=float) if polar_prot_pts else np.zeros((0, 3)),
            ref_lig_pts,
            cutoff_a=bridge_water_cutoff_a,
        )
        waters_removed_total += len(candidate_waters) - len(kept_w)
        for ch_name, wres in kept_w:
            preserved_hets.append((ch_name, wres, "water"))
            diff_kept["bridge_waters"].append(
                {"res_id": _fmt_res(ch_name, int(wres.seqid.num), wres.seqid.icode), "resname": "HOH"}
            )

    diff_removed["waters_count"] = [{"removed_waters": waters_removed_total}]

    # Compute ONE unified collision-free 1-character chain map across ALL kept polymer + HETATM chains
    # BEFORE PDB export, protonation, Meeko compilation, and HETATM PDBQT writing!
    prep_warnings: list[str] = []
    kept_chain_names = [ch.name for ch in poly_model] + [ch_name for ch_name, _, _ in preserved_hets]
    unified_chain_map, pdbqt_chain_remap = _build_pdbqt_chain_map(kept_chain_names)
    if pdbqt_chain_remap:
        for ch in poly_model:
            ch.name = unified_chain_map[(ch.name or "").strip()]
        preserved_hets = [
            (unified_chain_map[(ch_name or "").strip()], hres, kind)
            for ch_name, hres, kind in preserved_hets
        ]
        for ch_entry in diff_kept["chains"]:
            orig_ch = str(ch_entry["chain"]).strip()
            mapped_ch = unified_chain_map.get(orig_ch, orig_ch)
            if mapped_ch != orig_ch:
                ch_entry["original_chain"] = orig_ch
                ch_entry["chain"] = mapped_ch
        for bucket_key in ("metals", "cofactors", "bridge_waters"):
            for entry in diff_kept[bucket_key]:
                orig_rid = str(entry["res_id"])
                mapped_rid = _remap_residue_selector(orig_rid, unified_chain_map)
                if mapped_rid != orig_rid:
                    entry["original_res_id"] = orig_rid
                    entry["res_id"] = mapped_rid
        prep_warnings.append(
            "Remapped multi-character chain ID(s) to collision-free 1-character PDB/PDBQT chain IDs: "
            + ", ".join(f"{src}->{dst}" for src, dst in sorted(pdbqt_chain_remap.items()))
        )

    remapped_user_overrides: dict[str, str] = {}
    for raw_k, raw_v in (protonation_overrides or {}).items():
        remapped_user_overrides[_remap_residue_selector(raw_k, unified_chain_map)] = raw_v

    # Automatically protect ALL preserved catalytic metals & metal-bearing cofactors from HIS/ASN/GLN H-bond flips!
    has_preserved_metal = any(
        kind == "metal"
        or (kind == "cofactor" and any(a.element.name.upper() in PROTECTED_METALS for a in hres))
        for _ch, hres, kind in preserved_hets
    )
    metal_auto_ov, metal_lock_records = _detect_metal_coordinated_overrides(poly_model, preserved_hets)
    effective_overrides = {**metal_auto_ov, **remapped_user_overrides}
    _apply_protonation_overrides(poly_st, effective_overrides)

    has_pdb2pqr = importlib.util.find_spec("pdb2pqr") is not None
    has_propka = importlib.util.find_spec("propka") is not None
    has_hydride = importlib.util.find_spec("hydride") is not None
    has_pdbfixer = importlib.util.find_spec("pdbfixer") is not None
    reduce_bin = resolve_executable(["reduce"], env_var="FIGDOCK_REDUCE_BIN", allowed_basenames={"reduce"})

    poly_pdb_raw = poly_st.make_pdb_string()
    if has_preserved_metal:
        prep_warnings.append(
            "Preserved catalytic/cofactor metal(s) detected: enabled `--noopt`/`-NOFLIP` during protonation to prevent "
            "metal-coordinating HIS/ASN/GLN ring flips while preserving PROPKA pKa titration."
        )

    pdbfixer_invoked = False
    if has_pdbfixer and lint_report["missing_heavy_residues"]:
        poly_pdb_raw, pdbfixer_invoked, pfx_err = _try_pdbfixer_repair(poly_pdb_raw)
        if pfx_err:
            prep_warnings.append(pfx_err)

    protonated_pdb: str | None = None
    active_protonation = "none"
    reduce_invoked = False

    if protonation_method == "reduce" and reduce_bin is not None:
        red_pdb, red_err = _try_reduce_protonate(reduce_bin, poly_pdb_raw, disable_hbond_flip=has_preserved_metal)
        if red_pdb is not None:
            protonated_pdb = red_pdb
            active_protonation = "reduce"
            reduce_invoked = True
        elif red_err:
            prep_warnings.append(red_err)

    if protonated_pdb is None and protonation_method in ("auto", "pdb2pqr") and has_pdb2pqr:
        try:
            protonated_pdb, p_warns = _protonate_with_pdb2pqr(
                poly_pdb_raw,
                ph=ph,
                disable_hbond_flip=has_preserved_metal,
            )
            prep_warnings.extend(p_warns)
            active_protonation = "pdb2pqr+propka" if has_propka else "pdb2pqr"
        except Exception as exc:
            prep_warnings.append(f"PDB2PQR failed ({exc}); falling back to Hydride.")

    if protonated_pdb is None and protonation_method in ("auto", "hydride") and has_hydride:
        try:
            protonated_pdb, h_warns = _protonate_with_hydride(poly_pdb_raw, ph=ph)
            prep_warnings.extend(h_warns)
            active_protonation = "hydride"
        except Exception as exc:
            prep_warnings.append(f"Hydride protonation failed ({exc}).")

    if protonated_pdb is None and reduce_bin is not None:
        red_pdb, red_err = _try_reduce_protonate(reduce_bin, poly_pdb_raw, disable_hbond_flip=has_preserved_metal)
        if red_pdb is not None:
            protonated_pdb = red_pdb
            active_protonation = "reduce"
            reduce_invoked = True

    if protonated_pdb is None:
        raise RuntimeError(
            "No receptor protonation engine succeeded (install `[prep]` extra: `pdb2pqr>=3.0.0` / `hydride>=1.2.0`). "
            f"Details: {'; '.join(prep_warnings)}"
        )

    # Re-enforce explicit user + metal-coordinating overrides AFTER PROPKA/Hydride!
    protonated_pdb, applied_overrides, override_warnings = _enforce_post_protonation_overrides(
        protonated_pdb, effective_overrides
    )
    prep_warnings.extend(override_warnings)
    protonation_table = _extract_protonation_table(protonated_pdb)

    # 3. Merge preserved metals, cofactors, and bridging waters back into clean CIF & PDB
    clean_st = gemmi.read_pdb_string(protonated_pdb)
    clean_st.name = poly_st.name
    clean_st.cell = poly_st.cell
    clean_model = clean_st[0]

    for ch_name, hres, _kind in preserved_hets:
        target_chain = clean_model.find_chain(ch_name)
        if target_chain is None:
            clean_model.add_chain(gemmi.Chain(ch_name))
            target_chain = clean_model.find_chain(ch_name)
        target_chain.add_residue(hres.clone())

    clean_pdb_path = out_dir / "receptor_clean.pdb"
    clean_cif_path = out_dir / "receptor_clean.cif"
    clean_st.write_pdb(str(clean_pdb_path))
    clean_st.make_mmcif_document().write_file(str(clean_cif_path))

    # General-purpose metalloenzyme coordination geometry QC on the cleaned receptor (zero PDB ID hardcoding)
    metal_coord_audit = audit_metal_coordination(clean_st)
    for m_center in metal_coord_audit["centers"]:
        for al in m_center["alerts"]:
            prep_warnings.append(f"[Metal QC {al['severity']}] {al['message']}")
    if strict_metal_qc and metal_coord_audit["red_alert_count"] > 0:
        red_msgs = [
            al["message"]
            for c in metal_coord_audit["centers"]
            for al in c["alerts"]
            if al["severity"] == "RED"
        ]
        raise ValueError(
            f"strict_metal_qc=True rejected receptor due to {metal_coord_audit['red_alert_count']} RED metal QC alert(s): "
            + "; ".join(red_msgs)
        )

    # 4. Compile receptor rigid (+ optional flexible sidechains) PDBQT via unmodified Meeko wheel
    # Normalize AMBER protonation names (HID/HIE/HIP/ASH/GLH/CYM/CYX/LYN) if needed for Meeko templates
    poly = meeko.Polymer.from_pdb_string(protonated_pdb, allow_bad_res=True)
    ignored = list(poly.get_ignored_monomers().keys())
    if ignored:
        prep_warnings.append(f"Meeko ignored {len(ignored)} incomplete/non-standard polymer residue(s): {ignored[:8]}")

    mk_prep = meeko.MoleculePreparation()
    poly.parameterize(mk_prep)

    flex_applied: list[str] = []
    if flex_residues:
        for fr in flex_residues:
            token = _remap_residue_selector(fr, unified_chain_map)
            if not token:
                continue
            try:
                poly.flexibilize_sidechain(token, mk_prep)
                flex_applied.append(token)
            except Exception as exc:
                prep_warnings.append(f"Could not make sidechain `{token}` flexible in Meeko: {exc}")

    rigid_pdbqt, flex_pdbqt = meeko.PDBQTWriterLegacy.write_string_from_polymer(poly)
    if not rigid_pdbqt or not rigid_pdbqt.strip():
        raise RuntimeError("Meeko failed to generate rigid receptor PDBQT.")

    # Append preserved catalytic metals, cofactors, and bridging waters directly to rigid_pdbqt (ZERO silent stripping!)
    atom_lines = [ln for ln in rigid_pdbqt.splitlines() if ln.startswith(("ATOM", "HETATM"))]
    env_heavy = np.asarray(
        [[float(a.pos.x), float(a.pos.y), float(a.pos.z)] for c in clean_model for r in c if not r.is_water() for a in r if a.element.name not in ("H", "D")],
        dtype=float,
    ) if len(clean_model) > 0 else np.zeros((0, 3))
    env_polar = np.asarray(polar_prot_pts, dtype=float) if polar_prot_pts else np.zeros((0, 3))
    existing_chain_names = [c.name for c in poly_model] + [c.name for c in clean_model]
    het_block, het_warns = _het_residues_to_pdbqt_block(
        preserved_hets,
        start_serial=len(atom_lines) + 1,
        cif_bonds_map=cif_bonds_map,
        cif_charges_map=cif_charges_map,
        env_heavy_coords=env_heavy,
        env_polar_coords=env_polar,
        existing_chains=existing_chain_names,
        chain_remap_out=pdbqt_chain_remap,
    )
    prep_warnings.extend(het_warns)
    if het_block:
        rigid_pdbqt = rigid_pdbqt.rstrip("\n") + "\nTER\n" + het_block

    rigid_pdbqt_path = out_dir / "receptor_rigid.pdbqt"
    rigid_pdbqt_path.write_text(rigid_pdbqt, encoding="utf-8", newline="\n")

    flex_pdbqt_path: Path | None = None
    if flex_pdbqt and flex_pdbqt.strip():
        flex_pdbqt_path = out_dir / "receptor_flex.pdbqt"
        flex_pdbqt_path.write_text(flex_pdbqt, encoding="utf-8", newline="\n")

    diff_report = {
        "source_file": str(src_path),
        "pdb_name": clean_st.name,
        "models_in_source": model_count,
        "selected_model": 0,
        "ph": float(ph),
        "protonation_method_used": active_protonation,
        "metal_coordinated_locks": metal_lock_records,
        "metal_coordination_audit": metal_coord_audit,
        "applied_protonation_overrides": applied_overrides,
        "altlocs_resolved": altloc_events,
        "struct_lint": lint_report,
        "kept": diff_kept,
        "removed": diff_removed,
        "extracted_ligands": [x.to_dict() for x in extracted_ligands],
        "protonation_table": protonation_table,
        "flex_residues_applied": flex_applied,
        "pdbqt_chain_remap": pdbqt_chain_remap,
        "meeko_valid_monomers": len(poly.get_valid_monomers()),
        "meeko_ignored_monomers": ignored,
        "backends": {
            "gemmi": {"installed": True, "invoked": True, "license": "MPL-2.0 (unmodified wheel)"},
            "meeko": {
                "installed": True,
                "invoked": True,
                "version": getattr(meeko, "__version__", "unknown"),
                "license": "LGPL-2.1 (unmodified wheel)",
            },
            "pdb2pqr": {"installed": has_pdb2pqr, "invoked": active_protonation.startswith("pdb2pqr"), "license": "BSD-3-Clause"},
            "propka": {"installed": has_propka, "invoked": active_protonation == "pdb2pqr+propka", "license": "LGPL-2.1 (unmodified wheel)"},
            "hydride": {"installed": has_hydride, "invoked": active_protonation == "hydride", "license": "BSD-3-Clause"},
            "pdbfixer": {"installed": has_pdbfixer, "invoked": pdbfixer_invoked, "license": "MIT"},
            "reduce": {"installed": reduce_bin is not None, "invoked": reduce_invoked, "license": "Apache-2.0"},
        },
        "outputs": {
            "receptor_clean_cif": str(clean_cif_path),
            "receptor_clean_pdb": str(clean_pdb_path),
            "receptor_rigid_pdbqt": str(rigid_pdbqt_path),
            "receptor_flex_pdbqt": str(flex_pdbqt_path) if flex_pdbqt_path else None,
        },
        "warnings": prep_warnings,
    }
    diff_path = out_dir / "prep_diff_report.json"
    diff_path.write_text(json.dumps(diff_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    diff_report["diff_report_path"] = str(diff_path)
    return diff_report
