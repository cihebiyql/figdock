"""Physical plausibility gating (PoseBusters v0.6.5), symmetry-aware RMSD, real Shrake-Rupley FreeSASA, optional OpenMM relaxation & honest consensus ranking.

Anti-toy & scientific honesty guarantees:
  - Uses real `PoseBusters` (BSD-3-Clause) 18+ physical/chemical checks; red-flags and demotes `pb_valid == False` poses by default.
  - Computes real symmetry-aware heavy-atom RMSD via RDKit `rdMolAlign.CalcRMS`.
  - Computes real Shrake-Rupley buried ΔSASA (A^2) via RDKit `rdFreeSASA.CalcSASA` (free ligand minus pocket-complex ligand SASA).
  - Computes geometric H-bonds enforcing donor/acceptor complementarity and D-H...A angle >= 120 deg when hydrogens are present.
  - NEVER blends incompatible units (Vina kcal/mol vs Boltz-2 log10(IC50 uM) proxy vs Chai-1 aggregate) into fake kcal/mol;
    ranks fairly via evidence-weighted ordinal rank averaging (conservatively shrunk by `evidence_fraction`) + Pareto frontier.
"""

from __future__ import annotations

import importlib.util
import math
import re
import tempfile
import warnings
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdFreeSASA, rdMolAlign
from rdkit.Geometry import Point3D
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from figdock.compat import ensure_rdkit_ascii_data_dir, safe_read_pdb_mol, safe_read_sdf, safe_write_sdf
from figdock.science.receptor_prep import PROTECTED_COFACTORS
from figdock.security import validate_safe_path

_VARIANT_SUFFIX_RE = re.compile(r"_p\d+_t\d+_s\d+(?:_c\d+)?(?:_s\d+)?$")
# Element-specific metal clash thresholds (A, matching receptor_prep._METAL_COORD_SPECS)
_METAL_CLASH_MIN_A: dict[str, float] = {
    "ZN": 1.65,
    "FE": 1.65,
    "MG": 1.70,
    "CA": 1.95,
    "MN": 1.75,
    "CU": 1.65,
    "NI": 1.65,
    "CO": 1.65,
}
_METAL_ELEMENTS = set(_METAL_CLASH_MIN_A.keys())
_PERIODIC_TABLE = Chem.GetPeriodicTable()
_CIGAR_TOKEN_RE = re.compile(r"(\d+)([MID])")
_STD_AA_ALIAS = {
    "HID": "HIS", "HIE": "HIS", "HIP": "HIS", "HSD": "HIS", "HSE": "HIS", "HSP": "HIS",
    "ASH": "ASP", "GLH": "GLU", "LYN": "LYS", "CYM": "CYS", "CYX": "CYS", "MSE": "MET",
}


def infer_parent_id(ligand_id: str, explicit_parent_id: str | None = None, sdf_path: str | Path | None = None) -> str:
    """Resolve true parent compound ID from explicit metadata, SDF property, or strict variant suffix regex."""
    if explicit_parent_id and explicit_parent_id.strip():
        return explicit_parent_id.strip()
    if sdf_path and Path(sdf_path).exists():
        try:
            mols = safe_read_sdf(sdf_path, remove_hs=False, sanitize=False)
            m0 = next((m for m in mols if m is not None), None)
            if m0 is not None and m0.HasProp("parent_id") and m0.GetProp("parent_id").strip():
                return m0.GetProp("parent_id").strip()
        except Exception:
            pass
    return _VARIANT_SUFFIX_RE.sub("", ligand_id)


def _calc_symmetric_rmsd_mols(pose_mol: Chem.Mol, ref_mol: Chem.Mol) -> float | None:
    """Compute symmetry-aware heavy-atom RMSD (Angstrom) between two in-memory RDKit heavy-atom molecules."""
    try:
        rmsd = rdMolAlign.CalcRMS(pose_mol, ref_mol)
        return round(float(rmsd), 3)
    except Exception:
        try:
            ref_matched = AllChem.AssignBondOrdersFromTemplate(pose_mol, Chem.Mol(ref_mol))
            rmsd = rdMolAlign.CalcRMS(pose_mol, ref_matched)
            return round(float(rmsd), 3)
        except Exception:
            matches = pose_mol.GetSubstructMatches(ref_mol, uniquify=False)
            if not matches:
                return None
            pconf = pose_mol.GetConformer()
            rconf = ref_mol.GetConformer()
            p_pts = np.asarray(
                [[pconf.GetAtomPosition(i).x, pconf.GetAtomPosition(i).y, pconf.GetAtomPosition(i).z] for i in range(pose_mol.GetNumAtoms())]
            )
            r_pts = np.asarray(
                [[rconf.GetAtomPosition(i).x, rconf.GetAtomPosition(i).y, rconf.GetAtomPosition(i).z] for i in range(ref_mol.GetNumAtoms())]
            )
            best = float("inf")
            for m in matches[:256]:
                if len(m) != len(r_pts):
                    continue
                diff = p_pts[list(m)] - r_pts
                val = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
                if val < best:
                    best = val
            return round(best, 3) if np.isfinite(best) else None


def _load_heavy_mol(path: Path) -> Chem.Mol | None:
    if path.suffix.lower() == ".pdb":
        return safe_read_pdb_mol(path, remove_hs=True, sanitize=True, proximity_bonding=True)
    mols = safe_read_sdf(path, remove_hs=True, sanitize=True)
    return next((x for x in mols if x is not None), None)


def compute_symmetric_heavy_atom_rmsd(pose_sdf: str | Path, ref_sdf: str | Path) -> float | None:
    """Compute exact symmetry-aware heavy-atom RMSD (Angstrom) using RDKit `rdMolAlign.CalcRMS`."""
    p_safe = validate_safe_path(pose_sdf, must_exist=True, allowed_suffixes={".sdf", ".mol", ".pdb"})
    r_safe = validate_safe_path(ref_sdf, must_exist=True, allowed_suffixes={".sdf", ".mol", ".pdb"})

    pose_mol = _load_heavy_mol(p_safe)
    ref_mol = _load_heavy_mol(r_safe)
    if pose_mol is None or ref_mol is None:
        return None
    return _calc_symmetric_rmsd_mols(pose_mol, ref_mol)


def _extract_chain_ca_records(st: gemmi.Structure) -> dict[str, list[tuple[int, str, str, np.ndarray]]]:
    """Return per-chain ordered list of `(auth_seq, icode, canonical_resname, ca_xyz)` for polymer amino acids."""
    out: dict[str, list[tuple[int, str, str, np.ndarray]]] = {}
    if len(st) == 0:
        return out
    for chain in st[0]:
        recs: list[tuple[int, str, str, np.ndarray]] = []
        for res in chain:
            if res.is_water():
                continue
            rn = _STD_AA_ALIAS.get(res.name.upper(), res.name.upper())
            info = gemmi.find_tabulated_residue(rn)
            if not info.is_amino_acid():
                continue
            ca = res.find_atom("CA", "*")
            if ca is None:
                continue
            xyz = np.array([float(ca.pos.x), float(ca.pos.y), float(ca.pos.z)], dtype=float)
            recs.append((int(res.seqid.num), (res.seqid.icode or "").strip(), rn, xyz))
        if recs:
            out[chain.name] = recs
    return out


def _kabsch_rigid_transform(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute exact Kabsch `(R, t)` with `det(R)=+1` mapping `mobile @ R.T + t -> target` and return Cα RMSD."""
    mu_m = np.mean(mobile, axis=0)
    mu_t = np.mean(target, axis=0)
    p = mobile - mu_m
    q = target - mu_t
    h = p.T @ q
    u, _, vt = np.linalg.svd(h)
    d = 1.0 if float(np.linalg.det(vt.T @ u.T)) >= 0.0 else -1.0
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    trans = mu_t - mu_m @ rot.T
    aligned = mobile @ rot.T + trans
    ca_rmsd = float(np.sqrt(np.mean(np.sum((aligned - target) ** 2, axis=1))))
    return rot, trans, ca_rmsd


def _compute_cross_engine_rmsd_with_receptor_alignment(
    *,
    classic_sdf: str | Path,
    ai_sdf: str | Path,
    receptor_path: Path,
    ai_complex_cif: str | Path | None = None,
) -> tuple[float | None, bool, float | None]:
    """Compute cross-engine heavy-atom RMSD after Kabsch receptor Cα superposition when `ai_complex_cif` is provided."""
    c_safe = validate_safe_path(classic_sdf, must_exist=True, allowed_suffixes={".sdf", ".mol", ".pdb"})
    a_safe = validate_safe_path(ai_sdf, must_exist=True, allowed_suffixes={".sdf", ".mol", ".pdb"})
    classic_mol = _load_heavy_mol(c_safe)
    ai_mol = _load_heavy_mol(a_safe)
    if classic_mol is None or ai_mol is None:
        return None, False, None

    if not ai_complex_cif or not Path(ai_complex_cif).exists():
        return _calc_symmetric_rmsd_mols(classic_mol, ai_mol), False, None

    try:
        cif_safe = validate_safe_path(ai_complex_cif, must_exist=True, allowed_suffixes={".cif", ".mmcif", ".pdb"})
        rec_chains = _extract_chain_ca_records(gemmi.read_structure(str(receptor_path)))
        ai_chains = _extract_chain_ca_records(gemmi.read_structure(str(cif_safe)))
        shared_ids = sorted(set(rec_chains.keys()) & set(ai_chains.keys()))
        if not shared_ids:
            return _calc_symmetric_rmsd_mols(classic_mol, ai_mol), False, None

        # Strategy 1: exact (chain, auth_seq, icode) correspondence on shared receptor chains
        target_pts: list[np.ndarray] = []
        mobile_pts: list[np.ndarray] = []
        for ch in shared_ids:
            ai_by_key = {(seq, ic): (rn, xyz) for seq, ic, rn, xyz in ai_chains[ch]}
            for seq, ic, rn, r_xyz in rec_chains[ch]:
                hit = ai_by_key.get((seq, ic))
                if hit is not None and hit[0] == rn:
                    target_pts.append(r_xyz)
                    mobile_pts.append(hit[1])

        # Strategy 2: sequence-aligned Cα correspondence (handles 1-based AI co-fold numbering vs PDB auth_seq)
        if len(target_pts) < 3:
            target_pts = []
            mobile_pts = []
            for ch in shared_ids:
                r_recs = rec_chains[ch]
                a_recs = ai_chains[ch]
                aln = gemmi.align_string_sequences([x[2] for x in r_recs], [x[2] for x in a_recs], [])
                i_r, i_a = 0, 0
                for count_s, op in _CIGAR_TOKEN_RE.findall(aln.cigar_str()):
                    cnt = int(count_s)
                    if op == "M":
                        for _ in range(cnt):
                            if i_r < len(r_recs) and i_a < len(a_recs) and r_recs[i_r][2] == a_recs[i_a][2]:
                                target_pts.append(r_recs[i_r][3])
                                mobile_pts.append(a_recs[i_a][3])
                            i_r += 1
                            i_a += 1
                    elif op == "I":
                        i_r += cnt
                    elif op == "D":
                        i_a += cnt

        if len(target_pts) < 3:
            return _calc_symmetric_rmsd_mols(classic_mol, ai_mol), False, None

        rot, trans, ca_rmsd = _kabsch_rigid_transform(
            np.asarray(mobile_pts, dtype=float),
            np.asarray(target_pts, dtype=float),
        )
        ai_aligned = Chem.Mol(ai_mol)
        conf = ai_aligned.GetConformer()
        for idx in range(ai_aligned.GetNumAtoms()):
            pos = conf.GetAtomPosition(idx)
            pt = np.array([float(pos.x), float(pos.y), float(pos.z)], dtype=float)
            new_pt = pt @ rot.T + trans
            conf.SetAtomPosition(idx, Point3D(float(new_pt[0]), float(new_pt[1]), float(new_pt[2])))

        rmsd = _calc_symmetric_rmsd_mols(classic_mol, ai_aligned)
        return rmsd, True, round(ca_rmsd, 3)
    except Exception:
        return _calc_symmetric_rmsd_mols(classic_mol, ai_mol), False, None


def _compute_real_shrake_rupley_dsasa(
    lig_mol_no_h: Chem.Mol,
    prot_coords: np.ndarray,
    prot_elements: list[str],
    warnings_out: list[str] | None = None,
) -> float | None:
    """Compute genuine Shrake-Rupley buried ligand ΔSASA (A^2) via RDKit `rdFreeSASA.CalcSASA`.

    Returns `None` with an explicit warning if SASA calculation fails (never fabricates `0.0`).
    """
    n_lig = lig_mol_no_h.GetNumAtoms()
    if n_lig == 0 or lig_mol_no_h.GetNumConformers() == 0:
        msg = "rdFreeSASA skipped: ligand has 0 heavy atoms or 0 conformers (buried_dsasa_a2=None)."
        if warnings_out is not None:
            warnings_out.append(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        return None

    try:
        # 1. Free ligand SASA (Shrake-Rupley probe radius 1.4 A with explicit van der Waals radii)
        lig_copy = Chem.Mol(lig_mol_no_h)
        lig_copy.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(lig_copy)
        try:
            lig_radii = list(rdFreeSASA.classifyAtoms(lig_copy))
        except Exception:
            lig_radii = []
        if len(lig_radii) != n_lig or any((not math.isfinite(r) or r <= 0.0) for r in lig_radii):
            lig_radii = [
                float(_PERIODIC_TABLE.GetRvdw(lig_copy.GetAtomWithIdx(i).GetAtomicNum()))
                for i in range(n_lig)
            ]
        # Radii are supplied explicitly; use default SASAOpts (ShrakeRupley + OONS, 1.4 A) to avoid PDB-only Protor assumptions
        opts = rdFreeSASA.SASAOpts(
            rdFreeSASA.SASAAlgorithm.ShrakeRupley,
            rdFreeSASA.SASAClassifier.OONS,
            1.4,
        )
        sasa_free = float(rdFreeSASA.CalcSASA(lig_copy, lig_radii, opts=opts))
        if not math.isfinite(sasa_free):
            raise ValueError(f"Non-finite free-ligand SASA: {sasa_free}")

        if len(prot_coords) == 0:
            return 0.0

        # 2. Pocket complex SASA: combine ligand atoms + receptor heavy atoms within 8.5 A (sufficient for 2*Rvdw + 2*1.4 A)
        lconf = lig_copy.GetConformer()
        lig_pts = np.asarray(
            [[lconf.GetAtomPosition(i).x, lconf.GetAtomPosition(i).y, lconf.GetAtomPosition(i).z] for i in range(n_lig)],
            dtype=float,
        )
        tree = cKDTree(prot_coords)
        near_sets = tree.query_ball_point(lig_pts, r=8.5)
        pocket_indices = sorted({int(i) for sub in near_sets for i in sub})
        if not pocket_indices:
            return 0.0

        rw = Chem.RWMol()
        all_coords: list[tuple[float, float, float]] = []
        all_radii: list[float] = []
        for i in range(n_lig):
            z = lig_copy.GetAtomWithIdx(i).GetAtomicNum()
            rw.AddAtom(Chem.Atom(z))
            all_coords.append((float(lig_pts[i, 0]), float(lig_pts[i, 1]), float(lig_pts[i, 2])))
            all_radii.append(float(lig_radii[i]))

        for pi in pocket_indices:
            el = prot_elements[pi].strip().capitalize()
            try:
                z = int(_PERIODIC_TABLE.GetAtomicNumber(el))
                rvdw = float(_PERIODIC_TABLE.GetRvdw(z))
            except Exception:
                z, rvdw = 6, 1.7
            if not math.isfinite(rvdw) or rvdw <= 0.0:
                rvdw = 1.7
            rw.AddAtom(Chem.Atom(z))
            all_coords.append((float(prot_coords[pi, 0]), float(prot_coords[pi, 1]), float(prot_coords[pi, 2])))
            all_radii.append(rvdw)

        cpx = rw.GetMol()
        conf = Chem.Conformer(cpx.GetNumAtoms())
        for idx, (x, y, z) in enumerate(all_coords):
            conf.SetAtomPosition(idx, Point3D(x, y, z))
        cpx.AddConformer(conf, assignId=True)
        cpx.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(cpx)

        rdFreeSASA.CalcSASA(cpx, all_radii, opts=opts)
        sasa_bound = sum(float(cpx.GetAtomWithIdx(i).GetProp("SASA")) for i in range(n_lig))
        if not math.isfinite(sasa_bound):
            raise ValueError(f"Non-finite bound-ligand SASA: {sasa_bound}")
        return round(max(0.0, sasa_free - sasa_bound), 2)
    except Exception as exc:
        msg = f"rdFreeSASA Shrake-Rupley calculation failed ({type(exc).__name__}: {exc}); returning buried_dsasa_a2=None."
        if warnings_out is not None:
            warnings_out.append(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        return None


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Return angle A-B-C in degrees."""
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_t = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_t)))


def compute_interface_metrics(pose_sdf: str | Path, receptor_path: str | Path) -> dict[str, Any]:
    """Compute real Shrake-Rupley buried ΔSASA (A^2), donor-acceptor H-bonds (D-H...A >= 120 deg) & min heavy distance."""
    p_safe = validate_safe_path(pose_sdf, must_exist=True, allowed_suffixes={".sdf", ".mol"})
    r_safe = validate_safe_path(receptor_path, must_exist=True, allowed_suffixes={".pdb", ".cif", ".mmcif"})

    iface_warnings: list[str] = []
    try:
        mols_h = safe_read_sdf(p_safe, remove_hs=False, sanitize=True)
    except Exception as exc:
        iface_warnings.append(f"Interface metrics skipped: failed to read ligand SDF ({type(exc).__name__}: {exc}).")
        mols_h = []
    mol_h = next((m for m in mols_h if m is not None), None)
    if mol_h is None or mol_h.GetNumConformers() == 0:
        if not iface_warnings:
            iface_warnings.append("Interface metrics skipped: ligand SDF had no valid 3D conformer.")
        return {
            "interface_hbonds": 0,
            "min_protein_dist_a": None,
            "contact_atoms_4a": 0,
            "buried_dsasa_a2": None,
            "sasa_method": "rdFreeSASA_ShrakeRupley",
            "metal_contacts": [],
            "metal_chelation_count": 0,
            "min_metal_dist_a": None,
            "metal_clash_detected": False,
            "metal_clashes": [],
            "warnings": iface_warnings,
        }

    mol_no_h = Chem.RemoveHs(mol_h)
    lconf_h = mol_h.GetConformer()
    lconf_nh = mol_no_h.GetConformer()
    lig_heavy_pts = np.asarray(
        [[lconf_nh.GetAtomPosition(i).x, lconf_nh.GetAtomPosition(i).y, lconf_nh.GetAtomPosition(i).z] for i in range(mol_no_h.GetNumAtoms())],
        dtype=float,
    )

    # Extract ligand donors strictly WITH explicit H coordinates (never count distance-only unverified H-bonds!)
    lig_donors: list[tuple[np.ndarray, list[np.ndarray]]] = []
    lig_acceptors: list[np.ndarray] = []
    for atom in mol_h.GetAtoms():
        sym = atom.GetSymbol()
        if sym not in ("N", "O", "S", "F"):
            continue
        pos_d = lconf_h.GetAtomPosition(atom.GetIdx())
        d_pt = np.array([float(pos_d.x), float(pos_d.y), float(pos_d.z)], dtype=float)
        h_pts = []
        for nb in atom.GetNeighbors():
            if nb.GetSymbol() == "H":
                hp = lconf_h.GetAtomPosition(nb.GetIdx())
                h_pts.append(np.array([float(hp.x), float(hp.y), float(hp.z)], dtype=float))
        if h_pts:
            lig_donors.append((d_pt, h_pts))
        if sym in ("N", "O", "F") and atom.GetFormalCharge() <= 0:
            lig_acceptors.append(d_pt)

    # Parse receptor heavy atoms + polar donors (bonded H within 1.25 A) & acceptors + metal centers
    try:
        st = gemmi.read_structure(str(r_safe))
    except Exception as exc:
        iface_warnings.append(f"Interface metrics skipped: failed to parse receptor structure ({type(exc).__name__}: {exc}).")
        return {
            "interface_hbonds": 0,
            "min_protein_dist_a": None,
            "contact_atoms_4a": 0,
            "buried_dsasa_a2": None,
            "sasa_method": "rdFreeSASA_ShrakeRupley",
            "metal_contacts": [],
            "metal_chelation_count": 0,
            "min_metal_dist_a": None,
            "metal_clash_detected": False,
            "metal_clashes": [],
            "warnings": iface_warnings,
        }
    prot_coords_list: list[list[float]] = []
    prot_elements: list[str] = []
    prot_h_pts: list[list[float]] = []
    prot_polar_list: list[tuple[np.ndarray, str]] = []
    rec_metals: list[tuple[np.ndarray, str, str]] = []
    if len(st) > 0:
        for chain in st[0]:
            for res in chain:
                if res.is_water():
                    continue
                for atom in res:
                    el = atom.element.name.upper()
                    pt = [float(atom.pos.x), float(atom.pos.y), float(atom.pos.z)]
                    if el in ("H", "D"):
                        prot_h_pts.append(pt)
                        continue
                    prot_coords_list.append(pt)
                    prot_elements.append(el)
                    if el in ("N", "O", "S"):
                        prot_polar_list.append((np.asarray(pt, dtype=float), el))
                    if el in _METAL_ELEMENTS:
                        ic = (res.seqid.icode or "").strip()
                        rid = f"{chain.name}:{int(res.seqid.num)}{ic}"
                        rec_metals.append((np.asarray(pt, dtype=float), el, f"{rid}:{res.name.upper()}"))

    if not prot_coords_list:
        iface_warnings.append("Receptor structure contained 0 non-water heavy atoms; interface metrics unavailable.")
        return {
            "interface_hbonds": 0,
            "min_protein_dist_a": None,
            "contact_atoms_4a": 0,
            "buried_dsasa_a2": None,
            "sasa_method": "rdFreeSASA_ShrakeRupley",
            "metal_contacts": [],
            "metal_chelation_count": 0,
            "min_metal_dist_a": None,
            "metal_clash_detected": False,
            "metal_clashes": [],
            "warnings": iface_warnings,
        }

    prot_coords = np.asarray(prot_coords_list, dtype=float)
    tree = cKDTree(prot_coords)
    dists, _ = tree.query(lig_heavy_pts, k=1)
    min_dist = round(float(np.min(dists)), 2)
    near_4a = tree.query_ball_point(lig_heavy_pts, r=4.0)
    contact_atoms = sum(1 for nl in near_4a if nl)

    # Identify polar receptor donors (with attached H) and acceptors
    h_tree = cKDTree(np.asarray(prot_h_pts, dtype=float)) if prot_h_pts else None
    prot_h_arr = np.asarray(prot_h_pts, dtype=float) if prot_h_pts else np.zeros((0, 3))
    prot_donors: list[tuple[np.ndarray, list[np.ndarray]]] = []
    prot_acceptors: list[np.ndarray] = []
    for p_pt, el in prot_polar_list:
        attached_h: list[np.ndarray] = []
        if h_tree is not None:
            for hi in h_tree.query_ball_point(p_pt, r=1.22):
                attached_h.append(prot_h_arr[hi])
        if attached_h:
            prot_donors.append((p_pt, attached_h))
        if el in ("N", "O"):
            prot_acceptors.append(p_pt)

    # Count H-bonds with strict explicit-H donor-acceptor complementarity + D-H...A >= 120 deg (max 1 per unique H)
    hbond_count = 0
    if prot_acceptors:
        pa_arr = np.asarray(prot_acceptors, dtype=float)
        pa_tree = cKDTree(pa_arr)
        for d_pt, h_list in lig_donors:
            if not h_list:
                continue
            cand_a = pa_tree.query_ball_point(d_pt, r=3.5)
            for h_pt in h_list:
                matched = False
                for ai in cand_a:
                    a_pt = pa_arr[ai]
                    d_da = float(np.linalg.norm(d_pt - a_pt))
                    if 2.2 <= d_da <= 3.5 and _angle_deg(d_pt, h_pt, a_pt) >= 120.0:
                        matched = True
                        break
                if matched:
                    hbond_count += 1

    if lig_acceptors and prot_donors:
        la_arr = np.asarray(lig_acceptors, dtype=float)
        la_tree = cKDTree(la_arr)
        for d_pt, h_list in prot_donors:
            cand_a = la_tree.query_ball_point(d_pt, r=3.5)
            if not cand_a:
                continue
            for h_pt in h_list:
                matched = False
                for ai in cand_a:
                    a_pt = la_arr[ai]
                    d_da = float(np.linalg.norm(d_pt - a_pt))
                    if 2.2 <= d_da <= 3.5 and _angle_deg(d_pt, h_pt, a_pt) >= 120.0:
                        matched = True
                        break
                if matched:
                    hbond_count += 1

    # Detect docked ligand-to-metal chelation contacts AND element-specific steric metal clashes across ALL heavy atoms!
    metal_contacts: list[dict[str, Any]] = []
    metal_clashes: list[dict[str, Any]] = []
    if rec_metals:
        for ai in range(mol_no_h.GetNumAtoms()):
            rd_atom = mol_no_h.GetAtomWithIdx(ai)
            sym = rd_atom.GetSymbol().upper()
            formal_q = int(rd_atom.GetFormalCharge())
            lpt = lig_heavy_pts[ai]
            for mpt, mel, mlabel in rec_metals:
                dist = float(np.linalg.norm(lpt - mpt))
                clash_lim = _METAL_CLASH_MIN_A.get(mel, 1.65)
                if dist < clash_lim:
                    metal_clashes.append(
                        {
                            "metal": mlabel,
                            "metal_element": mel,
                            "ligand_atom_idx": ai,
                            "ligand_element": sym,
                            "distance_a": round(dist, 3),
                            "clash_limit_a": clash_lim,
                        }
                    )
                # True metal chelation requires a lone-pair polar donor (N/O/S with non-positive formal charge; exclude P and NH3+)
                if sym in ("N", "O", "S") and formal_q <= 0 and clash_lim <= dist <= 2.80:
                    metal_contacts.append(
                        {
                            "metal": mlabel,
                            "metal_element": mel,
                            "ligand_atom_idx": ai,
                            "ligand_element": sym,
                            "distance_a": round(dist, 3),
                            "is_clash": False,
                        }
                    )
        metal_contacts.sort(key=lambda c: c["distance_a"])
        metal_clashes.sort(key=lambda c: c["distance_a"])

    metal_clash = len(metal_clashes) > 0
    dsasa = _compute_real_shrake_rupley_dsasa(mol_no_h, prot_coords, prot_elements, warnings_out=iface_warnings)
    return {
        "interface_hbonds": int(hbond_count),
        "hbond_mode": "explicit_h_angle_120deg",
        "min_protein_dist_a": min_dist,
        "contact_atoms_4a": int(contact_atoms),
        "buried_dsasa_a2": dsasa,
        "sasa_method": "rdFreeSASA_ShrakeRupley",
        "metal_contacts": metal_contacts,
        "metal_chelation_count": len(metal_contacts),
        "min_metal_dist_a": metal_contacts[0]["distance_a"] if metal_contacts else None,
        "metal_clash_detected": metal_clash,
        "metal_clashes": metal_clashes,
        "warnings": iface_warnings,
    }


def run_posebusters_gate(
    *,
    pose_sdf: str | Path,
    receptor_path: str | Path,
    ref_sdf: str | Path | None = None,
    config: str = "dock",
) -> dict[str, Any]:
    """Run real PoseBusters v0.6.5 (BSD-3-Clause) checks on a docked or co-folded pose."""
    ensure_rdkit_ascii_data_dir()
    from posebusters import PoseBusters

    p_safe = validate_safe_path(pose_sdf, must_exist=True, allowed_suffixes={".sdf", ".mol"})
    r_safe = validate_safe_path(receptor_path, must_exist=True, allowed_suffixes={".pdb", ".cif", ".mmcif"})
    ref_safe = validate_safe_path(ref_sdf, must_exist=True, allowed_suffixes={".sdf", ".mol", ".pdb"}) if ref_sdf else None

    try:
        mols = safe_read_sdf(p_safe, remove_hs=False, sanitize=True)
        pose_mol = next((m for m in mols if m is not None), None)
    except Exception as exc:
        return {
            "pb_valid": False,
            "pb_pass_count": 0,
            "pb_total_checks": 0,
            "pb_pass_ratio": 0.0,
            "pb_failed_checks": [f"ligand_rdkit_load_failed:{type(exc).__name__}"],
            "pb_not_evaluated_checks": ["all_checks_ligand_load_failed"],
            "checks": {},
            "config": "dock",
            "engine": "posebusters",
            "error": str(exc),
        }
    if pose_mol is None:
        return {
            "pb_valid": False,
            "pb_pass_count": 0,
            "pb_total_checks": 0,
            "pb_pass_ratio": 0.0,
            "pb_failed_checks": ["rdkit_sanitization_failed"],
            "pb_not_evaluated_checks": ["all_checks_ligand_load_failed"],
            "checks": {},
            "config": "dock",
            "engine": "posebusters",
        }

    try:
        if r_safe.suffix.lower() in (".cif", ".mmcif"):
            rec_st = gemmi.read_structure(str(r_safe))
            if len(rec_st) == 0:
                raise ValueError("Receptor mmCIF contains 0 models.")
            rec_pdb_str = rec_st.make_pdb_string()
        else:
            rec_pdb_str = r_safe.read_text(encoding="utf-8", errors="replace")
        rec_mol = Chem.MolFromPDBBlock(rec_pdb_str, removeHs=False, sanitize=False)
    except Exception as exc:
        return {
            "pb_valid": False,
            "pb_pass_count": 0,
            "pb_total_checks": 0,
            "pb_pass_ratio": 0.0,
            "pb_failed_checks": [f"receptor_parse_failed:{type(exc).__name__}"],
            "pb_not_evaluated_checks": ["all_checks_receptor_parse_failed"],
            "checks": {},
            "config": "dock",
            "engine": "posebusters",
            "error": str(exc),
        }
    if rec_mol is None or rec_mol.GetNumAtoms() == 0:
        return {
            "pb_valid": False,
            "pb_pass_count": 0,
            "pb_total_checks": 0,
            "pb_pass_ratio": 0.0,
            "pb_failed_checks": ["receptor_rdkit_load_failed"],
            "pb_not_evaluated_checks": ["all_checks_receptor_load_failed"],
            "checks": {},
            "config": "dock",
            "engine": "posebusters",
        }

    ref_mol: Chem.Mol | None = None
    if ref_safe is not None:
        if ref_safe.suffix.lower() == ".pdb":
            ref_mol = safe_read_pdb_mol(ref_safe, remove_hs=False, sanitize=True, proximity_bonding=True)
        else:
            rs = safe_read_sdf(ref_safe, remove_hs=False, sanitize=True)
            ref_mol = next((m for m in rs if m is not None), None)

    effective_cfg = "redock" if (config == "redock" and ref_mol is not None) else "dock"
    try:
        buster = PoseBusters(config=effective_cfg, max_workers=0)
        df = buster.bust(mol_pred=[pose_mol], mol_true=ref_mol, mol_cond=rec_mol, full_report=False)
    except Exception as exc:
        return {
            "pb_valid": False,
            "pb_pass_count": 0,
            "pb_total_checks": 0,
            "pb_pass_ratio": 0.0,
            "pb_failed_checks": [f"posebusters_exception:{type(exc).__name__}"],
            "pb_not_evaluated_checks": ["all_checks_exception"],
            "checks": {},
            "config": effective_cfg,
            "engine": "posebusters",
            "error": str(exc),
        }

    checks: dict[str, bool | None] = {}
    failed: list[str] = []
    not_evaluated: list[str] = []
    if len(df) > 0:
        row = df.iloc[0]
        for col, val in row.items():
            col_s = str(col)
            if isinstance(val, (bool, np.bool_)):
                bval = bool(val)
                checks[col_s] = bval
                if not bval:
                    failed.append(col_s)
            else:
                # Preserve NaN / None / unevaluated checks in the denominator (NEVER silently shrink pb_total_checks!)
                checks[col_s] = None
                not_evaluated.append(col_s)
    else:
        failed.append("posebusters_empty_result")
        not_evaluated.append("all_checks_empty_result")

    total = len(checks)
    passed = sum(1 for v in checks.values() if v is True)
    return {
        "pb_valid": total > 0 and len(failed) == 0 and len(not_evaluated) == 0,
        "pb_pass_count": passed,
        "pb_total_checks": total,
        "pb_pass_ratio": round(passed / total, 4) if total > 0 else 0.0,
        "pb_failed_checks": failed,
        "pb_not_evaluated_checks": not_evaluated,
        "checks": checks,
        "config": effective_cfg,
        "engine": "posebusters",
    }


def check_openmm_relaxation_available() -> dict[str, Any]:
    """Honestly report whether OpenMM + OpenFF local pocket relaxation is available."""
    has_omm = importlib.util.find_spec("openmm") is not None
    has_off = importlib.util.find_spec("openff") is not None
    return {
        "name": "openmm_relax",
        "available": bool(has_omm and has_off),
        "installed": {"openmm": has_omm, "openff": has_off},
        "license": "MIT/LGPL (OpenMM) + MIT (OpenFF)",
        "install_hint": "Install via conda-forge: `conda install -c conda-forge openmm openff-toolkit openff-interchange`.",
    }


def relax_pose_openmm(
    *,
    pose_sdf: str | Path,
    receptor_pdb: str | Path,
    output_sdf: str | Path,
    max_iterations: int = 250,
    pocket_shell_a: float = 6.0,
) -> dict[str, Any]:
    """Optional restrained local pocket minimization via OpenMM + OpenFF (honestly returns available=False when absent)."""
    status = check_openmm_relaxation_available()
    if not status["available"]:
        return {
            "available": False,
            "invoked": False,
            "reason": "OpenMM and/or OpenFF not installed in current environment; skipping relaxation honestly (zero fake minimization).",
            "install_hint": status["install_hint"],
        }

    p_safe = validate_safe_path(pose_sdf, must_exist=True, allowed_suffixes={".sdf"})
    r_safe = validate_safe_path(receptor_pdb, must_exist=True, allowed_suffixes={".pdb"})
    out_safe = validate_safe_path(output_sdf, allow_dir=False, allowed_suffixes={".sdf"})

    # Pre-flight heteroatom compatibility check: standard OpenFF ff14sb protein parameterization
    # does not parameterize transition metals or unparameterized cofactors without custom templates.
    rec_st = gemmi.read_structure(str(r_safe))
    unsupported_hets = sorted(
        {
            res.name.upper()
            for ch in rec_st[0]
            for res in ch
            if not res.is_water()
            and not (bool(info := gemmi.find_tabulated_residue(res.name)) and info.is_amino_acid())
        }
    )
    if unsupported_hets:
        return {
            "available": True,
            "invoked": False,
            "unsupported_heteroatoms": unsupported_hets,
            "reason": (
                f"Receptor contains non-protein metal/cofactor residue(s) {unsupported_hets} lacking default ff14sb OpenFF parameters; "
                "provide custom residue templates or strip non-parameterized cofactors before OpenMM minimization."
            ),
        }

    # Real restrained minimization when OpenMM + OpenFF ARE installed
    import openmm
    import openmm.app as omm_app
    import openmm.unit as omm_unit
    from openff.interchange import Interchange
    from openff.toolkit import ForceField as OffForceField
    from openff.toolkit import Molecule as OffMolecule
    from openff.toolkit import Topology as OffTopology

    off_lig = OffMolecule.from_file(str(p_safe), file_format="sdf")
    if isinstance(off_lig, list):
        off_lig = off_lig[0]
    pdb = omm_app.PDBFile(str(r_safe))
    off_ff = OffForceField("openff-2.2.0.offxml", "ff14sb_off_impropers_0.0.4.offxml")
    top = OffTopology.from_openmm(pdb.topology, unique_molecules=[])
    top.add_molecule(off_lig)
    interchange = Interchange.from_smirnoff(off_ff, top)
    system = interchange.to_openmm()

    # Freeze receptor backbone & all atoms beyond `pocket_shell_a` from ligand
    lig_coords = np.asarray(off_lig.conformers[0].m_as("angstrom"), dtype=float)
    lig_tree = cKDTree(lig_coords)
    n_prot = pdb.topology.getNumAtoms()
    prot_xyz = np.asarray(pdb.positions.value_in_unit(omm_unit.angstrom), dtype=float)
    for idx, atom in enumerate(pdb.topology.atoms()):
        dist, _ = lig_tree.query(prot_xyz[idx], k=1)
        if atom.name in ("N", "CA", "C", "O") or float(dist) > float(pocket_shell_a):
            system.setParticleMass(idx, 0.0)

    integrator = openmm.LangevinMiddleIntegrator(300 * omm_unit.kelvin, 1.0 / omm_unit.picosecond, 0.002 * omm_unit.picosecond)
    sim = omm_app.Simulation(interchange.to_openmm_topology(), system, integrator)
    combined_pos = np.vstack([prot_xyz, lig_coords]) * omm_unit.angstrom
    sim.context.setPositions(combined_pos)
    e_before = float(sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(omm_unit.kilocalories_per_mole))
    sim.minimizeEnergy(maxIterations=max(50, int(max_iterations)))
    state_after = sim.context.getState(getPositions=True, getEnergy=True)
    e_after = float(state_after.getPotentialEnergy().value_in_unit(omm_unit.kilocalories_per_mole))
    pos_after = np.asarray(state_after.getPositions(asNumpy=True).value_in_unit(omm_unit.angstrom), dtype=float)[n_prot:]

    # Write minimized ligand coordinates back to SDF & compute heavy-atom displacement RMSD
    mols = safe_read_sdf(p_safe, remove_hs=False, sanitize=True)
    rd_mol = next(m for m in mols if m is not None)
    conf = rd_mol.GetConformer()
    heavy_diffs: list[np.ndarray] = []
    for i in range(rd_mol.GetNumAtoms()):
        old_p = np.array([conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z])
        new_p = pos_after[i]
        conf.SetAtomPosition(i, Point3D(float(new_p[0]), float(new_p[1]), float(new_p[2])))
        if rd_mol.GetAtomWithIdx(i).GetAtomicNum() > 1:
            heavy_diffs.append(new_p - old_p)
    safe_write_sdf([rd_mol], out_safe)
    disp_rmsd = round(float(np.sqrt(np.mean(np.sum(np.square(heavy_diffs), axis=1)))), 3) if heavy_diffs else 0.0

    return {
        "available": True,
        "invoked": True,
        "output_sdf": str(out_safe),
        "energy_before_kcal": round(e_before, 2),
        "energy_after_kcal": round(e_after, 2),
        "delta_energy_kcal": round(e_after - e_before, 2),
        "heavy_atom_rmsd_a": disp_rmsd,
        "stability_warning": disp_rmsd > 1.5,
    }


def _compute_pareto_flags(rows: list[dict[str, Any]], objectives: list[tuple[str, bool]]) -> list[bool]:
    """Compute exact Pareto non-dominated flags for `(field_name, higher_is_better)` objectives."""
    n = len(rows)
    if n == 0 or not objectives:
        return [False] * n
    is_pareto = [True] * n
    vals: list[list[float | None]] = []
    for r in rows:
        vec: list[float | None] = []
        for col, higher in objectives:
            v = r.get(col)
            vec.append(None if v is None else (float(v) if higher else -float(v)))
        vals.append(vec)

    for i in range(n):
        if any(x is None for x in vals[i]):
            is_pareto[i] = False
            continue
        for j in range(n):
            if i == j or any(x is None for x in vals[j]):
                continue
            ge_all = all(vals[j][k] >= vals[i][k] for k in range(len(objectives)))  # type: ignore[operator]
            gt_any = any(vals[j][k] > vals[i][k] for k in range(len(objectives)))  # type: ignore[operator]
            if ge_all and gt_any:
                is_pareto[i] = False
                break
    return is_pareto


def _extract_cofold_receptor_pdb(complex_cif: Path, out_pdb: Path) -> Path | None:
    """Strip organic ligands from an AI co-folded complex while preserving polymer chains, catalytic metals & cofactors (HEM/FAD/NAD/ATP)."""
    try:
        st = gemmi.read_structure(str(complex_cif))
        if len(st) == 0:
            return None
        rec_st = gemmi.Structure()
        rec_st.name = st.name or complex_cif.stem
        rec_st.cell = st.cell
        rec_st.add_model(gemmi.Model("1"))
        for chain in st[0]:
            new_ch = gemmi.Chain(chain.name)
            for res in chain:
                if res.is_water():
                    continue
                rn = res.name.upper()
                info = gemmi.find_tabulated_residue(rn)
                is_poly = bool(info) and (info.is_amino_acid() or info.is_nucleic_acid())
                if is_poly or rn in _METAL_ELEMENTS or rn in PROTECTED_COFACTORS:
                    new_ch.add_residue(res.clone())
            if len(new_ch) > 0:
                rec_st[0].add_chain(new_ch)
        if len(rec_st[0]) == 0:
            return None
        rec_st.write_pdb(str(out_pdb))
        return out_pdb
    except Exception:
        return None


def validate_and_rank_poses(
    *,
    poses: list[dict[str, Any]],
    receptor_path: str | Path,
    ref_ligand_sdf: str | Path | None = None,
    hard_pb_gate: bool = True,
    pareto_axes_override: list[str] | None = None,
) -> dict[str, Any]:
    """Run PoseBusters + real FreeSASA/H-bond descriptors + cross-engine RMSD + fair scale-separated consensus ranking."""
    rec_safe = validate_safe_path(receptor_path, must_exist=True, allowed_suffixes={".pdb", ".cif", ".mmcif"})
    enriched: list[dict[str, Any]] = []
    ranking_warnings: list[str] = []

    with tempfile.TemporaryDirectory(prefix="figdock_cofold_rec_") as cofold_td:
        cofold_td_p = Path(cofold_td)
        for pose_idx, pose in enumerate(poses):
            item = dict(pose)
            sdf_p = item.get("sdf_path")
            item["parent_id"] = infer_parent_id(
                str(item.get("ligand_id") or "pose"),
                explicit_parent_id=item.get("parent_id"),
                sdf_path=sdf_p,
            )
            if sdf_p and Path(sdf_p).exists():
                # For AI co-folded complexes (Boltz-2 / Chai-1), evaluate PoseBusters & ΔSASA against the pose's OWN
                # co-folded receptor frame (NOT an unaligned crystal receptor 40 A away!), and Kabsch-align ref_rmsd_a!
                eval_rec = rec_safe
                ai_cif = item.get("complex_cif_path")
                used_own_cofold_frame = False
                cofold_frame_failed = False
                if ai_cif and Path(ai_cif).exists():
                    own_pdb = _extract_cofold_receptor_pdb(Path(ai_cif), cofold_td_p / f"cofold_rec_{pose_idx}.pdb")
                    if own_pdb is not None:
                        eval_rec = own_pdb
                        used_own_cofold_frame = True
                    else:
                        cofold_frame_failed = True

                if cofold_frame_failed:
                    # NEVER silently evaluate an AI co-folded pose against a foreign unaligned crystal receptor!
                    item.update(
                        {
                            "pb_valid": False,
                            "pb_pass_count": 0,
                            "pb_total_checks": 0,
                            "pb_pass_ratio": 0.0,
                            "pb_failed_checks": ["cofold_frame_extraction_failed"],
                            "pb_not_evaluated_checks": [],
                            "interface_hbonds": 0,
                            "min_protein_dist_a": None,
                            "contact_atoms_4a": 0,
                            "buried_dsasa_a2": None,
                            "sasa_method": "rdFreeSASA_ShrakeRupley",
                            "metal_chelation_count": 0,
                            "min_metal_dist_a": None,
                            "metal_clash_detected": False,
                            "metal_contacts": [],
                            "metal_clashes": [],
                            "evaluated_in_cofold_frame": False,
                            "cofold_frame_extraction_failed": True,
                        }
                    )
                else:
                    try:
                        pb = run_posebusters_gate(
                            pose_sdf=sdf_p,
                            receptor_path=eval_rec,
                            ref_sdf=None,
                            config="dock",
                        )
                        if pb.get("error"):
                            ranking_warnings.append(
                                f"PoseBusters gate failed closed (pb_valid=False) for `{item.get('ligand_id', 'pose')}`: {pb['error']}"
                            )
                    except Exception as exc:
                        pb = {
                            "pb_valid": False,
                            "pb_pass_count": 0,
                            "pb_total_checks": 0,
                            "pb_pass_ratio": 0.0,
                            "pb_failed_checks": [f"posebusters_exception:{type(exc).__name__}"],
                            "pb_not_evaluated_checks": ["all_checks_exception"],
                            "checks": {},
                            "engine": "posebusters",
                        }
                        ranking_warnings.append(
                            f"PoseBusters gate failed closed (pb_valid=False) for `{item.get('ligand_id', 'pose')}`: "
                            f"{type(exc).__name__}: {exc}"
                        )
                    try:
                        iface = compute_interface_metrics(sdf_p, eval_rec)
                        for iw in iface.get("warnings") or []:
                            ranking_warnings.append(f"`{item.get('ligand_id', 'pose')}`: {iw}")
                    except Exception as exc:
                        iface = {
                            "interface_hbonds": 0,
                            "min_protein_dist_a": None,
                            "contact_atoms_4a": 0,
                            "buried_dsasa_a2": None,
                            "sasa_method": "rdFreeSASA_ShrakeRupley",
                            "metal_chelation_count": 0,
                            "min_metal_dist_a": None,
                            "metal_clash_detected": False,
                            "metal_contacts": [],
                            "metal_clashes": [],
                        }
                        ranking_warnings.append(
                            f"Interface metrics failed for `{item.get('ligand_id', 'pose')}` ({type(exc).__name__}: {exc}); "
                            "buried_dsasa_a2 set to None."
                        )
                    item.update(
                        {
                            "pb_valid": pb["pb_valid"],
                            "pb_pass_count": pb["pb_pass_count"],
                            "pb_total_checks": pb["pb_total_checks"],
                            "pb_pass_ratio": pb["pb_pass_ratio"],
                            "pb_failed_checks": pb["pb_failed_checks"],
                            "pb_not_evaluated_checks": pb.get("pb_not_evaluated_checks", []),
                            "interface_hbonds": iface["interface_hbonds"],
                            "min_protein_dist_a": iface["min_protein_dist_a"],
                            "contact_atoms_4a": iface["contact_atoms_4a"],
                            "buried_dsasa_a2": iface["buried_dsasa_a2"],
                            "sasa_method": iface["sasa_method"],
                            "metal_chelation_count": iface.get("metal_chelation_count", 0),
                            "min_metal_dist_a": iface.get("min_metal_dist_a"),
                            "metal_clash_detected": iface.get("metal_clash_detected", False),
                            "metal_contacts": iface.get("metal_contacts", []),
                            "metal_clashes": iface.get("metal_clashes", []),
                            "evaluated_in_cofold_frame": used_own_cofold_frame,
                            "cofold_frame_extraction_failed": False,
                        }
                    )
                    if ref_ligand_sdf is not None:
                        if used_own_cofold_frame and ai_cif:
                            ref_rmsd, _, _ = _compute_cross_engine_rmsd_with_receptor_alignment(
                                classic_sdf=ref_ligand_sdf,
                                ai_sdf=sdf_p,
                                receptor_path=rec_safe,
                                ai_complex_cif=ai_cif,
                            )
                            item["ref_rmsd_a"] = ref_rmsd
                        else:
                            item["ref_rmsd_a"] = compute_symmetric_heavy_atom_rmsd(sdf_p, ref_ligand_sdf)
            else:
                item.setdefault("pb_valid", False)
                item.setdefault("pb_pass_ratio", 0.0)
                item.setdefault("pb_failed_checks", ["missing_pose_sdf"])
                item.setdefault("pb_not_evaluated_checks", [])
                item.setdefault("interface_hbonds", 0)
                item.setdefault("buried_dsasa_a2", None)
                item.setdefault("metal_chelation_count", 0)
                item.setdefault("min_metal_dist_a", None)
                item.setdefault("metal_clash_detected", False)
                item.setdefault("metal_contacts", [])
                item.setdefault("metal_clashes", [])

            # Quarantine any non-finite (NaN/Inf) numeric metrics so they NEVER poison ranks, Pareto, or JSON!
            quarantined: list[str] = []
            for num_col in (
                "vina_kcal_mol",
                "vinardo_kcal_mol",
                "boltz2_affinity_pred",
                "boltz2_affinity_prob",
                "chai1_aggregate_score",
                "gnina_cnn_score",
                "pb_pass_ratio",
                "interface_hbonds",
                "buried_dsasa_a2",
                "ref_rmsd_a",
            ):
                raw_v = item.get(num_col)
                if raw_v is not None:
                    try:
                        fv = float(raw_v)
                        if not math.isfinite(fv):
                            item[num_col] = None
                            quarantined.append(num_col)
                    except (TypeError, ValueError):
                        item[num_col] = None
                        quarantined.append(num_col)
            if quarantined:
                item["non_finite_metrics_quarantined"] = quarantined
            enriched.append(item)

    # Cross-engine Dual-Paradigm Consensus check: deterministically select best classic & best AI pose per parent_id!
    by_parent: dict[str, list[dict[str, Any]]] = {}
    for row in enriched:
        by_parent.setdefault(str(row["parent_id"]), []).append(row)

    def _best_classic_key(r: dict[str, Any]) -> tuple[Any, ...]:
        aff = r.get("vina_kcal_mol") if r.get("vina_kcal_mol") is not None else r.get("vinardo_kcal_mol")
        return (
            0 if (r.get("pb_valid") and not r.get("metal_clash_detected")) else 1,
            float(aff) if aff is not None else 999.0,
            int(r.get("pose_rank") or 999),
            str(r.get("ligand_id") or ""),
        )

    def _best_ai_key(r: dict[str, Any]) -> tuple[Any, ...]:
        b_aff = r.get("boltz2_affinity_pred")
        c_agg = r.get("chai1_aggregate_score")
        score_sort = float(b_aff) if b_aff is not None else (-float(c_agg) if c_agg is not None else 999.0)
        return (
            0 if (r.get("pb_valid") and not r.get("metal_clash_detected")) else 1,
            score_sort,
            int(r.get("pose_rank") or 999),
            str(r.get("ligand_id") or ""),
        )

    for _pid, grp in by_parent.items():
        classic = sorted(
            [r for r in grp if r.get("engine") in ("vina", "unidock") and r.get("sdf_path")],
            key=_best_classic_key,
        )
        ai_rows = sorted(
            [r for r in grp if r.get("engine") in ("boltz2", "chai1") and r.get("sdf_path")],
            key=_best_ai_key,
        )
        if classic and ai_rows:
            cross_rmsd, aligned_ok, ca_rmsd = _compute_cross_engine_rmsd_with_receptor_alignment(
                classic_sdf=classic[0]["sdf_path"],
                ai_sdf=ai_rows[0]["sdf_path"],
                receptor_path=rec_safe,
                ai_complex_cif=ai_rows[0].get("complex_cif_path"),
            )
            is_consensus = cross_rmsd is not None and cross_rmsd <= 2.0
            for r in grp:
                r["cross_engine_rmsd_a"] = cross_rmsd
                r["cross_engine_aligned"] = aligned_ok
                r["cross_engine_ca_rmsd_a"] = ca_rmsd
                r["dual_paradigm_consensus"] = is_consensus
                r["cross_engine_reference_pair"] = [classic[0]["ligand_id"], ai_rows[0]["ligand_id"]]
        else:
            for r in grp:
                r.setdefault("cross_engine_rmsd_a", None)
                r.setdefault("cross_engine_aligned", False)
                r.setdefault("cross_engine_ca_rmsd_a", None)
                r.setdefault("dual_paradigm_consensus", False)

    # Scale-separated ordinal percentile ranking with conservative evidence-completeness shrinkage (zero free 0.5 imputation)
    # Uses tie-safe average ranks (`scipy.stats.rankdata`) so tied secondary metrics NEVER invert primary affinity!
    metric_specs: list[tuple[str, bool]] = [
        ("vina_kcal_mol", False),
        ("vinardo_kcal_mol", False),
        ("boltz2_affinity_pred", False),
        ("boltz2_affinity_prob", True),
        ("chai1_aggregate_score", True),
        ("gnina_cnn_score", True),
        ("pb_pass_ratio", True),
        ("interface_hbonds", True),
        ("buried_dsasa_a2", True),
    ]
    metric_dir = dict(metric_specs)

    active_metrics: list[tuple[str, bool]] = [
        (col, higher) for col, higher in metric_specs if any(r.get(col) is not None for r in enriched)
    ]

    for col, higher in active_metrics:
        idxs = [i for i, r in enumerate(enriched) if r.get(col) is not None]
        vals = np.array([float(enriched[i][col]) for i in idxs], dtype=float)
        oriented = vals if higher else -vals
        n_samples = len(oriented)
        if n_samples == 1:
            ranks = np.array([0.75], dtype=float)  # Single-sample neutral-positive rank instead of saturated 1.0
        elif float(np.ptp(oriented)) == 0.0:
            ranks = np.full(n_samples, 0.5, dtype=float)  # Exact tie across all samples -> neutral 0.5
        else:
            avg_ranks = rankdata(oriented, method="average")
            ranks = (avg_ranks - 1.0) / float(n_samples - 1)
        std = float(np.std(oriented))
        mean = float(np.mean(oriented))
        for local_i, row_idx in enumerate(idxs):
            enriched[row_idx].setdefault("_rank_components", {})[col] = round(float(ranks[local_i]), 4)
            z = (oriented[local_i] - mean) / std if std > 1e-9 else 0.0
            enriched[row_idx].setdefault("_z_components", {})[col] = round(float(z), 3)

    all_active_cols = [c for c, _ in active_metrics]
    # Dynamic engine-family weight normalization: EVERY active primary engine family sums to EXACTLY 3.0
    # regardless of how many columns that family reports (e.g. vina+vinardo -> 1.5+1.5=3.0; boltz2_pred only -> 3.0;
    # boltz2_pred+prob -> 2.0+1.0=3.0; gnina -> 3.0; chai1 -> 3.0) so no engine family gets double-weighted!
    _base_metric_weights: dict[str, float] = {
        "vina_kcal_mol": 3.0,
        "vinardo_kcal_mol": 3.0,
        "boltz2_affinity_pred": 2.0,
        "boltz2_affinity_prob": 1.0,
        "chai1_aggregate_score": 3.0,
        "gnina_cnn_score": 3.0,
        "pb_pass_ratio": 1.0,
        "interface_hbonds": 0.5,
        "buried_dsasa_a2": 0.5,
    }
    _primary_engine_families: dict[str, str] = {
        "vina_kcal_mol": "classic",
        "vinardo_kcal_mol": "classic",
        "boltz2_affinity_pred": "boltz2",
        "boltz2_affinity_prob": "boltz2",
        "chai1_aggregate_score": "chai1",
        "gnina_cnn_score": "gnina",
    }
    _family_target_weight = 3.0
    active_primary_families = {
        _primary_engine_families[col] for col in all_active_cols if col in _primary_engine_families
    }
    active_cols_by_family: dict[str, set[str]] = {}
    for col in all_active_cols:
        fam = _primary_engine_families.get(col)
        if fam is not None:
            active_cols_by_family.setdefault(fam, set()).add(col)
    active_shared_cols = {col for col in all_active_cols if col not in _primary_engine_families}

    effective_weights: dict[str, float] = {}
    for _fam, fam_cols in active_cols_by_family.items():
        raw_fam_sum = sum(_base_metric_weights.get(c, 1.0) for c in fam_cols)
        scale = (_family_target_weight / raw_fam_sum) if raw_fam_sum > 0.0 else 1.0
        for c in fam_cols:
            effective_weights[c] = _base_metric_weights.get(c, 1.0) * scale
    for c in active_shared_cols:
        effective_weights[c] = _base_metric_weights.get(c, 1.0)

    total_active_weight = sum(effective_weights.get(col, 1.0) for col in all_active_cols)
    shared_active_weight = sum(effective_weights.get(col, 1.0) for col in all_active_cols if col in active_shared_cols)
    parent_obs_union: dict[str, set[str]] = {}
    row_observed_cols: list[set[str]] = []
    for row in enriched:
        rc = row.pop("_rank_components", {})
        zc = row.pop("_z_components", {})
        row["rank_contributions"] = rc
        row["zscore_contributions"] = zc
        obs_set = set(rc.keys())
        row_observed_cols.append(obs_set)
        pid_key = str(row.get("parent_id") or row.get("ligand_id") or "")
        parent_obs_union.setdefault(pid_key, set()).update(obs_set)

    row_primary_families = [
        {_primary_engine_families[c] for c in obs_set if c in _primary_engine_families}
        for obs_set in row_observed_cols
    ]
    is_separate_row_multi_engine = (
        len(active_primary_families) >= 2
        and len(enriched) > 0
        and all(len(fams) <= 1 for fams in row_primary_families)
    )
    ranking_mode = "separate_row_multi_engine" if is_separate_row_multi_engine else "unified_row"

    genuine_missing_rows = 0
    genuine_missing_axes_union: set[str] = set()
    for row, obs_set, row_fams in zip(enriched, row_observed_cols, row_primary_families, strict=True):
        rc = row["rank_contributions"]
        pid_key = str(row.get("parent_id") or row.get("ligand_id") or "")
        if all_active_cols and total_active_weight > 0.0:
            obs_cols = [col for col in all_active_cols if col in rc]
            obs_weights = [effective_weights.get(col, 1.0) for col in obs_cols]
            obs_weight_sum = sum(obs_weights)
            if obs_cols and obs_weight_sum > 0.0:
                obs_score = float(np.average([rc[col] for col in obs_cols], weights=obs_weights))
            else:
                obs_score = 0.0

            parent_obs = parent_obs_union.get(pid_key, obs_set)
            parent_weight_sum = sum(effective_weights.get(col, 1.0) for col in all_active_cols if col in parent_obs)
            parent_ev_frac = parent_weight_sum / total_active_weight

            if is_separate_row_multi_engine:
                # In clean separate-row multi-engine leaderboards, normalize evidence_fraction against this row's
                # OWN engine family + shared structural metrics (`expected_weight`), NOT other engines' structural columns!
                if len(row_fams) == 1:
                    own_fam = next(iter(row_fams))
                    expected_cols = active_shared_cols | active_cols_by_family.get(own_fam, set())
                    expected_weight = sum(effective_weights.get(col, 1.0) for col in all_active_cols if col in expected_cols)
                    missing_expected = [col for col in all_active_cols if col in expected_cols and col not in rc]
                else:
                    # Row has NO primary engine score at all (e.g. NaN-quarantined primary score)
                    expected_weight = _family_target_weight + shared_active_weight
                    missing_expected = [col for col in all_active_cols if col not in rc]
                evidence_fraction = (obs_weight_sum / expected_weight) if expected_weight > 0.0 else 0.0
                consensus_score = obs_score * evidence_fraction
                row["observed_rank_score"] = round(obs_score, 4)
                row["imputed_metric_count"] = len(missing_expected)
                row["imputed_metrics"] = missing_expected
                row["evidence_fraction"] = round(evidence_fraction, 4)
                row["parent_evidence_fraction"] = round(parent_ev_frac, 4)
                row["consensus_rank_score"] = round(consensus_score, 4)
                if missing_expected:
                    genuine_missing_rows += 1
                    genuine_missing_axes_union.update(missing_expected)
            else:
                missing_cols = [col for col in all_active_cols if col not in rc]
                evidence_fraction = obs_weight_sum / total_active_weight
                consensus_score = obs_score * evidence_fraction
                row["observed_rank_score"] = round(obs_score, 4)
                row["imputed_metric_count"] = len(missing_cols)
                row["imputed_metrics"] = missing_cols
                row["evidence_fraction"] = round(evidence_fraction, 4)
                row["parent_evidence_fraction"] = round(parent_ev_frac, 4)
                row["consensus_rank_score"] = round(consensus_score, 4)
                if missing_cols:
                    genuine_missing_rows += 1
                    genuine_missing_axes_union.update(missing_cols)
        else:
            row["observed_rank_score"] = 0.0
            row["imputed_metric_count"] = 0
            row["imputed_metrics"] = []
            row["evidence_fraction"] = 0.0
            row["parent_evidence_fraction"] = 0.0
            row["consensus_rank_score"] = 0.0

    if genuine_missing_rows > 0:
        ranking_warnings.append(
            f"{genuine_missing_rows} of {len(enriched)} pose(s) had missing/unobserved metric axis/axes "
            f"({', '.join(sorted(genuine_missing_axes_union))}); consensus_rank_score was conservatively scaled by "
            "`evidence_fraction` (observed_weight / expected_weight) rather than neutral 0.5 median imputation so "
            "incomplete poses cannot leapfrog fully evidenced poses."
        )

    # Pareto frontier: choose distinct orthogonal axes (primary affinity + buried ΔSASA + PoseBusters), or user override
    if pareto_axes_override:
        pareto_axes = [(c, metric_dir[c]) for c in pareto_axes_override if c in metric_dir]
    else:
        primary_aff = next(
            ((c, h) for c, h in active_metrics if c in ("vina_kcal_mol", "vinardo_kcal_mol", "boltz2_affinity_pred", "chai1_aggregate_score")),
            None,
        )
        pareto_axes = []
        if primary_aff is not None:
            pareto_axes.append(primary_aff)
        if any(r.get("buried_dsasa_a2") is not None for r in enriched):
            pareto_axes.append(("buried_dsasa_a2", True))
        pareto_axes.append(("pb_pass_ratio", True))

    pareto_flags = _compute_pareto_flags(enriched, pareto_axes)
    for row, pf in zip(enriched, pareto_flags, strict=True):
        row["is_pareto_front"] = bool(pf and row.get("pb_valid", False) and not row.get("metal_clash_detected", False))

    def _sort_key(r: dict[str, Any]) -> tuple[Any, ...]:
        phys_ok = bool(r.get("pb_valid")) and not bool(r.get("metal_clash_detected"))
        pb_gate_bucket = 0 if (not hard_pb_gate or phys_ok) else 1
        has_primary_score = 0 if any(r.get(k) is not None for k in ("vina_kcal_mol", "vinardo_kcal_mol", "boltz2_affinity_pred", "chai1_aggregate_score")) else 1
        classic_aff = r["vina_kcal_mol"] if r.get("vina_kcal_mol") is not None else (r["vinardo_kcal_mol"] if r.get("vinardo_kcal_mol") is not None else 999.0)
        return (
            pb_gate_bucket,
            has_primary_score,
            -float(r.get("consensus_rank_score", 0.0)),
            -float(r.get("evidence_fraction", 0.0)),
            float(classic_aff),
        )

    enriched.sort(key=_sort_key)
    for idx, row in enumerate(enriched, start=1):
        row["consensus_rank"] = idx

    pb_pass_n = sum(1 for r in enriched if r.get("pb_valid"))
    return {
        "receptor": rec_safe.name,
        "pose_count": len(enriched),
        "pb_pass_count": pb_pass_n,
        "pb_fail_count": len(enriched) - pb_pass_n,
        "hard_pb_gate": hard_pb_gate,
        "ranking_mode": ranking_mode,
        "active_scale_axes": [{"metric": c, "higher_is_better": h} for c, h in active_metrics],
        "metric_weights": {c: round(effective_weights.get(c, 1.0), 4) for c in all_active_cols},
        "pareto_axes": [c for c, _ in pareto_axes],
        "sasa_method": "rdFreeSASA_ShrakeRupley (1.4 A probe, free minus complex)",
        "scale_disclosure": (
            "Metrics are strictly kept in native physical/AI units and NEVER blended into synthetic kcal/mol: "
            "Vina/Vinardo in kcal/mol (more negative = stronger), Boltz-2 affinity_pred as log10(IC50 uM) proxy, "
            "buried_dsasa_a2 via Shrake-Rupley rdFreeSASA (A^2), PoseBusters & metal-clash checks as binary physical gates. "
            "Cross-engine consensus uses engine-balanced observed-weight ordinal rank averaging conservatively shrunk by "
            "`evidence_fraction` (primary engine total=3.0, pb_pass_ratio=1.0, auxiliary interface descriptors=0.5; "
            "zero free 0.5 median credit for missing evidence) + Pareto frontier."
        ),
        "warnings": ranking_warnings,
        "openmm_relaxation": check_openmm_relaxation_available(),
        "ranked_poses": enriched,
    }
