"""Ligand chemical preprocessing engine (LigPrep + Epik commercial-safe equivalent).

100% GPL-free stack (ZERO `molscrub` GPL-v3, ZERO `OpenBabel` GPL-2.0):
  - RDKit MolStandardize (BSD-3): metal disconnect, normalization, largest-fragment desalting, reionization.
  - RDKit FilterCatalog (BSD-3): PAINS + Brenk structural alerts (transparently annotated, never silently deleted).
  - Dimorphite-DL v2.1.0 (Apache-2.0): physiological pH +/- delta-pH protonation state enumeration.
  - RDKit TautomerEnumerator & EnumerateStereoisomers (BSD-3): tautomer & unspecified chiral/E-Z enumeration.
  - RDKit ETKDGv3 + MMFF94s (UFF fallback): deterministic 3D conformer generation & post-3D chirality audit.
  - Meeko v0.9.0+ (LGPL-2.1 unmodified wheel): clean PDBQT compilation with optional macrocycle flexibility.
"""

from __future__ import annotations

import csv
import importlib.util
import io
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import dimorphite_dl
import meeko
import numpy as np
from rdkit import Chem
from rdkit.Chem import QED, AllChem, Crippen, Descriptors, FilterCatalog, rdMolAlign, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

try:
    from rdkit.Chem import rdEnumerateStereoisomers as _rdes

    _HAS_CPP_STEREO = True
except ImportError:
    _HAS_CPP_STEREO = False

from figdock.compat import safe_read_mol2_mol, safe_read_sdf, safe_write_sdf
from figdock.security import sanitize_csv_cell, sanitize_identifier, validate_safe_path

_WARHEAD_SMARTS: list[tuple[str, str]] = [
    ("acrylamide", "[#6]=[#6][CX3](=O)[NX3]"),
    ("vinyl_sulfonamide", "[#6]=[#6][SX4](=O)(=O)[NX3]"),
    ("chloroacetamide", "[Cl][CH2][CX3](=O)[NX3]"),
    ("michael_enone", "[#6]=[#6][CX3]=O"),
    ("epoxide", "[CX4]1[OX2][CX4]1"),
    ("nitrile", "[CX2]#[NX1]"),
    ("boronic_acid", "[BX3]([OX2H])[OX2H]"),
    ("sulfonyl_fluoride", "[SX4](=O)(=O)F"),
]

# Informational metal-binding donor pharmacophore motifs (pure BSD-3 RDKit SMARTS, zero GPL;
# annotated as informational screening hints — NOT full denticity/charge-resolved coordination predictors).
_METAL_CHELATOR_SMARTS: list[tuple[str, str]] = [
    ("hydroxamic_acid", "[CX3](=O)[NX3H1][OX2H1,OX1-]"),
    ("sulfonamide", "[SX4](=O)(=O)[NX3H2,NX3H1,NX2-]"),
    ("thiol", "[SX2H1,SX1-][#6]"),
    ("catechol", "c1cc([OX2H1,OX1-])c([OX2H1,OX1-])cc1"),
    ("carboxylic_acid", "[CX3](=O)[OX2H1,OX1-]"),
    ("imidazole", "c1c[nH]cn1"),
    ("phosphonate", "[PX4](=O)([OX2H1,OX1-])([OX2H1,OX1-])"),
]


def _build_single_catalog(cat_enum: Any) -> FilterCatalog.FilterCatalog:
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(cat_enum)
    return FilterCatalog.FilterCatalog(params)


_PAINS_CATALOG = _build_single_catalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
_BRENK_CATALOG = _build_single_catalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
_COMPILED_WARHEADS: list[tuple[str, Chem.Mol]] = [
    (name, pat) for name, smarts in _WARHEAD_SMARTS if (pat := Chem.MolFromSmarts(smarts)) is not None
]
_COMPILED_CHELATORS: list[tuple[str, Chem.Mol]] = [
    (name, pat) for name, smarts in _METAL_CHELATOR_SMARTS if (pat := Chem.MolFromSmarts(smarts)) is not None
]


@dataclass
class PreparedLigandVariant:
    variant_id: str
    parent_id: str
    canonical_smiles: str
    input_smiles: str
    desalted: bool
    removed_fragments: list[str]
    formal_charge: int
    mw: float
    logp: float
    tpsa: float
    hbd: int
    hba: int
    rotatable_bonds: int
    ring_count: int
    max_ring_size: int
    is_macrocycle: bool
    qed: float
    lipinski_violations: int
    pains_alerts: list[str]
    brenk_alerts: list[str]
    covalent_warheads: list[dict[str, Any]]
    chiral_centers_count: int
    chirality_verified: bool
    force_field: str
    minimized_energy_kcal: float | None
    sdf_path: str
    pdbqt_path: str | None
    conformer_index: int = 1
    unspecified_chiral_count: int = 0
    unspecified_ez_count: int = 0
    stereo_truncated: bool = False
    unspecified_stereo_retained: bool = False
    physchem_alerts: list[str] = field(default_factory=list)
    metal_chelator_motifs: list[str] = field(default_factory=list)
    medchem_status: str = "CLEAN"
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _detect_warheads(mol: Chem.Mol) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for name, pat in _COMPILED_WARHEADS:
        matches = mol.GetSubstructMatches(pat)
        if matches:
            hits.append({"warhead": name, "atom_indices": [list(m) for m in matches]})
    return hits


def _detect_metal_chelators(mol: Chem.Mol) -> list[str]:
    """Identify common medicinal-chemistry metal-binding groups (pure RDKit BSD-3 SMARTS)."""
    return [name for name, pat in _COMPILED_CHELATORS if mol.HasSubstructMatch(pat)]


def _compute_physchem_alerts(
    *,
    mw: float,
    logp: float,
    tpsa: float,
    hbd: int,
    hba: int,
    rotb: int,
    is_macrocycle: bool,
    stereo_truncated: bool,
    unspecified_stereo_retained: bool,
) -> list[str]:
    alerts: list[str] = []
    if mw > 500.0:
        alerts.append("MW>500")
    if rotb > 10:
        alerts.append("RotB>10")
    if tpsa > 140.0:
        alerts.append("TPSA>140")
    if logp > 5.0:
        alerts.append("LogP>5")
    if hbd > 5:
        alerts.append("HBD>5")
    if hba > 10:
        alerts.append("HBA>10")
    if is_macrocycle:
        alerts.append("Macrocycle>=12")
    if stereo_truncated:
        alerts.append("StereoEnumTruncated")
    if unspecified_stereo_retained:
        alerts.append("UnspecifiedStereoRetained")
    return alerts


def _detect_alerts(mol: Chem.Mol) -> tuple[list[str], list[str]]:
    """Run independent RDKit PAINS and Brenk FilterCatalogs (zero heuristic misclassification)."""
    pains = sorted({entry.GetDescription() for entry in _PAINS_CATALOG.GetMatches(mol)})
    brenk = sorted({entry.GetDescription() for entry in _BRENK_CATALOG.GetMatches(mol)})
    return pains, brenk


def _standardize_and_desalt(mol: Chem.Mol) -> tuple[Chem.Mol, bool, list[str]]:
    """Apply RDKit MolStandardize metal disconnect, normalization, largest organic fragment desalting & reionization."""
    disconnector = rdMolStandardize.MetalDisconnector()
    mol = disconnector.Disconnect(mol)
    post_frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    frag_smiles = [Chem.MolToSmiles(f, canonical=True) for f in post_frags]

    normalizer = rdMolStandardize.Normalizer()
    mol = normalizer.normalize(mol)

    chooser = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
    largest = chooser.choose(mol)
    largest = rdMolStandardize.Reionizer().reionize(largest)
    Chem.SanitizeMol(largest)

    desalted = len(post_frags) > 1
    largest_smi = Chem.MolToSmiles(largest, canonical=True)
    removed = [s for s in frag_smiles if s != largest_smi] if desalted else []
    return largest, desalted, removed


def _compute_3d_conformer(
    mol_no_h: Chem.Mol,
    *,
    seed: int = 2026,
    is_macrocycle: bool = False,
) -> tuple[Chem.Mol, str, float | None, bool]:
    """Generate deterministic ETKDGv3 3D conformer, minimize with MMFF94s/UFF, and audit post-3D chirality."""
    chiral_before = Chem.FindMolChiralCenters(mol_no_h, includeUnassigned=False)
    mol3d = Chem.AddHs(mol_no_h, addCoords=False)

    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.useSmallRingTorsions = True
    params.useMacrocycleTorsions = bool(is_macrocycle)
    params.enforceChirality = True

    cid = AllChem.EmbedMolecule(mol3d, params)
    if cid < 0:
        params.useRandomCoords = True
        cid = AllChem.EmbedMolecule(mol3d, params)
    if cid < 0:
        raise ValueError("RDKit ETKDGv3 failed to embed 3D conformer.")

    force_field = "none"
    energy: float | None = None
    try:
        if AllChem.MMFFHasAllMoleculeParams(mol3d):
            props = AllChem.MMFFGetMoleculeProperties(mol3d, mmffVariant="MMFF94s")
            if props is not None:
                ff = AllChem.MMFFGetMoleculeForceField(mol3d, props, confId=cid)
                if ff is not None:
                    ff.Minimize(maxIts=500)
                    raw_e = float(ff.CalcEnergy())
                    energy = round(raw_e, 3) if math.isfinite(raw_e) else None
                    force_field = "MMFF94s"
        if force_field == "none" and AllChem.UFFHasAllMoleculeParams(mol3d):
            uff = AllChem.UFFGetMoleculeForceField(mol3d, confId=cid)
            if uff is not None:
                uff.Minimize(maxIts=500)
                raw_e = float(uff.CalcEnergy())
                energy = round(raw_e, 3) if math.isfinite(raw_e) else None
                force_field = "UFF"
    except Exception:
        force_field = "ETKDGv3_unminimized"

    # Verify non-zero 3D coordinates (guard against collapsed/flat failure)
    conf = mol3d.GetConformer(cid)
    pts = np.asarray(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(mol3d.GetNumAtoms())],
        dtype=float,
    )
    if len(pts) > 1 and float(np.ptp(pts)) < 1e-3:
        raise ValueError("3D conformer collapsed to degenerate zero coordinates.")

    # Verify chirality consistency after 3D embedding + minimization
    Chem.AssignStereochemistryFrom3D(mol3d, confId=cid)
    mol_check = Chem.RemoveHs(mol3d)
    chiral_after = Chem.FindMolChiralCenters(mol_check, includeUnassigned=False)
    chirality_ok = chiral_before == chiral_after
    return mol3d, force_field, energy, chirality_ok


def _compute_3d_conformers(
    mol_no_h: Chem.Mol,
    *,
    seed: int = 2026,
    is_macrocycle: bool = False,
    num_conformers: int = 1,
    prune_rms_thresh: float = 0.75,
) -> list[tuple[Chem.Mol, str, float | None, bool]]:
    """Generate 1..N diverse RMS-pruned ETKDGv3 + MMFF94s/UFF 3D conformers with per-conformer chirality audit."""
    n_target = max(1, min(int(num_conformers), 16))
    if n_target == 1:
        return [_compute_3d_conformer(mol_no_h, seed=seed, is_macrocycle=is_macrocycle)]

    chiral_before = Chem.FindMolChiralCenters(mol_no_h, includeUnassigned=False)
    mol_multi = Chem.AddHs(mol_no_h, addCoords=False)

    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.useSmallRingTorsions = True
    params.useMacrocycleTorsions = bool(is_macrocycle)
    params.enforceChirality = True
    params.pruneRmsThresh = float(prune_rms_thresh)

    n_pool = max(n_target * 5, 20)
    cids = list(AllChem.EmbedMultipleConfs(mol_multi, numConfs=n_pool, params=params))
    if not cids:
        params.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(mol_multi, numConfs=n_pool, params=params))
    if not cids:
        return [_compute_3d_conformer(mol_no_h, seed=seed, is_macrocycle=is_macrocycle)]

    # Minimize all candidate conformers with MMFF94s (or UFF fallback) and rank by energy
    scored: list[tuple[float, int, str, float | None]] = []
    has_mmff = bool(AllChem.MMFFHasAllMoleculeParams(mol_multi))
    has_uff = bool(AllChem.UFFHasAllMoleculeParams(mol_multi)) if not has_mmff else False
    mmff_props = AllChem.MMFFGetMoleculeProperties(mol_multi, mmffVariant="MMFF94s") if has_mmff else None

    for cid in cids:
        ff_name = "ETKDGv3_unminimized"
        energy: float | None = None
        try:
            if mmff_props is not None:
                ff = AllChem.MMFFGetMoleculeForceField(mol_multi, mmff_props, confId=cid)
                if ff is not None:
                    ff.Minimize(maxIts=500)
                    raw_e = float(ff.CalcEnergy())
                    energy = round(raw_e, 3) if math.isfinite(raw_e) else None
                    ff_name = "MMFF94s"
            elif has_uff:
                uff = AllChem.UFFGetMoleculeForceField(mol_multi, confId=cid)
                if uff is not None:
                    uff.Minimize(maxIts=500)
                    raw_e = float(uff.CalcEnergy())
                    energy = round(raw_e, 3) if math.isfinite(raw_e) else None
                    ff_name = "UFF"
        except Exception:
            pass
        scored.append((energy if energy is not None else 1e9, cid, ff_name, energy))
    scored.sort(key=lambda t: (t[0], t[1]))

    # Heavy-atom RMSD diversity filter so selected conformers cover genuinely distinct ring puckers / rotamers
    mol_nh_multi = Chem.RemoveHs(mol_multi)
    selected: list[tuple[int, str, float | None]] = []
    for _sort_e, cid, ff_name, energy in scored:
        if len(selected) >= n_target:
            break
        is_distinct = True
        for prev_cid, _pff, _pe in selected:
            try:
                rmsd = float(
                    rdMolAlign.GetBestRMS(mol_nh_multi, mol_nh_multi, prbId=cid, refId=prev_cid, maxMatches=1000)
                )
                if rmsd < prune_rms_thresh:
                    is_distinct = False
                    break
            except Exception:
                pass
        if is_distinct:
            selected.append((cid, ff_name, energy))

    if not selected:
        selected.append((scored[0][1], scored[0][2], scored[0][3]))

    results: list[tuple[Chem.Mol, str, float | None, bool]] = []
    for cid, ff_name, energy in selected:
        single = Chem.Mol(mol_multi)
        for oc in [c.GetId() for c in single.GetConformers() if c.GetId() != cid]:
            single.RemoveConformer(oc)
        conf = single.GetConformer()
        pts = np.asarray(
            [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(single.GetNumAtoms())],
            dtype=float,
        )
        if len(pts) > 1 and float(np.ptp(pts)) < 1e-3:
            continue
        Chem.AssignStereochemistryFrom3D(single)
        chiral_after = Chem.FindMolChiralCenters(Chem.RemoveHs(single), includeUnassigned=False)
        results.append((single, ff_name, energy, chiral_before == chiral_after))

    return results or [_compute_3d_conformer(mol_no_h, seed=seed, is_macrocycle=is_macrocycle)]


def _compile_ligand_pdbqt(
    mol3d: Chem.Mol,
    *,
    flexible_macrocycles: bool = True,
    min_flexible_ring_size: int = 7,
) -> tuple[str | None, str | None]:
    """Compile a 3D RDKit molecule with explicit Hs into PDBQT via unmodified Meeko wheel."""
    try:
        mk_prep = meeko.MoleculePreparation(
            rigid_macrocycles=not flexible_macrocycles,
            min_ring_size=max(7, int(min_flexible_ring_size)),
        )
        setups = mk_prep.prepare(mol3d)
        if not setups:
            return None, "Meeko returned empty MoleculeSetup."
        pdbqt_str, is_ok, err_msg = meeko.PDBQTWriterLegacy.write_string(setups[0])
        if not is_ok or not pdbqt_str.strip():
            return None, str(err_msg or "Meeko PDBQTWriterLegacy failed.")
        return pdbqt_str, None
    except Exception as exc:
        return None, f"Meeko PDBQT error: {exc}"


def parse_ligand_inputs(
    *,
    smiles_text: str | None = None,
    input_path: str | Path | None = None,
    ligands: list[dict[str, str]] | None = None,
) -> tuple[list[tuple[str, Chem.Mol, str]], list[dict[str, str]]]:
    """Parse SMILES text, `.smi`, `.csv`/`.tsv`, `.sdf`, or `.mol2` without ever silently dropping bad entries."""
    parsed: list[tuple[str, Chem.Mol, str]] = []
    rejected: list[dict[str, str]] = []

    if ligands:
        for idx, item in enumerate(ligands, start=1):
            lid = sanitize_identifier(str(item.get("id") or f"LIG_{idx:03d}"), fallback=f"LIG_{idx:03d}")
            smi = str(item.get("smiles") or "").strip()
            if not smi:
                rejected.append({"input_id": lid, "raw_input": "", "reason": "Empty SMILES string."})
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                rejected.append({"input_id": lid, "raw_input": smi, "reason": "RDKit failed to parse SMILES (invalid syntax or valence)."})
                continue
            parsed.append((lid, mol, smi))

    if smiles_text and smiles_text.strip():
        lines = [ln.strip() for ln in smiles_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        # Detect CSV/TSV header
        first_low = lines[0].lower() if lines else ""
        if lines and ("smiles" in first_low) and ("," in lines[0] or "\t" in lines[0]):
            delim = "\t" if "\t" in lines[0] else ","
            reader = csv.DictReader(io.StringIO("\n".join(lines)), delimiter=delim)
            smi_col = next((c for c in (reader.fieldnames or []) if c.strip().lower() in ("smiles", "smi", "canonical_smiles")), None)
            id_col = next((c for c in (reader.fieldnames or []) if c.strip().lower() in ("id", "name", "ligand_id", "compound_id", "title")), None)
            for idx, row in enumerate(reader, start=1):
                smi = (row.get(smi_col or "") or "").strip()
                lid = sanitize_identifier((row.get(id_col or "") or f"LIG_{idx:03d}").strip(), fallback=f"LIG_{idx:03d}")
                if not smi:
                    rejected.append({"input_id": lid, "raw_input": "", "reason": "Empty SMILES in table row."})
                    continue
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    rejected.append({"input_id": lid, "raw_input": smi, "reason": "RDKit failed to parse SMILES."})
                    continue
                parsed.append((lid, mol, smi))
        else:
            for idx, ln in enumerate(lines, start=1):
                parts = ln.split()
                smi = parts[0]
                lid = sanitize_identifier(parts[1] if len(parts) > 1 else f"LIG_{idx:03d}", fallback=f"LIG_{idx:03d}")
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    rejected.append({"input_id": lid, "raw_input": ln, "reason": "RDKit failed to parse SMILES."})
                    continue
                parsed.append((lid, mol, smi))

    if input_path is not None:
        safe = validate_safe_path(
            input_path,
            must_exist=True,
            allowed_suffixes={".sdf", ".mol", ".mol2", ".smi", ".smiles", ".csv", ".tsv", ".txt"},
        )
        suf = safe.suffix.lower()
        if suf in (".sdf", ".mol"):
            suppl = safe_read_sdf(safe, remove_hs=False, sanitize=True)
            for idx, mol in enumerate(suppl, start=1):
                if mol is None:
                    rejected.append({"input_id": f"{safe.stem}_{idx}", "raw_input": str(safe.name), "reason": f"RDKit failed to sanitize SDF record #{idx}."})
                    continue
                raw_name = mol.GetProp("_Name").strip() if mol.HasProp("_Name") and mol.GetProp("_Name").strip() else f"{safe.stem}_{idx}"
                lid = sanitize_identifier(raw_name, fallback=f"LIG_{idx:03d}")
                smi = Chem.MolToSmiles(Chem.RemoveHs(mol), canonical=True)
                parsed.append((lid, mol, smi))
        elif suf == ".mol2":
            mol = safe_read_mol2_mol(safe, sanitize=True, remove_hs=False)
            if mol is None:
                rejected.append({"input_id": safe.stem, "raw_input": safe.name, "reason": "RDKit failed to parse MOL2 file."})
            else:
                lid = sanitize_identifier(safe.stem, fallback="LIG_001")
                parsed.append((lid, mol, Chem.MolToSmiles(Chem.RemoveHs(mol), canonical=True)))
        else:
            sub_p, sub_r = parse_ligand_inputs(smiles_text=safe.read_text(encoding="utf-8", errors="replace"))
            parsed.extend(sub_p)
            rejected.extend(sub_r)

    return parsed, rejected


def prepare_ligands(
    *,
    output_dir: str | Path,
    smiles_text: str | None = None,
    input_path: str | Path | None = None,
    ligands: list[dict[str, str]] | None = None,
    ph: float = 7.4,
    ph_window: float = 0.5,
    enumerate_protonation: bool = True,
    enumerate_tautomers: bool = True,
    max_tautomers: int = 4,
    enumerate_stereoisomers: bool = True,
    max_stereoisomers: int = 8,
    max_variants_per_ligand: int = 16,
    flexible_macrocycles: bool = True,
    min_flexible_ring_size: int = 7,
    num_conformers: int = 1,
    high_flex_mode: bool = False,
    exclude_pains: bool = False,
    exclude_brenk: bool = False,
    exclude_covalent_warheads: bool = False,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run full commercial-safe LigPrep + Epik preprocessing pipeline and compile Meeko PDBQTs."""
    t_start = time.perf_counter()
    out_dir = validate_safe_path(output_dir, allow_dir=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdbqt_dir = out_dir / "ligands_pdbqt"
    sdf_dir = out_dir / "ligands_sdf"
    pdbqt_dir.mkdir(exist_ok=True)
    sdf_dir.mkdir(exist_ok=True)
    # Clean stale per-variant files on directory reuse so previously quarantined/filtered compounds NEVER resurrect!
    for stale_p in pdbqt_dir.glob("*.pdbqt"):
        stale_p.unlink(missing_ok=True)
    for stale_s in sdf_dir.glob("*.sdf"):
        stale_s.unlink(missing_ok=True)

    parsed, rejected = parse_ligand_inputs(smiles_text=smiles_text, input_path=input_path, ligands=ligands)

    ph_min = max(0.0, float(ph) - abs(float(ph_window)))
    ph_max = min(14.0, float(ph) + abs(float(ph_window)))
    taut_enum = rdMolStandardize.TautomerEnumerator()
    taut_enum.SetMaxTautomers(max(1, min(int(max_tautomers), 16)))

    variants: list[PreparedLigandVariant] = []
    filtered_out: list[dict[str, Any]] = []
    combined_sdf_path = out_dir / "ligands_prepared.sdf"
    combined_mols: list[Chem.Mol] = []
    truncation_warnings: list[str] = []
    dimorphite_ok_count = 0
    dimorphite_fail_count = 0

    seen_parent_counts: dict[str, int] = {}

    for raw_id, raw_mol, raw_smi in parsed:
        count = seen_parent_counts.get(raw_id, 0) + 1
        seen_parent_counts[raw_id] = count
        parent_id = raw_id if count == 1 else f"{raw_id}_{count}"

        try:
            clean_mol, desalted, removed_frags = _standardize_and_desalt(raw_mol)
        except Exception as exc:
            rejected.append({"input_id": parent_id, "raw_input": raw_smi, "reason": f"Standardization/desalting failed: {exc}"})
            continue

        clean_smi = Chem.MolToSmiles(clean_mol, canonical=True)
        parent_warns: list[str] = []

        # 1. Physiological pH protonation via Dimorphite-DL (Apache-2.0) — surface failures honestly!
        if enumerate_protonation:
            try:
                prot_smiles = dimorphite_dl.protonate_smiles(
                    clean_smi,
                    ph_min=ph_min,
                    ph_max=ph_max,
                    max_variants=max(1, min(int(max_variants_per_ligand), 32)),
                    validate_output=True,
                )
                prot_smiles = list(dict.fromkeys(s for s in prot_smiles if s and Chem.MolFromSmiles(s) is not None))
                if not prot_smiles:
                    dimorphite_fail_count += 1
                    msg = f"Dimorphite-DL returned empty protonation list for `{parent_id}`; retained standardized neutral SMILES."
                    parent_warns.append(msg)
                    truncation_warnings.append(msg)
                    prot_smiles = [clean_smi]
                else:
                    dimorphite_ok_count += 1
            except Exception as exc:
                dimorphite_fail_count += 1
                msg = f"Dimorphite-DL protonation failed for `{parent_id}` ({exc}); retained standardized neutral SMILES."
                parent_warns.append(msg)
                truncation_warnings.append(msg)
                prot_smiles = [clean_smi]
        else:
            prot_smiles = [clean_smi]

        # 2. Tautomer + unspecified stereoisomer enumeration (deduplicated by isomeric canonical SMILES)
        state_mols: list[tuple[str, Chem.Mol, list[str], dict[str, Any]]] = []
        seen_iso_smi: set[str] = set()
        max_iso = max(1, min(int(max_stereoisomers), 32))

        for p_idx, p_smi in enumerate(prot_smiles, start=1):
            pmol = Chem.MolFromSmiles(p_smi)
            if pmol is None:
                continue
            taut_list = [pmol]
            if enumerate_tautomers and max_tautomers > 1:
                try:
                    tauts = list(taut_enum.Enumerate(pmol))
                    if tauts:
                        canon_t = taut_enum.Canonicalize(pmol)
                        taut_list = [canon_t]
                        seen_t = {Chem.MolToSmiles(canon_t, canonical=True)}
                        for tm in tauts:
                            ts = Chem.MolToSmiles(tm, canonical=True)
                            if ts not in seen_t and len(taut_list) < max_tautomers:
                                seen_t.add(ts)
                                taut_list.append(tm)
                except Exception:
                    taut_list = [pmol]

            for t_idx, tmol in enumerate(taut_list, start=1):
                warns: list[str] = list(parent_warns)
                iso_list: list[Chem.Mol] = [tmol]
                unassigned_chiral = [
                    c for c in Chem.FindMolChiralCenters(tmol, includeUnassigned=True) if c[1] == "?"
                ]
                unassigned_ez = [
                    si
                    for si in Chem.FindPotentialStereo(tmol)
                    if si.type == Chem.StereoType.Bond_Double and si.specified == Chem.StereoSpecified.Unspecified
                ]
                n_unspec_chiral = len(unassigned_chiral)
                n_unspec_ez = len(unassigned_ez)
                n_unspec = n_unspec_chiral + n_unspec_ez
                stereo_truncated = False
                unspec_retained = False

                if enumerate_stereoisomers and n_unspec > 0:
                    try:
                        if _HAS_CPP_STEREO:
                            cpp_opts = _rdes.StereoEnumerationOptions(
                                onlyUnassigned=True,
                                unique=True,
                                maxIsomers=max_iso,
                            )
                            enum_isomers = list(_rdes.StereoisomerEnumerator(tmol, cpp_opts))
                        else:
                            from rdkit.Chem.EnumerateStereoisomers import (
                                EnumerateStereoisomers,
                                StereoEnumerationOptions,
                            )

                            py_opts = StereoEnumerationOptions(
                                tryEmbedding=False,
                                onlyUnassigned=True,
                                unique=True,
                                maxIsomers=max_iso,
                            )
                            enum_isomers = list(EnumerateStereoisomers(tmol, options=py_opts))
                        if enum_isomers:
                            iso_list = enum_isomers
                            if 2**n_unspec > max_iso:
                                stereo_truncated = True
                                msg = (
                                    f"Truncated {2**n_unspec} possible chiral/E-Z stereoisomers "
                                    f"to max_stereoisomers={max_iso}."
                                )
                                warns.append(msg)
                                truncation_warnings.append(f"Parent `{parent_id}`: {msg}")
                        else:
                            iso_list = [tmol]
                            unspec_retained = True
                            msg = (
                                f"Stereoisomer enumerator returned empty for `{parent_id}`; retained "
                                f"{n_unspec_chiral} unspecified chiral and {n_unspec_ez} E/Z center(s)."
                            )
                            warns.append(msg)
                            truncation_warnings.append(msg)
                    except Exception:
                        iso_list = [tmol]
                        unspec_retained = True
                        msg = f"Stereoisomer enumeration failed for `{parent_id}`; retained unspecified stereocenters."
                        warns.append(msg)
                        truncation_warnings.append(msg)
                elif n_unspec > 0:
                    unspec_retained = True
                    warns.append(
                        f"Retained {n_unspec_chiral} unspecified chiral center(s) and {n_unspec_ez} unspecified E/Z bond(s) "
                        "(enumerate_stereoisomers=False)."
                    )

                stereo_meta = {
                    "unspecified_chiral_count": n_unspec_chiral,
                    "unspecified_ez_count": n_unspec_ez,
                    "stereo_truncated": stereo_truncated,
                    "unspecified_stereo_retained": unspec_retained,
                }
                added_for_taut = 0
                for s_idx, smol in enumerate(iso_list, start=1):
                    iso_smi = Chem.MolToSmiles(smol, canonical=True, isomericSmiles=True)
                    if iso_smi in seen_iso_smi:
                        continue
                    if len(state_mols) >= max_variants_per_ligand:
                        trunc_msg = (
                            f"Parent `{parent_id}` truncated enumerated protonation/tautomer/stereo states at "
                            f"max_variants_per_ligand={max_variants_per_ligand}."
                        )
                        truncation_warnings.append(trunc_msg)
                        if len(iso_list) > 1 and n_unspec > 0:
                            # Mark already-queued stereoisomers for this tautomer as stereo-truncated!
                            stereo_meta["stereo_truncated"] = True
                            for prev_idx in range(len(state_mols) - added_for_taut, len(state_mols)):
                                state_mols[prev_idx][2].append(trunc_msg)
                        break
                    seen_iso_smi.add(iso_smi)
                    vid = f"{parent_id}_p{p_idx}_t{t_idx}_s{s_idx}"
                    state_mols.append((vid, smol, list(warns), stereo_meta))
                    added_for_taut += 1
                if len(state_mols) >= max_variants_per_ligand:
                    break
            if len(state_mols) >= max_variants_per_ligand:
                break

        # 3. 3D ETKDGv3 (single or multi-conformer cluster) + MMFF94s/UFF + Meeko PDBQT compilation
        for vid, smol, warns, stereo_meta in state_mols:
            ri = smol.GetRingInfo()
            ring_sizes = [len(r) for r in ri.AtomRings()]
            max_ring = max(ring_sizes) if ring_sizes else 0
            is_macro = max_ring >= 12
            rotb = int(rdMolDescriptors.CalcNumRotatableBonds(smol))
            use_macro_torsions = bool(is_macro or (high_flex_mode and max_ring >= 7))
            eff_n_confs = max(1, min(int(num_conformers), 16))
            if high_flex_mode and eff_n_confs == 1 and (max_ring >= 7 or rotb >= 8):
                eff_n_confs = 4

            if is_macro:
                warns.append(f"Macrocycle detected (max ring size={max_ring}); enabled ETKDGv3 macrocycle torsion rules.")
            if high_flex_mode and eff_n_confs > 1:
                warns.append(
                    f"High-flexibility mode enabled (max_ring={max_ring}, RotB={rotb}); generated up to {eff_n_confs} RMS-pruned ETKDGv3 conformers."
                )

            iso_smi = Chem.MolToSmiles(smol, canonical=True, isomericSmiles=True)
            formal_q = int(Chem.GetFormalCharge(smol))
            mw = round(float(Descriptors.MolWt(smol)), 2)
            logp = round(float(Crippen.MolLogP(smol)), 2)
            tpsa = round(float(rdMolDescriptors.CalcTPSA(smol)), 2)
            hbd = int(rdMolDescriptors.CalcNumHBD(smol))
            hba = int(rdMolDescriptors.CalcNumHBA(smol))
            qed_val = round(float(QED.qed(smol)), 3)
            lip_v = int(mw > 500) + int(logp > 5) + int(hbd > 5) + int(hba > 10)
            pains, brenk = _detect_alerts(smol)
            warheads = _detect_warheads(smol)
            chelators = _detect_metal_chelators(smol)
            chiral_cnt = len(Chem.FindMolChiralCenters(smol, includeUnassigned=False))
            physchem_alerts = _compute_physchem_alerts(
                mw=mw,
                logp=logp,
                tpsa=tpsa,
                hbd=hbd,
                hba=hba,
                rotb=rotb,
                is_macrocycle=is_macro,
                stereo_truncated=bool(stereo_meta["stereo_truncated"]),
                unspecified_stereo_retained=bool(stereo_meta["unspecified_stereo_retained"]),
            )

            # Optional explicit non-destructive MedChem filters (transparently logged into filtered_out_variants[], NEVER silently dropped!)
            filter_reasons: list[str] = []
            if exclude_pains and pains:
                filter_reasons.append(f"PAINS: {'; '.join(pains[:3])}")
            if exclude_brenk and brenk:
                filter_reasons.append(f"BRENK: {'; '.join(brenk[:3])}")
            if exclude_covalent_warheads and warheads:
                filter_reasons.append(f"COVALENT_WARHEAD: {'; '.join(w['warhead'] for w in warheads)}")
            if filter_reasons:
                filtered_out.append(
                    {
                        "variant_id": vid,
                        "parent_id": parent_id,
                        "canonical_smiles": iso_smi,
                        "pains_alerts": pains,
                        "brenk_alerts": brenk,
                        "covalent_warheads": warheads,
                        "filter_reasons": filter_reasons,
                    }
                )
                continue

            try:
                conf_entries = _compute_3d_conformers(
                    smol,
                    seed=seed,
                    is_macrocycle=use_macro_torsions,
                    num_conformers=eff_n_confs,
                )
            except Exception as exc:
                rejected.append({"input_id": vid, "raw_input": raw_smi, "reason": f"3D conformer generation failed: {exc}"})
                continue

            for c_idx, (mol3d, ff_name, energy, chiral_ok) in enumerate(conf_entries, start=1):
                c_vid = vid if len(conf_entries) == 1 else f"{vid}_c{c_idx}"
                c_warns = list(warns)
                if not chiral_ok:
                    c_warns.append("Post-3D chirality audit detected a stereocenter mismatch after minimization.")

                if pains or warheads or not chiral_ok:
                    medchem_status = "ALERT"
                elif brenk or physchem_alerts:
                    medchem_status = "WARN"
                else:
                    medchem_status = "CLEAN"

                # Attach metadata properties to SDF record
                mol3d.SetProp("_Name", c_vid)
                mol3d.SetProp("parent_id", parent_id)
                mol3d.SetProp("canonical_smiles", iso_smi)
                mol3d.SetProp("formal_charge", str(formal_q))
                mol3d.SetProp("conformer_index", str(c_idx))
                mol3d.SetProp("MW", str(mw))
                mol3d.SetProp("LogP", str(logp))
                mol3d.SetProp("TPSA", str(tpsa))
                mol3d.SetProp("HBD", str(hbd))
                mol3d.SetProp("HBA", str(hba))
                mol3d.SetProp("RotB", str(rotb))
                mol3d.SetProp("PAINS", ";".join(pains))
                mol3d.SetProp("BRENK", ";".join(brenk))
                mol3d.SetProp("MEDCHEM_STATUS", medchem_status)

                per_sdf = sdf_dir / f"{c_vid}.sdf"
                safe_write_sdf([mol3d], per_sdf)
                combined_mols.append(mol3d)

                pdbqt_str, pdbqt_err = _compile_ligand_pdbqt(
                    mol3d,
                    flexible_macrocycles=flexible_macrocycles,
                    min_flexible_ring_size=min_flexible_ring_size,
                )
                pdbqt_path_str: str | None = None
                if pdbqt_str is not None:
                    p_file = pdbqt_dir / f"{c_vid}.pdbqt"
                    p_file.write_text(pdbqt_str, encoding="utf-8", newline="\n")
                    pdbqt_path_str = str(p_file)
                elif pdbqt_err:
                    c_warns.append(pdbqt_err)

                variants.append(
                    PreparedLigandVariant(
                        variant_id=c_vid,
                        parent_id=parent_id,
                        canonical_smiles=iso_smi,
                        input_smiles=raw_smi,
                        desalted=desalted,
                        removed_fragments=removed_frags,
                        formal_charge=formal_q,
                        mw=mw,
                        logp=logp,
                        tpsa=tpsa,
                        hbd=hbd,
                        hba=hba,
                        rotatable_bonds=rotb,
                        ring_count=len(ring_sizes),
                        max_ring_size=max_ring,
                        is_macrocycle=is_macro,
                        qed=qed_val,
                        lipinski_violations=lip_v,
                        pains_alerts=pains,
                        brenk_alerts=brenk,
                        covalent_warheads=warheads,
                        chiral_centers_count=chiral_cnt,
                        chirality_verified=chiral_ok,
                        force_field=ff_name,
                        minimized_energy_kcal=energy,
                        sdf_path=str(per_sdf),
                        pdbqt_path=pdbqt_path_str,
                        conformer_index=c_idx,
                        unspecified_chiral_count=int(stereo_meta["unspecified_chiral_count"]),
                        unspecified_ez_count=int(stereo_meta["unspecified_ez_count"]),
                        stereo_truncated=bool(stereo_meta["stereo_truncated"]),
                        unspecified_stereo_retained=bool(stereo_meta["unspecified_stereo_retained"]),
                        physchem_alerts=physchem_alerts,
                        metal_chelator_motifs=chelators,
                        medchem_status=medchem_status,
                        warnings=c_warns,
                    )
                )

    safe_write_sdf(combined_mols, combined_sdf_path)
    elapsed_s = max(1e-4, time.perf_counter() - t_start)

    # Write formula-safe canonical SMILES table for Boltz-2 / Chai-1 / downstream consumption
    smiles_csv = out_dir / "canonical_smiles.csv"
    with smiles_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "variant_id",
                "parent_id",
                "canonical_smiles",
                "formal_charge",
                "mw",
                "logp",
                "tpsa",
                "rotb",
                "pains_count",
                "brenk_count",
                "warhead_count",
                "medchem_status",
            ]
        )
        for v in variants:
            w.writerow(
                [
                    sanitize_csv_cell(v.variant_id),
                    sanitize_csv_cell(v.parent_id),
                    sanitize_csv_cell(v.canonical_smiles),
                    v.formal_charge,
                    v.mw,
                    v.logp,
                    v.tpsa,
                    v.rotatable_bonds,
                    len(v.pains_alerts),
                    len(v.brenk_alerts),
                    len(v.covalent_warheads),
                    sanitize_csv_cell(v.medchem_status),
                ]
            )

    prepared_parent_ids = {v.parent_id for v in variants}
    filtered_parent_ids = {fv["parent_id"] for fv in filtered_out}
    medchem_summary = {
        "clean_variants": sum(1 for v in variants if v.medchem_status == "CLEAN"),
        "warn_variants": sum(1 for v in variants if v.medchem_status == "WARN"),
        "alert_variants": sum(1 for v in variants if v.medchem_status == "ALERT"),
        "pains_flagged_variants": sum(1 for v in variants if v.pains_alerts),
        "brenk_flagged_variants": sum(1 for v in variants if v.brenk_alerts),
        "warhead_flagged_variants": sum(1 for v in variants if v.covalent_warheads),
        "quarantined_pains_variants": sum(1 for fv in filtered_out if fv.get("pains_alerts")),
        "quarantined_brenk_variants": sum(1 for fv in filtered_out if fv.get("brenk_alerts")),
        "quarantined_warhead_variants": sum(1 for fv in filtered_out if fv.get("covalent_warheads")),
        "unspecified_stereo_variants": sum(1 for v in variants if (v.unspecified_chiral_count + v.unspecified_ez_count) > 0),
        "stereo_truncated_variants": sum(1 for v in variants if v.stereo_truncated),
        "macrocycle_variants": sum(1 for v in variants if v.is_macrocycle),
        "metal_chelator_variants": sum(1 for v in variants if v.metal_chelator_motifs),
        "metal_chelator_note": "Informational metal-binding donor pharmacophore motifs (does not alter CLEAN/WARN/ALERT status).",
        "physchem_flagged_variants": sum(1 for v in variants if v.physchem_alerts),
        "filtered_out_variants": len(filtered_out),
    }

    report = {
        "input_count": len(parsed) + len(rejected),
        "parsed_parents": len(parsed),
        "accepted_parents": len(prepared_parent_ids | filtered_parent_ids),
        "prepared_parents": len(prepared_parent_ids),
        "prepared_variants_count": len(variants),
        "filtered_out_count": len(filtered_out),
        "rejected_count": len(rejected),
        "ph": ph,
        "ph_range": [round(ph_min, 2), round(ph_max, 2)],
        "medchem_filters_applied": {
            "exclude_pains": bool(exclude_pains),
            "exclude_brenk": bool(exclude_brenk),
            "exclude_covalent_warheads": bool(exclude_covalent_warheads),
        },
        "medchem_alert_summary": medchem_summary,
        "throughput": {
            "elapsed_seconds": round(elapsed_s, 3),
            "parents_per_sec": round(len(prepared_parent_ids) / elapsed_s, 2),
            "variants_per_sec": round(len(variants) / elapsed_s, 2),
        },
        "backends": {
            "standardizer": {"engine": "rdkit.Chem.MolStandardize", "license": "BSD-3-Clause", "invoked": True},
            "protonation": {
                "engine": "dimorphite-dl",
                "license": "Apache-2.0",
                "installed": True,
                "invoked": bool(enumerate_protonation and dimorphite_ok_count > 0),
                "succeeded_parents": dimorphite_ok_count,
                "failed_parents": dimorphite_fail_count,
            },
            "pdbqt_compiler": {
                "engine": "meeko",
                "version": getattr(meeko, "__version__", "unknown"),
                "license": "LGPL-2.1 (unmodified external wheel)",
                "invoked": True,
            },
            "medchem_alerts": {
                "engine": "rdkit.Chem.FilterCatalog (PAINS + BRENK) + RDKit SMARTS",
                "license": "BSD-3-Clause",
                "invoked": True,
            },
            "uni_pka": {
                "installed": importlib.util.find_spec("unipka") is not None,
                "invoked": False,
                "license": "Apache-2.0",
            },
            "molgpka": {
                "installed": importlib.util.find_spec("molgpka") is not None,
                "invoked": False,
                "license": "MIT",
            },
        },
        "combined_sdf": str(combined_sdf_path),
        "pdbqt_dir": str(pdbqt_dir),
        "smiles_csv": str(smiles_csv),
        "variants": [v.to_dict() for v in variants],
        "filtered_out_variants": filtered_out,
        "rejected_ligands": rejected,
        "warnings": sorted(set(truncation_warnings)),
    }
    report_path = out_dir / "ligand_prep_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    report["report_path"] = str(report_path)
    return report
