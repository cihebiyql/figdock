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
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import dimorphite_dl
import meeko
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import QED, AllChem, Crippen, Descriptors, FilterCatalog, rdMolDescriptors

try:
    from rdkit.Chem.rdEnumerateStereoisomers import (
        StereoEnumerationOptions,
    )
    from rdkit.Chem.rdEnumerateStereoisomers import (
        StereoisomerEnumerator as EnumerateStereoisomers,
    )
except ImportError:
    from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions
from rdkit.Chem.MolStandardize import rdMolStandardize

from figdock.compat import safe_read_mol2_mol, safe_read_sdf, safe_write_sdf
from figdock.security import sanitize_csv_cell, sanitize_identifier, validate_safe_path

RDLogger.DisableLog("rdApp.warning")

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


def _build_single_catalog(cat_enum: Any) -> FilterCatalog.FilterCatalog:
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(cat_enum)
    return FilterCatalog.FilterCatalog(params)


_PAINS_CATALOG = _build_single_catalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
_BRENK_CATALOG = _build_single_catalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
_COMPILED_WARHEADS: list[tuple[str, Chem.Mol]] = [
    (name, pat) for name, smarts in _WARHEAD_SMARTS if (pat := Chem.MolFromSmarts(smarts)) is not None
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
                    energy = round(float(ff.CalcEnergy()), 3)
                    force_field = "MMFF94s"
        if force_field == "none" and AllChem.UFFHasAllMoleculeParams(mol3d):
            uff = AllChem.UFFGetMoleculeForceField(mol3d, confId=cid)
            if uff is not None:
                uff.Minimize(maxIts=500)
                energy = round(float(uff.CalcEnergy()), 3)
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


def _compile_ligand_pdbqt(
    mol3d: Chem.Mol,
    *,
    flexible_macrocycles: bool = True,
) -> tuple[str | None, str | None]:
    """Compile a 3D RDKit molecule with explicit Hs into PDBQT via unmodified Meeko wheel."""
    try:
        mk_prep = meeko.MoleculePreparation(rigid_macrocycles=not flexible_macrocycles)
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
    seed: int = 2026,
) -> dict[str, Any]:
    """Run full commercial-safe LigPrep + Epik preprocessing pipeline and compile Meeko PDBQTs."""
    out_dir = validate_safe_path(output_dir, allow_dir=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdbqt_dir = out_dir / "ligands_pdbqt"
    sdf_dir = out_dir / "ligands_sdf"
    pdbqt_dir.mkdir(exist_ok=True)
    sdf_dir.mkdir(exist_ok=True)

    parsed, rejected = parse_ligand_inputs(smiles_text=smiles_text, input_path=input_path, ligands=ligands)

    ph_min = max(0.0, float(ph) - abs(float(ph_window)))
    ph_max = min(14.0, float(ph) + abs(float(ph_window)))
    taut_enum = rdMolStandardize.TautomerEnumerator()
    taut_enum.SetMaxTautomers(max(1, min(int(max_tautomers), 16)))

    variants: list[PreparedLigandVariant] = []
    combined_sdf_path = out_dir / "ligands_prepared.sdf"
    combined_mols: list[Chem.Mol] = []
    truncation_warnings: list[str] = []

    seen_parent_counts: dict[str, int] = {}

    for raw_id, raw_mol, raw_smi in parsed:
        # Ensure unique parent IDs across duplicates
        count = seen_parent_counts.get(raw_id, 0) + 1
        seen_parent_counts[raw_id] = count
        parent_id = raw_id if count == 1 else f"{raw_id}_{count}"

        try:
            clean_mol, desalted, removed_frags = _standardize_and_desalt(raw_mol)
        except Exception as exc:
            rejected.append({"input_id": parent_id, "raw_input": raw_smi, "reason": f"Standardization/desalting failed: {exc}"})
            continue

        clean_smi = Chem.MolToSmiles(clean_mol, canonical=True)

        # 1. Physiological pH protonation via Dimorphite-DL (Apache-2.0)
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
                    prot_smiles = [clean_smi]
            except Exception:
                prot_smiles = [clean_smi]
        else:
            prot_smiles = [clean_smi]

        # 2. Tautomer + unspecified stereoisomer enumeration (deduplicated by isomeric canonical SMILES)
        state_mols: list[tuple[str, Chem.Mol, list[str]]] = []
        seen_iso_smi: set[str] = set()
        stereo_opts = StereoEnumerationOptions(
            tryEmbedding=False,
            onlyUnassigned=True,
            unique=True,
            maxIsomers=max(1, min(int(max_stereoisomers), 32)),
        )

        for p_idx, p_smi in enumerate(prot_smiles, start=1):
            pmol = Chem.MolFromSmiles(p_smi)
            if pmol is None:
                continue
            taut_list = [pmol]
            if enumerate_tautomers and max_tautomers > 1:
                try:
                    tauts = list(taut_enum.Enumerate(pmol))
                    if tauts:
                        # Prefer canonical tautomer first, then up to max_tautomers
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
                warns: list[str] = []
                iso_list: list[Chem.Mol] = [tmol]
                if enumerate_stereoisomers:
                    unassigned_chiral = [
                        c for c in Chem.FindMolChiralCenters(tmol, includeUnassigned=True) if c[1] == "?"
                    ]
                    # Also detect unspecified E/Z stereogenic double bonds!
                    Chem.FindPotentialStereo(tmol)
                    unassigned_ez = [
                        si
                        for si in Chem.FindPotentialStereo(tmol)
                        if si.type == Chem.StereoType.Bond_Double and si.specified == Chem.StereoSpecified.Unspecified
                    ]
                    n_unspec = len(unassigned_chiral) + len(unassigned_ez)
                    if n_unspec > 0:
                        try:
                            enum_isomers = list(EnumerateStereoisomers(tmol, options=stereo_opts))
                            if enum_isomers:
                                iso_list = enum_isomers
                                if 2**n_unspec > stereo_opts.maxIsomers:
                                    warns.append(
                                        f"Truncated {2**n_unspec} possible chiral/E-Z stereoisomers to max_stereoisomers={stereo_opts.maxIsomers}."
                                    )
                        except Exception:
                            iso_list = [tmol]

                for s_idx, smol in enumerate(iso_list, start=1):
                    iso_smi = Chem.MolToSmiles(smol, canonical=True, isomericSmiles=True)
                    if iso_smi in seen_iso_smi:
                        continue
                    if len(state_mols) >= max_variants_per_ligand:
                        truncation_warnings.append(
                            f"Parent `{parent_id}` truncated enumerated protonation/tautomer/stereo states at max_variants_per_ligand={max_variants_per_ligand}."
                        )
                        break
                    seen_iso_smi.add(iso_smi)
                    vid = f"{parent_id}_p{p_idx}_t{t_idx}_s{s_idx}"
                    state_mols.append((vid, smol, list(warns)))
                if len(state_mols) >= max_variants_per_ligand:
                    break
            if len(state_mols) >= max_variants_per_ligand:
                break

        # 3. 3D ETKDGv3 + MMFF94s/UFF + Meeko PDBQT compilation
        for vid, smol, warns in state_mols:
            ri = smol.GetRingInfo()
            ring_sizes = [len(r) for r in ri.AtomRings()]
            max_ring = max(ring_sizes) if ring_sizes else 0
            is_macro = max_ring >= 12
            if is_macro:
                warns.append(f"Macrocycle detected (max ring size={max_ring}); enabled ETKDGv3 macrocycle torsion rules.")

            try:
                mol3d, ff_name, energy, chiral_ok = _compute_3d_conformer(
                    smol,
                    seed=seed,
                    is_macrocycle=is_macro,
                )
            except Exception as exc:
                rejected.append({"input_id": vid, "raw_input": raw_smi, "reason": f"3D conformer generation failed: {exc}"})
                continue

            if not chiral_ok:
                warns.append("Post-3D chirality audit detected a stereocenter mismatch after minimization.")

            iso_smi = Chem.MolToSmiles(smol, canonical=True, isomericSmiles=True)
            formal_q = int(Chem.GetFormalCharge(smol))
            mw = round(float(Descriptors.MolWt(smol)), 2)
            logp = round(float(Crippen.MolLogP(smol)), 2)
            tpsa = round(float(rdMolDescriptors.CalcTPSA(smol)), 2)
            hbd = int(rdMolDescriptors.CalcNumHBD(smol))
            hba = int(rdMolDescriptors.CalcNumHBA(smol))
            rotb = int(rdMolDescriptors.CalcNumRotatableBonds(smol))
            qed_val = round(float(QED.qed(smol)), 3)
            lip_v = int(mw > 500) + int(logp > 5) + int(hbd > 5) + int(hba > 10)
            pains, brenk = _detect_alerts(smol)
            warheads = _detect_warheads(smol)
            chiral_cnt = len(Chem.FindMolChiralCenters(smol, includeUnassigned=False))

            # Attach metadata properties to SDF record
            mol3d.SetProp("_Name", vid)
            mol3d.SetProp("parent_id", parent_id)
            mol3d.SetProp("canonical_smiles", iso_smi)
            mol3d.SetProp("formal_charge", str(formal_q))
            mol3d.SetProp("MW", str(mw))
            mol3d.SetProp("LogP", str(logp))
            mol3d.SetProp("TPSA", str(tpsa))
            mol3d.SetProp("HBD", str(hbd))
            mol3d.SetProp("HBA", str(hba))
            mol3d.SetProp("RotB", str(rotb))
            mol3d.SetProp("PAINS", ";".join(pains))

            per_sdf = sdf_dir / f"{vid}.sdf"
            safe_write_sdf([mol3d], per_sdf)
            combined_mols.append(mol3d)

            pdbqt_str, pdbqt_err = _compile_ligand_pdbqt(mol3d, flexible_macrocycles=flexible_macrocycles)
            pdbqt_path_str: str | None = None
            if pdbqt_str is not None:
                p_file = pdbqt_dir / f"{vid}.pdbqt"
                p_file.write_text(pdbqt_str, encoding="utf-8", newline="\n")
                pdbqt_path_str = str(p_file)
            elif pdbqt_err:
                warns.append(pdbqt_err)

            variants.append(
                PreparedLigandVariant(
                    variant_id=vid,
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
                    warnings=warns,
                )
            )

    safe_write_sdf(combined_mols, combined_sdf_path)

    # Write formula-safe canonical SMILES table for Boltz-2 / Chai-1 / downstream consumption
    smiles_csv = out_dir / "canonical_smiles.csv"
    with smiles_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variant_id", "parent_id", "canonical_smiles", "formal_charge", "mw", "logp", "tpsa", "pains_count"])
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
                    len(v.pains_alerts),
                ]
            )

    report = {
        "input_count": len(parsed) + len(rejected),
        "accepted_parents": len(parsed),
        "prepared_variants_count": len(variants),
        "rejected_count": len(rejected),
        "ph": ph,
        "ph_range": [round(ph_min, 2), round(ph_max, 2)],
        "backends": {
            "standardizer": {"engine": "rdkit.Chem.MolStandardize", "license": "BSD-3-Clause", "invoked": True},
            "protonation": {
                "engine": "dimorphite-dl",
                "license": "Apache-2.0",
                "installed": True,
                "invoked": bool(enumerate_protonation),
            },
            "pdbqt_compiler": {
                "engine": "meeko",
                "version": getattr(meeko, "__version__", "unknown"),
                "license": "LGPL-2.1 (unmodified external wheel)",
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
        "rejected_ligands": rejected,
        "warnings": sorted(set(truncation_warnings)),
    }
    report_path = out_dir / "ligand_prep_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    report["report_path"] = str(report_path)
    return report
