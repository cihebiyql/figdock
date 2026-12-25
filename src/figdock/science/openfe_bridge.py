"""OpenFE (MIT) + Kartograf (MIT) RBFE free-energy perturbation network bridge.

Honesty & execution fidelity guarantees:
  - Uses real `kartograf.KartografAtomMapper` (MIT) when installed; otherwise honestly sets
    `active_mapper = "rdkit_2d_mcs_fallback"` (NEVER claims Kartograf or 3D spatial overlap when absent!).
  - Performs genuine 3D shared-core MCS alignment (`AllChem.ConstrainedEmbed` / `rdMolAlign.AlignMol`)
    on SMILES-derived ligands before writing `ligands_aligned.sdf` (recording core alignment RMSD).
  - Automatic FEP risk pre-flight interceptor:
      * RED alert on net charge change (`delta_charge != 0`) -> split iso-charge groups or ABFE/SepTop.
      * RED alert on macrocycle ring opening/closing (ring size >= 12).
      * AMBER alert on large heavy-atom perturbation (> 12 heavy atoms) or low MCS coverage (< 0.50).
  - Exports self-contained `openfe_project/` containing `run_openfe_planned.py` which builds and executes
    the EXACT FigDock-planned edge list (respecting MST/Star/LOMAP selection & optional `--skip-red-alerts`)
    into genuine `gufe.Transformation` JSONs for `openfe quickrun` + `openfe gather`.
  - Parses real `openfe gather --report dg` headers (`DG(MLE) (kcal/mol)` etc.) and raises on 0 parsed rows.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import shlex
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from xml.sax.saxutils import escape

import networkx as nx
from rdkit import Chem
from rdkit.Chem import AllChem, rdFMCS, rdMolAlign

from figdock.compat import safe_read_sdf, safe_write_sdf
from figdock.security import safe_hex_color, sanitize_identifier, validate_safe_path


def check_openfe_ecosystem() -> dict[str, Any]:
    """Honestly probe OpenFE / gufe / Kartograf installation status."""
    has_openfe = importlib.util.find_spec("openfe") is not None
    has_gufe = importlib.util.find_spec("gufe") is not None
    has_kartograf = importlib.util.find_spec("kartograf") is not None
    return {
        "openfe": {"installed": has_openfe, "license": "MIT"},
        "gufe": {"installed": has_gufe, "license": "MIT"},
        "kartograf": {"installed": has_kartograf, "license": "MIT"},
        "local_execution_ready": bool(has_openfe and has_gufe and has_kartograf),
        "install_hint": "Install on Linux/WSL2 CUDA node: `conda install -c conda-forge openfe kartograf openmm` (MIT).",
    }


def _align_congeneric_series_3d(loaded: list[dict[str, Any]]) -> None:
    """Align SMILES-derived 3D ligands onto the reference ligand's shared MCS core so `ligands_aligned.sdf` is genuinely aligned."""
    if len(loaded) < 2:
        return
    ref = loaded[0]
    ref_mol: Chem.Mol = ref["mol"]
    ref_no_h: Chem.Mol = ref["mol_no_h"]
    ref["aligned_to_reference"] = True
    ref["core_alignment_rmsd_a"] = 0.0

    for item in loaded[1:]:
        if item.get("from_docked_3d"):
            item["aligned_to_reference"] = True
            item["core_alignment_rmsd_a"] = None
            continue
        m_nh: Chem.Mol = item["mol_no_h"]
        mcs = rdFMCS.FindMCS(
            [ref_no_h, m_nh],
            ringMatchesRingOnly=True,
            completeRingsOnly=True,
            atomCompare=rdFMCS.AtomCompare.CompareElements,
            timeout=5,
        )
        if not mcs or mcs.numAtoms < 3:
            item["aligned_to_reference"] = False
            item["core_alignment_rmsd_a"] = None
            continue
        core = Chem.MolFromSmarts(mcs.smartsString)
        if core is None:
            item["aligned_to_reference"] = False
            item["core_alignment_rmsd_a"] = None
            continue
        ref_match = ref_mol.GetSubstructMatch(core)
        prb_match = item["mol"].GetSubstructMatch(core)
        if not ref_match or not prb_match or len(ref_match) != len(prb_match):
            item["aligned_to_reference"] = False
            item["core_alignment_rmsd_a"] = None
            continue
        # First try ConstrainedEmbed onto reference core coordinates; fallback to rigid 3D AlignMol
        aligned_ok = False
        core_rmsd: float | None = None
        try:
            # Build 3D core template extracted from ref_mol coordinates
            rw_core = Chem.RWMol()
            ref_conf = ref_mol.GetConformer()
            idx_map = {}
            for ref_idx in ref_match:
                idx_map[ref_idx] = rw_core.AddAtom(Chem.Atom(ref_mol.GetAtomWithIdx(ref_idx).GetAtomicNum()))
            for b in ref_mol.GetBonds():
                u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                if u in idx_map and v in idx_map:
                    rw_core.AddBond(idx_map[u], idx_map[v], b.GetBondType())
            core_3d = rw_core.GetMol()
            c_conf = Chem.Conformer(core_3d.GetNumAtoms())
            for ref_idx, new_idx in idx_map.items():
                c_conf.SetAtomPosition(new_idx, ref_conf.GetAtomPosition(ref_idx))
            core_3d.AddConformer(c_conf, assignId=True)
            Chem.SanitizeMol(core_3d)
            emb = AllChem.ConstrainedEmbed(Chem.Mol(item["mol"]), core_3d, useTethers=True, randomseed=2026)
            emb.SetProp("_Name", item["ligand_id"])
            item["mol"] = emb
            prb_match_new = emb.GetSubstructMatch(core)
            if prb_match_new and len(prb_match_new) == len(ref_match):
                atom_map = list(zip(prb_match_new, ref_match, strict=True))
                core_rmsd = round(float(rdMolAlign.AlignMol(emb, ref_mol, atomMap=atom_map)), 3)
                aligned_ok = True
        except Exception:
            try:
                atom_map = list(zip(prb_match, ref_match, strict=True))
                core_rmsd = round(float(rdMolAlign.AlignMol(item["mol"], ref_mol, atomMap=atom_map)), 3)
                aligned_ok = True
            except Exception:
                aligned_ok = False
        item["aligned_to_reference"] = aligned_ok
        item["core_alignment_rmsd_a"] = core_rmsd


def _load_ligands_for_openfe(
    *,
    sdf_paths: list[str | Path] | None = None,
    ligands: list[dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Load 3D RDKit molecules (embedding & MCS-aligning 3D if SMILES supplied) for RBFE network planning."""
    loaded: list[dict[str, Any]] = []
    seen_ids: dict[str, int] = {}

    def _unique_lid(raw: str, fallback: str) -> str:
        base = sanitize_identifier(raw, fallback=fallback)
        cnt = seen_ids.get(base, 0) + 1
        seen_ids[base] = cnt
        return base if cnt == 1 else f"{base}_{cnt}"

    if sdf_paths:
        for p in sdf_paths:
            safe = validate_safe_path(p, must_exist=True, allowed_suffixes={".sdf", ".mol"})
            mols = safe_read_sdf(safe, remove_hs=False, sanitize=True)
            for idx, mol in enumerate(mols, start=1):
                if mol is None:
                    continue
                raw_name = mol.GetProp("_Name").strip() if mol.HasProp("_Name") and mol.GetProp("_Name").strip() else f"{safe.stem}_{idx}"
                lid = _unique_lid(raw_name, fallback=f"LIG_{len(loaded) + 1}")
                mol.SetProp("_Name", lid)
                no_h = Chem.RemoveHs(mol)
                loaded.append(
                    {
                        "ligand_id": lid,
                        "mol": mol,
                        "mol_no_h": no_h,
                        "smiles": Chem.MolToSmiles(no_h, canonical=True),
                        "formal_charge": int(Chem.GetFormalCharge(no_h)),
                        "heavy_atoms": int(no_h.GetNumHeavyAtoms()),
                        "max_ring_size": max((len(r) for r in no_h.GetRingInfo().AtomRings()), default=0),
                        "from_docked_3d": True,
                    }
                )

    if ligands:
        for idx, item in enumerate(ligands, start=1):
            lid = _unique_lid(str(item.get("ligand_id") or item.get("id") or f"LIG_{idx:03d}"), fallback=f"LIG_{idx:03d}")
            smi = (item.get("canonical_smiles") or item.get("smiles") or "").strip()
            if not smi:
                continue
            no_h = Chem.MolFromSmiles(smi)
            if no_h is None:
                raise ValueError(f"Invalid SMILES for OpenFE ligand `{lid}`: {smi}")
            mol3d = Chem.AddHs(no_h)
            params = AllChem.ETKDGv3()
            params.randomSeed = 2026 + idx
            if AllChem.EmbedMolecule(mol3d, params) >= 0 and AllChem.MMFFHasAllMoleculeParams(mol3d):
                AllChem.MMFFOptimizeMolecule(mol3d, maxIters=200)
            mol3d.SetProp("_Name", lid)
            loaded.append(
                {
                    "ligand_id": lid,
                    "mol": mol3d,
                    "mol_no_h": no_h,
                    "smiles": Chem.MolToSmiles(no_h, canonical=True),
                    "formal_charge": int(Chem.GetFormalCharge(no_h)),
                    "heavy_atoms": int(no_h.GetNumHeavyAtoms()),
                    "max_ring_size": max((len(r) for r in no_h.GetRingInfo().AtomRings()), default=0),
                    "from_docked_3d": False,
                }
            )

    if len(loaded) < 2:
        raise ValueError("OpenFE RBFE network planning requires at least 2 valid ligands.")

    _align_congeneric_series_3d(loaded)
    for entry in loaded:
        entry["mol"].SetProp("_Name", entry["ligand_id"])
    return loaded


def _try_kartograf_mapping(a: dict[str, Any], b: dict[str, Any]) -> dict[int, int] | None:
    """Invoke genuine `kartograf.KartografAtomMapper` when both `kartograf` and `gufe` are installed."""
    if importlib.util.find_spec("kartograf") is None or importlib.util.find_spec("gufe") is None:
        return None
    try:
        from gufe import SmallMoleculeComponent
        from kartograf import KartografAtomMapper

        comp_a = SmallMoleculeComponent.from_rdkit(a["mol"], name=a["ligand_id"])
        comp_b = SmallMoleculeComponent.from_rdkit(b["mol"], name=b["ligand_id"])
        mapper = KartografAtomMapper(atom_max_distance=0.95)
        mapping = next(mapper.suggest_mappings(comp_a, comp_b), None)
        if mapping is None:
            return None
        return {int(k): int(v) for k, v in mapping.componentA_to_componentB.items()}
    except Exception:
        return None


def _compute_pair_mapping(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Compute pairwise atom mapping (Kartograf 3D if installed, else RDKit 2D MCS) and FEP risk alerts."""
    m1: Chem.Mol = a["mol_no_h"]
    m2: Chem.Mol = b["mol_no_h"]

    k_map = _try_kartograf_mapping(a, b)
    atom_mapping: dict[int, int] = {}
    if k_map is not None:
        mapper_used = "kartograf"
        atom_mapping = k_map
        # Count mapped heavy atoms
        mapped_heavy = sum(
            1 for ia in k_map if ia < a["mol"].GetNumAtoms() and a["mol"].GetAtomWithIdx(ia).GetAtomicNum() > 1
        )
    else:
        mapper_used = "rdkit_2d_mcs_fallback"
        mcs = rdFMCS.FindMCS(
            [m1, m2],
            ringMatchesRingOnly=True,
            completeRingsOnly=True,
            atomCompare=rdFMCS.AtomCompare.CompareElements,
            bondCompare=rdFMCS.BondCompare.CompareOrderExact,
            timeout=5,
        )
        mapped_heavy = int(mcs.numAtoms) if mcs and mcs.numAtoms > 0 else 0
        if mapped_heavy > 0 and mcs.smartsString:
            q = Chem.MolFromSmarts(mcs.smartsString)
            if q is not None:
                # Match directly against H-containing `a["mol"]` / `b["mol"]` so atom indices ALWAYS align
                # with `ligands_aligned.sdf` (even for external SDFs with interleaved hydrogens)!
                m1_idx = a["mol"].GetSubstructMatch(q)
                m2_idx = b["mol"].GetSubstructMatch(q)
                if len(m1_idx) == len(m2_idx):
                    atom_mapping = {int(i1): int(i2) for i1, i2 in zip(m1_idx, m2_idx, strict=True)}

    n1 = max(1, int(a["heavy_atoms"]))
    n2 = max(1, int(b["heavy_atoms"]))
    perturbed_heavy = max(0, (n1 - mapped_heavy) + (n2 - mapped_heavy))
    mcs_coverage = round(min(1.0, mapped_heavy / max(n1, n2)), 3)
    delta_charge = int(b["formal_charge"]) - int(a["formal_charge"])

    base_sim = math.exp(-0.08 * perturbed_heavy) * max(0.1, mcs_coverage)
    if delta_charge != 0:
        base_sim *= 0.15

    alerts: list[dict[str, str]] = []
    severity = "GREEN"
    if delta_charge != 0:
        severity = "RED"
        alerts.append(
            {
                "code": "NET_CHARGE_CHANGE",
                "severity": "RED",
                "message": (
                    f"Net formal charge changes from {a['formal_charge']:+d} to {b['formal_charge']:+d} "
                    f"(delta={delta_charge:+d}). Standard RBFE exhibits severe finite-size/PME artifacts on charge changes; "
                    "split into iso-charge networks or use ABFE/SepTop."
                ),
            }
        )

    macro_a = int(a["max_ring_size"]) >= 12
    macro_b = int(b["max_ring_size"]) >= 12
    if macro_a != macro_b or (macro_a and macro_b and abs(int(a["max_ring_size"]) - int(b["max_ring_size"])) >= 2):
        severity = "RED"
        alerts.append(
            {
                "code": "MACROCYCLE_RING_PERTURBATION",
                "severity": "RED",
                "message": (
                    f"Macrocycle ring topology change ({a['max_ring_size']} -> {b['max_ring_size']} ring atoms); "
                    "ring opening/closing requires specialized core-hopping or ABFE protocols."
                ),
            }
        )

    if perturbed_heavy > 12:
        if severity != "RED":
            severity = "AMBER"
        alerts.append(
            {
                "code": "LARGE_PERTURBATION_CONVERGENCE_RISK",
                "severity": "AMBER",
                "message": (
                    f"{perturbed_heavy} heavy atoms perturbed (> 12 recommended limit); insert intermediate bridge analogs "
                    "or increase lambda windows."
                ),
            }
        )

    if mcs_coverage < 0.50:
        if severity != "RED":
            severity = "AMBER"
        alerts.append(
            {
                "code": "LOW_MCS_OVERLAP",
                "severity": "AMBER",
                "message": f"Shared MCS covers only {mcs_coverage * 100:.1f}% of heavy atoms; verify shared binding core alignment.",
            }
        )

    return {
        "ligand_a": a["ligand_id"],
        "ligand_b": b["ligand_id"],
        "edge_id": f"{a['ligand_id']}__to__{b['ligand_id']}",
        "mapper_used": mapper_used,
        "componentA_to_componentB": atom_mapping,
        "mapped_heavy_atoms": mapped_heavy,
        "perturbed_heavy_atoms": perturbed_heavy,
        "mcs_coverage": mcs_coverage,
        "charge_a": a["formal_charge"],
        "charge_b": b["formal_charge"],
        "delta_charge": delta_charge,
        "similarity_score": round(float(base_sim), 4),
        "severity": severity,
        "alerts": alerts,
    }


def _render_rbfe_network_svg(nodes: list[dict[str, Any]], edges: list[dict[str, Any]], title: str) -> str:
    """Render a clean publication-grade SVG of the RBFE perturbation topology."""
    width, height = 760, 480
    cx, cy = width / 2.0, height / 2.0 + 14.0
    radius = min(width, height) * 0.34
    n = len(nodes)

    pos: dict[str, tuple[float, float]] = {}
    for idx, node in enumerate(nodes):
        angle = 2.0 * math.pi * idx / max(1, n) - math.pi / 2.0
        pos[node["ligand_id"]] = (cx + radius * math.cos(angle), cy + radius * math.sin(angle))

    sev_colors = {
        "GREEN": safe_hex_color("#0F766E"),
        "AMBER": safe_hex_color("#D97706"),
        "RED": safe_hex_color("#DC2626"),
    }

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        'font-family="Inter, Arial, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#FFFFFF" rx="8"/>',
        f'<text x="24" y="34" font-size="16" font-weight="700" fill="#0F172A">{escape(title)}</text>',
        '<text x="24" y="54" font-size="11" fill="#475569">Edge colors: Green = iso-charge safe | Amber = large perturbation (&gt;12 heavy) | Red = net charge / macrocycle alert</text>',
    ]

    for edge in edges:
        x1, y1 = pos[edge["ligand_a"]]
        x2, y2 = pos[edge["ligand_b"]]
        col = sev_colors.get(edge["severity"], "#0F766E")
        dash = ' stroke-dasharray="6,4"' if edge["severity"] == "RED" else ""
        parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{col}" stroke-width="2.5"{dash}/>'
        )
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        lbl = f"dH={edge['perturbed_heavy_atoms']}"
        if edge["delta_charge"] != 0:
            lbl += f" dQ={edge['delta_charge']:+d}!"
        parts.append(
            f'<rect x="{mx - 34:.1f}" y="{my - 10:.1f}" width="68" height="18" rx="4" fill="#F8FAFC" stroke="{col}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{mx:.1f}" y="{my + 3:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="{col}">{escape(lbl)}</text>'
        )

    for node in nodes:
        x, y = pos[node["ligand_id"]]
        q = int(node["formal_charge"])
        fill = "#EFF6FF" if q == 0 else ("#FEF2F2" if q > 0 else "#FFFBEB")
        stroke = "#1D4ED8" if q == 0 else ("#DC2626" if q > 0 else "#D97706")
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="28" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
        parts.append(
            f'<text x="{x:.1f}" y="{y - 2:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="#0F172A">{escape(node["ligand_id"][:12])}</text>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{y + 13:.1f}" text-anchor="middle" font-size="10" fill="#475569">Q={q:+d} | {node["heavy_atoms"]}HA</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


_RUNNER_SCRIPT_PY = '''#!/usr/bin/env python3
"""Materialize the EXACT FigDock-planned RBFE edge list into gufe Transformation JSONs for `openfe quickrun`.

Respects FigDock's planned topology (MST / Star / LOMAP) and optional `--skip-red-alerts` filter
instead of discarding the curated network via blind `openfe plan-rbfe-network`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Build gufe Transformations from FigDock network_manifest.json")
    parser.add_argument("--manifest", type=Path, default=Path("network_manifest.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("gufe_transformations"))
    parser.add_argument("--skip-red-alerts", action="store_true", help="Skip RED-light net-charge/macrocycle edges")
    args = parser.parse_args()

    import gufe
    import openfe
    from openfe.protocols.openmm_rfe import RelativeHybridTopologyProtocol
    from rdkit import Chem

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rec_file = manifest.get("receptor_file")
    protein = None
    if rec_file:
        rec_path = Path(rec_file)
        if not rec_path.exists():
            raise FileNotFoundError(f"Receptor file `{rec_file}` listed in network_manifest.json was not found.")
        if rec_path.suffix.lower() in (".cif", ".mmcif"):
            protein = openfe.ProteinComponent.from_pdbx_file(str(rec_path))
        else:
            protein = openfe.ProteinComponent.from_pdb_file(str(rec_path))
    solvent = openfe.SolventComponent()

    mols = {}
    for mol in Chem.SDMolSupplier("ligands_aligned.sdf", removeHs=False, sanitize=True):
        if mol is not None and mol.HasProp("_Name"):
            mols[mol.GetProp("_Name")] = openfe.SmallMoleculeComponent.from_rdkit(mol, name=mol.GetProp("_Name"))

    protocol = RelativeHybridTopologyProtocol(settings=RelativeHybridTopologyProtocol.default_settings())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    written = 0

    for edge in manifest["edges"]:
        if args.skip_red_alerts and edge.get("severity") == "RED":
            print(f"[SKIP RED ALERT] {edge['edge_id']}: {[a['code'] for a in edge.get('alerts', [])]}")
            continue
        comp_a = mols[edge["ligand_a"]]
        comp_b = mols[edge["ligand_b"]]
        raw_map = {int(k): int(v) for k, v in (edge.get("componentA_to_componentB") or {}).items()}
        mapping = openfe.LigandAtomMapping(componentA=comp_a, componentB=comp_b, componentA_to_componentB=raw_map)
        legs = [("solvent", openfe.ChemicalSystem({"ligand": comp_a, "solvent": solvent}), openfe.ChemicalSystem({"ligand": comp_b, "solvent": solvent}))]
        if protein is not None:
            legs.insert(
                0,
                ("complex", openfe.ChemicalSystem({"ligand": comp_a, "protein": protein, "solvent": solvent}), openfe.ChemicalSystem({"ligand": comp_b, "protein": protein, "solvent": solvent})),
            )
        for leg, state_a, state_b in legs:
            tx = gufe.Transformation(
                stateA=state_a,
                stateB=state_b,
                mapping=mapping,
                protocol=protocol,
                name=f"{edge['edge_id']}_{leg}",
            )
            tx.to_json(args.out_dir / f"{tx.name}.json")
            written += 1

    print(f"[FigDock->OpenFE] Materialized {written} gufe Transformation JSON(s) in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def export_openfe_project(
    *,
    output_dir: str | Path,
    receptor_path: str | Path | None = None,
    ligand_sdf_paths: list[str | Path] | None = None,
    ligands: list[dict[str, str]] | None = None,
    topology: Literal["mst", "star", "lomap"] = "mst",
    hub_ligand_id: str | None = None,
    slurm_partition: str = "gpu",
    skip_red_alerts_in_scripts: bool = True,
) -> dict[str, Any]:
    """Build an RBFE perturbation network with genuine 3D core alignment, charge/macrocycle red-lights & cluster package."""
    out_dir = validate_safe_path(output_dir, allow_dir=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    loaded = _load_ligands_for_openfe(sdf_paths=ligand_sdf_paths, ligands=ligands)
    eco = check_openfe_ecosystem()

    all_pairs: dict[tuple[str, str], dict[str, Any]] = {}
    g = nx.Graph()
    for node in loaded:
        g.add_node(node["ligand_id"])
    for i in range(len(loaded)):
        for j in range(i + 1, len(loaded)):
            pair = _compute_pair_mapping(loaded[i], loaded[j])
            key = (loaded[i]["ligand_id"], loaded[j]["ligand_id"])
            all_pairs[key] = pair
            g.add_edge(key[0], key[1], weight=max(0.001, 1.0 - pair["similarity_score"]), data=pair)

    selected_edges: list[dict[str, Any]] = []
    if topology == "star":
        ids = [x["ligand_id"] for x in loaded]
        hub = hub_ligand_id if (hub_ligand_id and hub_ligand_id in ids) else ids[0]
        for other in ids:
            if other == hub:
                continue
            found_pair = all_pairs.get((hub, other)) or all_pairs.get((other, hub))
            if found_pair:
                selected_edges.append(found_pair)
    elif topology == "lomap":
        # MST backbone + cycle-closure edges with similarity >= 0.45 and delta_charge == 0 for thermodynamic cycle checks
        mst = nx.minimum_spanning_tree(g, weight="weight")
        edge_set: set[tuple[str, str]] = set()
        for u, v in mst.edges():
            key = (u, v) if (u, v) in all_pairs else (v, u)
            edge_set.add(key)
        for key, pair in sorted(all_pairs.items(), key=lambda kv: -kv[1]["similarity_score"]):
            if key in edge_set:
                continue
            if pair["delta_charge"] == 0 and pair["similarity_score"] >= 0.45 and len(edge_set) < len(loaded) * 2:
                edge_set.add(key)
        for key in sorted(edge_set):
            selected_edges.append(all_pairs[key])
    else:
        mst = nx.minimum_spanning_tree(g, weight="weight")
        for u, v in mst.edges():
            found_pair = all_pairs.get((u, v)) or all_pairs.get((v, u))
            if found_pair:
                selected_edges.append(found_pair)

    # Determine actual mapper invoked across edges (NEVER lie about Kartograf if RDKit 2D MCS was used!)
    mappers_invoked = sorted({e["mapper_used"] for e in selected_edges})
    active_mapper = mappers_invoked[0] if len(mappers_invoked) == 1 else "+".join(mappers_invoked)

    red_alerts: list[dict[str, Any]] = []
    amber_alerts: list[dict[str, Any]] = []
    for edge in selected_edges:
        for al in edge["alerts"]:
            rec = {"edge_id": edge["edge_id"], **al}
            if al["severity"] == "RED":
                red_alerts.append(rec)
            else:
                amber_alerts.append(rec)

    proj_dir = out_dir / "openfe_project"
    tx_dir = proj_dir / "transformations"
    proj_dir.mkdir(parents=True, exist_ok=True)
    tx_dir.mkdir(exist_ok=True)

    rec_rel: str | None = None
    if receptor_path is not None:
        import gemmi

        safe_rec = validate_safe_path(receptor_path, must_exist=True, allowed_suffixes={".pdb", ".cif", ".mmcif"})
        # Always export receptor.pdb for universal OpenFE ProteinComponent compatibility (converting mmCIF cleanly via Gemmi)
        dst_rec = proj_dir / "receptor.pdb"
        if safe_rec.suffix.lower() in (".cif", ".mmcif"):
            gemmi.read_structure(str(safe_rec)).write_pdb(str(dst_rec))
        else:
            shutil.copy2(safe_rec, dst_rec)
        rec_rel = dst_rec.name

    lig_sdf_out = proj_dir / "ligands_aligned.sdf"
    safe_write_sdf([item["mol"] for item in loaded], lig_sdf_out)

    for edge in selected_edges:
        tx_spec = {
            "schema": "figdock.openfe.edge_plan.v1",
            "edge_id": edge["edge_id"],
            "ligand_a": edge["ligand_a"],
            "ligand_b": edge["ligand_b"],
            "mapper_used": edge["mapper_used"],
            "componentA_to_componentB": edge["componentA_to_componentB"],
            "receptor_file": rec_rel,
            "ligands_sdf": "ligands_aligned.sdf",
            "protocol": "RelativeHybridTopologyProtocol",
            "forcefield": "openff-2.2.0.offxml",
            "severity": edge["severity"],
            "alerts": edge["alerts"],
        }
        (tx_dir / f"{edge['edge_id']}.json").write_text(
            json.dumps(tx_spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
        )

    runner_py = proj_dir / "run_openfe_planned.py"
    runner_py.write_text(_RUNNER_SCRIPT_PY, encoding="utf-8", newline="\n")

    nodes_summary = [
        {
            "ligand_id": x["ligand_id"],
            "smiles": x["smiles"],
            "formal_charge": x["formal_charge"],
            "heavy_atoms": x["heavy_atoms"],
            "max_ring_size": x["max_ring_size"],
            "aligned_to_reference": bool(x.get("aligned_to_reference", False)),
            "core_alignment_rmsd_a": x.get("core_alignment_rmsd_a"),
        }
        for x in loaded
    ]
    svg_text = _render_rbfe_network_svg(
        nodes_summary,
        selected_edges,
        title=f"OpenFE RBFE Perturbation Network ({topology.upper()}, {len(nodes_summary)} ligands, {len(selected_edges)} edges)",
    )
    svg_path = proj_dir / "rbfe_network.svg"
    svg_path.write_text(svg_text, encoding="utf-8", newline="\n")

    skip_flag = " --skip-red-alerts" if skip_red_alerts_in_scripts else ""
    exec_body = (
        f"python3 run_openfe_planned.py --manifest network_manifest.json --out-dir gufe_transformations{skip_flag}\n"
        "mkdir -p results\n"
        'for tf in gufe_transformations/*.json; do\n'
        '  [ -e "$tf" ] || continue\n'
        '  base="$(basename "$tf" .json)"\n'
        '  openfe quickrun "$tf" -o "results/${base}_result.json" -d "results/work_${base}"\n'
        "done\n"
        "openfe gather results/ --report dg -o openfe_gather_dg.tsv"
    )

    local_sh = proj_dir / "run_openfe_local.sh"
    local_sh.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        'cd "${SCRIPT_DIR}"\n'
        f"{exec_body}\n",
        encoding="utf-8",
        newline="\n",
    )

    safe_part = shlex.quote(sanitize_identifier(slurm_partition, fallback="gpu", max_len=40))
    slurm_sh = proj_dir / "run_openfe_slurm.sh"
    slurm_sh.write_text(
        "#!/usr/bin/env bash\n"
        "#SBATCH --job-name=figdock_openfe\n"
        f"#SBATCH --partition={safe_part}\n"
        "#SBATCH --gres=gpu:1\n"
        "#SBATCH --cpus-per-task=8\n"
        "#SBATCH --mem=32G\n"
        "#SBATCH --time=24:00:00\n"
        "#SBATCH --output=openfe-%j.out\n"
        "set -euo pipefail\n"
        f"{exec_body}\n",
        encoding="utf-8",
        newline="\n",
    )

    manifest = {
        "schema": "figdock.openfe_project.v1",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "topology": topology,
        "active_mapper": active_mapper,
        "kartograf_invoked": active_mapper == "kartograf",
        "receptor_file": rec_rel,
        "ecosystem": eco,
        "execution_mode": "figdock_planned_edges_via_run_openfe_planned.py",
        "skip_red_alerts_in_scripts": bool(skip_red_alerts_in_scripts),
        "has_red_light_alerts": len(red_alerts) > 0,
        "red_alert_count": len(red_alerts),
        "amber_alert_count": len(amber_alerts),
        "red_alerts": red_alerts,
        "amber_alerts": amber_alerts,
        "nodes": nodes_summary,
        "edges": selected_edges,
        "project_dir": str(proj_dir),
        "runner_script": str(runner_py),
        "svg_path": str(svg_path),
        "slurm_script": str(slurm_sh),
        "local_script": str(local_sh),
        "ligands_sdf": str(lig_sdf_out),
        "network_svg": svg_text,
    }
    manifest_path = proj_dir / "network_manifest.json"
    manifest_path.write_text(
        json.dumps({k: v for k, v in manifest.items() if k != "network_svg"}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def import_openfe_gather(gather_table_path: str | Path) -> dict[str, Any]:
    """Import real `openfe gather --report dg|ddg` TSV/CSV output into structured DG/DDG rankings with error bars."""
    safe = validate_safe_path(gather_table_path, must_exist=True, allowed_suffixes={".tsv", ".csv", ".txt"})
    raw = safe.read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        raise ValueError(f"Empty OpenFE gather file: {safe.name}")
    first_line = raw.splitlines()[0]
    delim = "\t" if "\t" in first_line else ","
    reader = csv.DictReader(raw.splitlines(), delimiter=delim)
    rows: list[dict[str, Any]] = []

    dg_keys = (
        "dg(mle) (kcal/mol)",
        "ddg(mle) (kcal/mol)",
        "dg (kcal/mol)",
        "ddg (kcal/mol)",
        "dg(mle)",
        "ddg(mle)",
        "dg",
        "ddg",
    )
    err_keys = (
        "uncertainty (kcal/mol)",
        "error (kcal/mol)",
        "uncertainty",
        "error",
        "ddg uncertainty (kcal/mol)",
        "dg uncertainty (kcal/mol)",
    )

    for row in reader:
        norm = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
        lig = norm.get("ligand") or norm.get("ligand_a") or norm.get("name") or ""
        dg_str = next((norm[k] for k in dg_keys if norm.get(k)), "")
        err_str = next((norm[k] for k in err_keys if norm.get(k)), "0.0")
        if not lig or not dg_str:
            continue
        rows.append(
            {
                "ligand_id": lig,
                "dg_kcal_mol": round(float(dg_str), 3),
                "uncertainty_kcal_mol": round(float(err_str), 3),
                "unit": "kcal/mol (OpenFE RBFE/MLE)",
            }
        )

    if not rows:
        raise ValueError(
            f"No valid OpenFE gather rows parsed from `{safe.name}` (expected headers like `ligand` + `DG(MLE) (kcal/mol)` / `DG (kcal/mol)`)."
        )
    rows.sort(key=lambda r: r["dg_kcal_mol"])
    return {"source": str(safe), "count": len(rows), "predictions": rows}
