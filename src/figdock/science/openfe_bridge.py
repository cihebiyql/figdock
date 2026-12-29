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
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="38" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
        parts.append(
            f'<text x="{x:.1f}" y="{y - 3:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="#0F172A">{escape(node["ligand_id"][:11])}</text>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{y + 13:.1f}" text-anchor="middle" font-size="9.5" fill="#475569">Q={q:+d} | {node["heavy_atoms"]}HA</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


_RUNNER_SCRIPT_PY = '''#!/usr/bin/env python3
"""Materialize the EXACT FigDock-planned edge list into gufe Transformation JSONs for `openfe quickrun`.

Features:
  - Enforces RBFE vs solvent-only mode explicitly (never silently turns RBFE into solvent-only!).
  - Enforces perturbation graph connectivity when `--skip-red-alerts` is passed (FAILS CLOSED if skipping RED edges disconnects the graph!).
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path


def _is_connected(nodes: list[str], edges: list[tuple[str, str]]) -> bool:
    if len(nodes) <= 1:
        return True
    adj: dict[str, set[str]] = {n: set() for n in nodes}
    for u, v in edges:
        if u in adj and v in adj:
            adj[u].add(v)
            adj[v].add(u)
    seen = {nodes[0]}
    q = deque([nodes[0]])
    while q:
        cur = q.popleft()
        for nb in adj.get(cur, ()):
            if nb not in seen:
                seen.add(nb)
                q.append(nb)
    return len(seen) == len(nodes)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build gufe Transformations from FigDock network_manifest.json")
    parser.add_argument("--manifest", type=Path, default=Path("network_manifest.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("gufe_transformations"))
    parser.add_argument("--skip-red-alerts", action="store_true", help="Skip RED-light net-charge/macrocycle edges (fails closed if graph disconnects)")
    args = parser.parse_args()

    import gufe
    import openfe
    from openfe.protocols.openmm_rfe import RelativeHybridTopologyProtocol
    from rdkit import Chem

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    network_mode = manifest.get("network_mode", "rbfe")
    rec_file = manifest.get("receptor_file")
    protein = None
    if network_mode == "rbfe":
        if not rec_file:
            raise SystemExit("ERROR: RBFE manifest is missing `receptor_file`; refusing to run solvent-only legs under RBFE label.")
        rec_path = Path(rec_file)
        if not rec_path.exists():
            raise FileNotFoundError(f"Receptor file `{rec_file}` listed in network_manifest.json was not found.")
        if rec_path.suffix.lower() in (".cif", ".mmcif"):
            protein = openfe.ProteinComponent.from_pdbx_file(str(rec_path))
        else:
            protein = openfe.ProteinComponent.from_pdb_file(str(rec_path))

    all_nodes = [n["ligand_id"] for n in manifest.get("nodes", [])]
    kept_edges = []
    skipped_red = []
    for edge in manifest["edges"]:
        if args.skip_red_alerts and edge.get("severity") == "RED":
            skipped_red.append(edge["edge_id"])
            print(f"[SKIP RED ALERT] {edge['edge_id']}: {[a['code'] for a in edge.get('alerts', [])]}")
            continue
        kept_edges.append(edge)

    if skipped_red and not _is_connected(all_nodes, [(e["ligand_a"], e["ligand_b"]) for e in kept_edges]):
        raise SystemExit(
            "ERROR: Skipping RED-light edges disconnected the perturbation graph! "
            "Split ligands into separate iso-charge sub-networks before running `openfe gather`."
        )

    solvent = openfe.SolventComponent()
    mols = {}
    for mol in Chem.SDMolSupplier("ligands_aligned.sdf", removeHs=False, sanitize=True):
        if mol is not None and mol.HasProp("_Name"):
            mols[mol.GetProp("_Name")] = openfe.SmallMoleculeComponent.from_rdkit(mol, name=mol.GetProp("_Name"))

    protocol = RelativeHybridTopologyProtocol(settings=RelativeHybridTopologyProtocol.default_settings())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale transformation JSONs from any previous run so old edges never contaminate quickrun/gather!
    for stale_tf in args.out_dir.glob("*.json"):
        stale_tf.unlink(missing_ok=True)
    written = 0

    for edge in kept_edges:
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

    print(f"[FigDock->OpenFE] Materialized {written} gufe Transformation JSON(s) ({network_mode}) in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _order_cycle_nodes(g: nx.Graph, cyc: list[str]) -> list[str]:
    """Order the unordered node list returned by `nx.minimum_cycle_basis` into a valid cyclic edge traversal."""
    k = len(cyc)
    if k <= 3:
        return list(cyc)
    sub = g.subgraph(cyc)
    start = cyc[0]
    ordered = [start]
    visited = {start}
    cur = start
    prev: str | None = None
    for _ in range(k - 1):
        cands = [nb for nb in sub.neighbors(cur) if nb != prev and nb not in visited]
        if not cands:
            # Fallback for chorded subgraphs: DFS Hamiltonian cycle inside `sub`
            def _dfs(path: list[str]) -> list[str] | None:
                if len(path) == k:
                    return path if sub.has_edge(path[-1], path[0]) else None
                for nb2 in sub.neighbors(path[-1]):
                    if nb2 not in path:
                        res = _dfs([*path, nb2])
                        if res is not None:
                            return res
                return None

            found = _dfs([start])
            return found if found is not None else list(cyc)
        nxt = cands[0]
        ordered.append(nxt)
        visited.add(nxt)
        prev, cur = cur, nxt
    if not sub.has_edge(ordered[-1], ordered[0]):
        def _dfs2(path: list[str]) -> list[str] | None:
            if len(path) == k:
                return path if sub.has_edge(path[-1], path[0]) else None
            for nb2 in sub.neighbors(path[-1]):
                if nb2 not in path:
                    res = _dfs2([*path, nb2])
                    if res is not None:
                        return res
            return None

        found2 = _dfs2([start])
        if found2 is not None:
            return found2
    return ordered


def _audit_cycle_closure(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
) -> dict[str, Any]:
    """Audit topological connectivity and independent fundamental thermodynamic cycles via NetworkX."""
    g = nx.Graph()
    for n in nodes:
        g.add_node(n["ligand_id"])
    edge_id_lookup: dict[tuple[str, str], str] = {}
    for e in edges:
        u, v = e["ligand_a"], e["ligand_b"]
        g.add_edge(u, v)
        edge_id_lookup[(u, v)] = e["edge_id"]
        edge_id_lookup[(v, u)] = e["edge_id"]

    n_nodes = len(nodes)
    n_edges = len(edges)
    n_comp = nx.number_connected_components(g) if n_nodes > 0 else 0
    is_conn = bool(nx.is_connected(g)) if n_nodes > 0 else False
    raw_cycles = [_order_cycle_nodes(g, cyc) for cyc in nx.minimum_cycle_basis(g)]
    cycles_detail: list[dict[str, Any]] = []
    nodes_in_cycles: set[str] = set()
    for idx, cyc in enumerate(raw_cycles, start=1):
        nodes_in_cycles.update(cyc)
        cyc_edges: list[str] = []
        k = len(cyc)
        for ci in range(k):
            u, v = cyc[ci], cyc[(ci + 1) % k]
            eid = edge_id_lookup.get((u, v))
            if eid:
                cyc_edges.append(eid)
        cycles_detail.append(
            {
                "cycle_id": f"C{idx}",
                "nodes": cyc,
                "length": k,
                "edge_ids": cyc_edges,
                "ideal_3_or_4_ring": k in (3, 4),
            }
        )

    redundant_edges = max(0, n_edges - max(0, n_nodes - n_comp))
    return {
        "node_count": n_nodes,
        "edge_count": n_edges,
        "is_connected": is_conn,
        "connected_component_count": n_comp,
        "redundant_edges": redundant_edges,
        "cycle_count": len(cycles_detail),
        "has_cycle_closure": len(cycles_detail) > 0,
        "ideal_3_or_4_cycle_count": sum(1 for c in cycles_detail if c["ideal_3_or_4_ring"]),
        "nodes_in_cycles_count": len(nodes_in_cycles),
        "nodes_in_cycles_ratio": round(len(nodes_in_cycles) / max(1, n_nodes), 4),
        "cycles": cycles_detail,
    }


def _select_edges_for_group(
    loaded: list[dict[str, Any]],
    *,
    topology: Literal["mst", "star", "mst_cycle_closure"],
    hub_ligand_id: str | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Select MST, Star, or MST+Cycle-Closure perturbation edges for a ligand set."""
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
    planner_algorithm = "networkx_mst"
    if topology == "star":
        planner_algorithm = "star_hub"
        ids = [x["ligand_id"] for x in loaded]
        hub = hub_ligand_id if (hub_ligand_id and hub_ligand_id in ids) else ids[0]
        for other in ids:
            if other == hub:
                continue
            found_pair = all_pairs.get((hub, other)) or all_pairs.get((other, hub))
            if found_pair:
                selected_edges.append(found_pair)
    elif topology == "mst_cycle_closure":
        # Honest algorithm provenance: MST backbone + iso-charge chord edges prioritizing 3/4-node thermodynamic cycles!
        planner_algorithm = "mst_cycle_closure"
        mst = nx.minimum_spanning_tree(g, weight="weight")
        edge_set: set[tuple[str, str]] = set()
        work_g = nx.Graph()
        for node in loaded:
            work_g.add_node(node["ligand_id"])
        for u, v in mst.edges():
            key = (u, v) if (u, v) in all_pairs else (v, u)
            edge_set.add(key)
            work_g.add_edge(u, v)
        max_edges = min(len(all_pairs), max(len(loaded) + 1, math.ceil(1.5 * len(loaded))))
        # Prioritize iso-charge pairs that close short 3- or 4-node thermodynamic cycles (shortest path length 2 or 3)
        iso_candidates = [
            (key, pair)
            for key, pair in all_pairs.items()
            if key not in edge_set and pair["delta_charge"] == 0 and pair["similarity_score"] >= 0.30
        ]
        iso_candidates.sort(key=lambda kv: -kv[1]["similarity_score"])
        for key, _pair in iso_candidates:
            if key in edge_set or len(edge_set) >= max_edges:
                continue
            try:
                sp_len = nx.shortest_path_length(work_g, key[0], key[1])
            except nx.NetworkXNoPath:
                continue
            if sp_len in (2, 3):
                edge_set.add(key)
                work_g.add_edge(key[0], key[1])
        # Pass 2: only add extra chords to bring nodes still outside any cycle into a closed loop
        if len(edge_set) < max_edges:
            covered = {n for cyc in nx.minimum_cycle_basis(work_g) for n in cyc}
            for key, _pair in iso_candidates:
                if key in edge_set or len(edge_set) >= max_edges:
                    continue
                if key[0] not in covered or key[1] not in covered:
                    edge_set.add(key)
                    work_g.add_edge(key[0], key[1])
                    covered = {n for cyc in nx.minimum_cycle_basis(work_g) for n in cyc}
        for key in sorted(edge_set):
            selected_edges.append(all_pairs[key])
    else:
        mst = nx.minimum_spanning_tree(g, weight="weight")
        for u, v in mst.edges():
            found_pair = all_pairs.get((u, v)) or all_pairs.get((v, u))
            if found_pair:
                selected_edges.append(found_pair)

    return selected_edges, planner_algorithm


def _build_iso_charge_summary(loaded: list[dict[str, Any]]) -> dict[str, Any]:
    """Group ligands by formal charge and advise iso-charge RBFE partitioning vs ABFE/SepTop singletons."""
    by_q: dict[int, list[str]] = {}
    for item in loaded:
        by_q.setdefault(int(item["formal_charge"]), []).append(item["ligand_id"])
    distinct = sorted(by_q.keys())
    groups = [
        {
            "formal_charge": q,
            "ligand_count": len(by_q[q]),
            "ligand_ids": by_q[q],
            "rbfe_eligible": len(by_q[q]) >= 2,
            "recommendation": (
                f"Iso-charge RBFE sub-network (Q={q:+d}, {len(by_q[q])} ligands)"
                if len(by_q[q]) >= 2
                else f"Singleton charge group (Q={q:+d}); exclude from RBFE or evaluate with ABFE/SepTop"
            ),
        }
        for q in distinct
    ]
    return {
        "distinct_charges": distinct,
        "requires_charge_partitioning": len(distinct) > 1,
        "groups": groups,
    }


_AGGREGATE_RUNNER_PY = '''#!/usr/bin/env python3
"""Run `run_openfe_planned.py` across every iso-charge RBFE sub-network in this partitioned OpenFE project."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Materialize gufe Transformations across all iso-charge sub-networks")
    parser.add_argument("--manifest", type=Path, default=Path("network_manifest.json"))
    parser.add_argument("--skip-red-alerts", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    subs = manifest.get("iso_charge_subnetworks") or []
    if not subs:
        raise SystemExit("ERROR: No iso_charge_subnetworks listed in manifest.")
    base_dir = args.manifest.resolve().parent
    for sub in subs:
        rel_dir = sub.get("sub_rel_dir") or sub.get("sub_dir")
        sub_path = (base_dir / rel_dir) if not Path(rel_dir).is_absolute() else Path(rel_dir)
        argv = [sys.executable, "run_openfe_planned.py", "--manifest", "network_manifest.json", "--out-dir", "gufe_transformations"]
        if args.skip_red_alerts:
            argv.append("--skip-red-alerts")
        proc = subprocess.run(argv, cwd=str(sub_path), check=False)
        if proc.returncode != 0:
            return proc.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _export_single_openfe_project(
    *,
    loaded: list[dict[str, Any]],
    out_dir: Path,
    receptor_path: str | Path | None,
    network_mode: str,
    topology: Literal["mst", "star", "mst_cycle_closure"],
    hub_ligand_id: str | None,
    slurm_partition: str,
    skip_red_alerts_in_scripts: bool,
    partition_by_charge: bool,
    eco: dict[str, Any],
    iso_charge_summary: dict[str, Any],
) -> dict[str, Any]:
    """Export one connected OpenFE project directory from already-loaded in-memory ligand entries."""
    selected_edges, planner_algorithm = _select_edges_for_group(loaded, topology=topology, hub_ligand_id=hub_ligand_id)

    mappers_invoked = sorted({e["mapper_used"] for e in selected_edges})
    active_mapper = mappers_invoked[0] if len(mappers_invoked) == 1 else ("+".join(mappers_invoked) if mappers_invoked else "rdkit_2d_mcs_fallback")

    red_alerts: list[dict[str, Any]] = []
    amber_alerts: list[dict[str, Any]] = []
    for edge in selected_edges:
        for al in edge["alerts"]:
            rec = {"edge_id": edge["edge_id"], **al}
            if al["severity"] == "RED":
                red_alerts.append(rec)
            else:
                amber_alerts.append(rec)

    # Validate connectivity BEFORE writing any files so failed calls leave zero partial artifacts!
    if skip_red_alerts_in_scripts and red_alerts:
        safe_g = nx.Graph()
        for n in loaded:
            safe_g.add_node(n["ligand_id"])
        for e in selected_edges:
            if e["severity"] != "RED":
                safe_g.add_edge(e["ligand_a"], e["ligand_b"])
        if not nx.is_connected(safe_g):
            raise ValueError(
                "skip_red_alerts_in_scripts=True would disconnect the perturbation network because a RED-light "
                "charge/macrocycle edge is a bridge. Split ligands into iso-charge sub-networks first."
            )

    proj_dir = out_dir / "openfe_project"
    tx_dir = proj_dir / "transformations"
    proj_dir.mkdir(parents=True, exist_ok=True)
    tx_dir.mkdir(exist_ok=True)

    rec_rel: str | None = None
    if receptor_path is not None:
        import gemmi

        safe_rec = validate_safe_path(receptor_path, must_exist=True, allowed_suffixes={".pdb", ".cif", ".mmcif"})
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
            json.dumps(tx_spec, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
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
    # OpenFE `gather --report dg` (MLE) requires >= 3 edges; always run `--report ddg` and gate `--report dg` cleanly!
    gather_lines = ["openfe gather results/ --report ddg -o openfe_gather_ddg.tsv"]
    if len(selected_edges) >= 3:
        gather_lines.append("openfe gather results/ --report dg -o openfe_gather_dg.tsv")
    else:
        gather_lines.append("# Note: openfe gather --report dg (MLE) requires >= 3 edges; pairwise ddG written to openfe_gather_ddg.tsv")

    exec_body = (
        f"python3 run_openfe_planned.py --manifest network_manifest.json --out-dir gufe_transformations{skip_flag}\n"
        "mkdir -p results\n"
        'for tf in gufe_transformations/*.json; do\n'
        '  [ -e "$tf" ] || continue\n'
        '  base="$(basename "$tf" .json)"\n'
        '  openfe quickrun "$tf" -o "results/${base}_result.json" -d "results/work_${base}"\n'
        "done\n"
        + "\n".join(gather_lines)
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
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        'if [ -f "${SCRIPT_DIR}/network_manifest.json" ]; then cd "${SCRIPT_DIR}"; '
        'elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/network_manifest.json" ]; then cd "${SLURM_SUBMIT_DIR}"; fi\n'
        f"{exec_body}\n",
        encoding="utf-8",
        newline="\n",
    )

    cycle_audit = _audit_cycle_closure(nodes_summary, selected_edges)
    manifest = {
        "schema": "figdock.openfe_project.v2",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "network_mode": network_mode,
        "topology": topology,
        "planner_algorithm": planner_algorithm,
        "partition_by_charge": bool(partition_by_charge),
        "active_mapper": active_mapper,
        "kartograf_invoked": active_mapper == "kartograf",
        "receptor_file": rec_rel,
        "ecosystem": eco,
        "iso_charge_summary": iso_charge_summary,
        "iso_charge_subnetworks": [],
        "isolated_singletons": [],
        "cycle_closure_audit": cycle_audit,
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
        "runner_scripts": [str(runner_py)],
        "svg_path": str(svg_path),
        "slurm_script": str(slurm_sh),
        "local_script": str(local_sh),
        "ligands_sdf": str(lig_sdf_out),
        "network_svg": svg_text,
    }
    manifest_path = proj_dir / "network_manifest.json"
    manifest_path.write_text(
        json.dumps({k: v for k, v in manifest.items() if k != "network_svg"}, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def export_openfe_project(
    *,
    output_dir: str | Path,
    receptor_path: str | Path | None = None,
    ligand_sdf_paths: list[str | Path] | None = None,
    ligands: list[dict[str, str]] | None = None,
    topology: Literal["mst", "star", "mst_cycle_closure"] = "mst",
    hub_ligand_id: str | None = None,
    slurm_partition: str = "gpu",
    skip_red_alerts_in_scripts: bool = False,
    allow_solvent_only: bool = False,
    partition_by_charge: bool = False,
) -> dict[str, Any]:
    """Build an RBFE (or explicit solvent-only hydration) perturbation network with 3D MCS alignment, cycle closure & charge partitioning."""
    if receptor_path is None and not allow_solvent_only:
        raise ValueError(
            "OpenFE RBFE network export requires `receptor_path`. "
            "Pass `allow_solvent_only=True` if you intentionally want a solvent-only hydration/RHFE network."
        )
    network_mode = "rbfe" if receptor_path is not None else "solvent_only_hydration"

    out_dir = validate_safe_path(output_dir, allow_dir=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    loaded = _load_ligands_for_openfe(sdf_paths=ligand_sdf_paths, ligands=ligands)
    eco = check_openfe_ecosystem()
    iso_charge_summary = _build_iso_charge_summary(loaded)

    # Automatic iso-charge sub-network partitioning mode (ZERO forbidden net-charge Δq != 0 edges!)
    if partition_by_charge and iso_charge_summary["requires_charge_partitioning"]:
        by_q_items: dict[int, list[dict[str, Any]]] = {}
        for entry in loaded:
            by_q_items.setdefault(int(entry["formal_charge"]), []).append(entry)

        eligible_qs = [q for q in sorted(by_q_items.keys()) if len(by_q_items[q]) >= 2]
        if not eligible_qs:
            raise ValueError(
                "partition_by_charge=True found no formal-charge group with >= 2 ligands; "
                "all charge groups are singletons requiring ABFE/SepTop rather than RBFE."
            )

        proj_dir = out_dir / "openfe_project"
        proj_dir.mkdir(parents=True, exist_ok=True)

        rec_rel: str | None = None
        if receptor_path is not None:
            import gemmi

            safe_rec = validate_safe_path(receptor_path, must_exist=True, allowed_suffixes={".pdb", ".cif", ".mmcif"})
            dst_rec = proj_dir / "receptor.pdb"
            if safe_rec.suffix.lower() in (".cif", ".mmcif"):
                gemmi.read_structure(str(safe_rec)).write_pdb(str(dst_rec))
            else:
                shutil.copy2(safe_rec, dst_rec)
            rec_rel = dst_rec.name

        subnetworks: list[dict[str, Any]] = []
        isolated_singletons: list[dict[str, Any]] = []
        all_edges: list[dict[str, Any]] = []
        all_nodes: list[dict[str, Any]] = []
        all_red: list[dict[str, Any]] = []
        all_amber: list[dict[str, Any]] = []
        runner_scripts: list[str] = []
        aligned_partition_mols: list[Chem.Mol] = []

        for q in sorted(by_q_items.keys()):
            grp = by_q_items[q]
            if len(grp) < 2:
                for s_item in grp:
                    isolated_singletons.append(
                        {
                            "ligand_id": s_item["ligand_id"],
                            "formal_charge": q,
                            "smiles": s_item["smiles"],
                            "heavy_atoms": s_item["heavy_atoms"],
                            "isolated": True,
                            "reason": f"Singleton charge group (Q={q:+d}) isolated from RBFE to avoid forbidden Δq!=0 alchemical edges; use ABFE/SepTop.",
                        }
                    )
                continue
            # Clone group entries & run genuine intra-group 3D MCS core alignment (preserving `from_docked_3d`!)
            grp_cloned = [{**x, "mol": Chem.Mol(x["mol"])} for x in grp]
            _align_congeneric_series_3d(grp_cloned)
            q_tag = f"p{q}" if q > 0 else (f"m{abs(q)}" if q < 0 else "0")
            sub_base = proj_dir / f"iso_charge_q{q_tag}"
            sub_base.mkdir(parents=True, exist_ok=True)
            sub_res = _export_single_openfe_project(
                loaded=grp_cloned,
                out_dir=sub_base,
                receptor_path=receptor_path,
                network_mode=network_mode,
                topology=topology,
                hub_ligand_id=hub_ligand_id if hub_ligand_id in {x["ligand_id"] for x in grp_cloned} else None,
                slurm_partition=slurm_partition,
                skip_red_alerts_in_scripts=skip_red_alerts_in_scripts,
                partition_by_charge=False,
                eco=eco,
                iso_charge_summary=_build_iso_charge_summary(grp_cloned),
            )
            sub_rel = Path(sub_res["project_dir"]).relative_to(proj_dir).as_posix()
            subnetworks.append(
                {
                    "formal_charge": q,
                    "sub_dir": sub_res["project_dir"],
                    "sub_rel_dir": sub_rel,
                    "ligand_ids": [n["ligand_id"] for n in sub_res["nodes"]],
                    "edge_count": len(sub_res["edges"]),
                    "red_alert_count": sub_res["red_alert_count"],
                    "amber_alert_count": sub_res["amber_alert_count"],
                    "cycle_closure_audit": sub_res["cycle_closure_audit"],
                    "manifest_path": sub_res["manifest_path"],
                    "runner_script": sub_res["runner_script"],
                    "svg_path": sub_res["svg_path"],
                }
            )
            runner_scripts.append(sub_res["runner_script"])
            aligned_partition_mols.extend(x["mol"] for x in grp_cloned)
            all_edges.extend(sub_res["edges"])
            all_nodes.extend(sub_res["nodes"])
            all_red.extend(sub_res["red_alerts"])
            all_amber.extend(sub_res["amber_alerts"])

        agg_runner = proj_dir / "run_openfe_planned.py"
        agg_runner.write_text(_AGGREGATE_RUNNER_PY, encoding="utf-8", newline="\n")

        combined_svg = _render_rbfe_network_svg(
            all_nodes,
            all_edges,
            title=f"OpenFE Iso-Charge Partitioned RBFE ({len(subnetworks)} sub-net(s), {len(isolated_singletons)} singleton(s))",
        )
        svg_path = proj_dir / "rbfe_network.svg"
        svg_path.write_text(combined_svg, encoding="utf-8", newline="\n")

        sub_exec_lines = "\n".join(
            f'(cd {shlex.quote(sn["sub_rel_dir"])} && bash run_openfe_local.sh)'
            for sn in subnetworks
        )
        local_sh = proj_dir / "run_openfe_local.sh"
        local_sh.write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
            'cd "${SCRIPT_DIR}"\n'
            f"{sub_exec_lines}\n",
            encoding="utf-8",
            newline="\n",
        )
        safe_part = shlex.quote(sanitize_identifier(slurm_partition, fallback="gpu", max_len=40))
        slurm_sh = proj_dir / "run_openfe_slurm.sh"
        slurm_sh.write_text(
            "#!/usr/bin/env bash\n"
            "#SBATCH --job-name=figdock_openfe_iso\n"
            f"#SBATCH --partition={safe_part}\n"
            "#SBATCH --gres=gpu:1\n"
            "#SBATCH --cpus-per-task=8\n"
            "#SBATCH --mem=32G\n"
            "#SBATCH --time=24:00:00\n"
            "#SBATCH --output=openfe-%j.out\n"
            "set -euo pipefail\n"
            'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
            'if [ -f "${SCRIPT_DIR}/network_manifest.json" ]; then cd "${SCRIPT_DIR}"; '
            'elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/network_manifest.json" ]; then cd "${SLURM_SUBMIT_DIR}"; fi\n'
            f"{sub_exec_lines}\n",
            encoding="utf-8",
            newline="\n",
        )
        lig_sdf_out = proj_dir / "ligands_aligned.sdf"
        safe_write_sdf(aligned_partition_mols, lig_sdf_out)

        mappers_invoked = sorted({e["mapper_used"] for e in all_edges})
        active_mapper = mappers_invoked[0] if len(mappers_invoked) == 1 else ("+".join(mappers_invoked) if mappers_invoked else "rdkit_2d_mcs_fallback")
        cycle_audit = _audit_cycle_closure(all_nodes, all_edges)
        manifest = {
            "schema": "figdock.openfe_project.v2",
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "network_mode": network_mode,
            "topology": topology,
            "planner_algorithm": f"{topology}_iso_charge_partitioned",
            "partition_by_charge": True,
            "execution_mode": "iso_charge_subnetworks_via_run_openfe_planned.py",
            "skip_red_alerts_in_scripts": bool(skip_red_alerts_in_scripts),
            "receptor_file": rec_rel,
            "active_mapper": active_mapper,
            "kartograf_invoked": active_mapper == "kartograf",
            "ecosystem": eco,
            "iso_charge_summary": iso_charge_summary,
            "iso_charge_subnetworks": subnetworks,
            "isolated_singletons": isolated_singletons,
            "all_input_ligand_count": len(loaded),
            "cycle_closure_audit": cycle_audit,
            "has_red_light_alerts": len(all_red) > 0,
            "red_alert_count": len(all_red),
            "amber_alert_count": len(all_amber),
            "red_alerts": all_red,
            "amber_alerts": all_amber,
            "nodes": all_nodes,
            "edges": all_edges,
            "project_dir": str(proj_dir),
            "runner_script": str(agg_runner),
            "runner_scripts": runner_scripts,
            "svg_path": str(svg_path),
            "slurm_script": str(slurm_sh),
            "local_script": str(local_sh),
            "ligands_sdf": str(lig_sdf_out),
            "network_svg": combined_svg,
        }
        manifest_path = proj_dir / "network_manifest.json"
        manifest_path.write_text(
            json.dumps({k: v for k, v in manifest.items() if k != "network_svg"}, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        manifest["manifest_path"] = str(manifest_path)
        return manifest

    return _export_single_openfe_project(
        loaded=loaded,
        out_dir=out_dir,
        receptor_path=receptor_path,
        network_mode=network_mode,
        topology=topology,
        hub_ligand_id=hub_ligand_id,
        slurm_partition=slurm_partition,
        skip_red_alerts_in_scripts=skip_red_alerts_in_scripts,
        partition_by_charge=partition_by_charge,
        eco=eco,
        iso_charge_summary=iso_charge_summary,
    )


_KJ_PER_KCAL = 4.184


def _safe_finite_float(raw: str) -> float | None:
    s = (raw or "").strip()
    if not s:
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _pick_header_value(
    norm: dict[str, str],
    key_specs: tuple[tuple[str, str], ...],
) -> tuple[str, str, str] | None:
    """Return `(matched_key, unit_kind, raw_cell_str)` for the first matching present column (preferring non-empty cells)."""
    first_present_empty: tuple[str, str, str] | None = None
    for key, unit_kind in key_specs:
        if key in norm:
            val = norm[key]
            if val != "":
                return key, unit_kind, val
            if first_present_empty is None:
                first_present_empty = (key, unit_kind, "")
    return first_present_empty


def _convert_energy_to_kcal(val: float, unit_kind: str) -> tuple[float, str]:
    if unit_kind == "kj_mol":
        return val / _KJ_PER_KCAL, "converted_from_kj_mol"
    if unit_kind == "kcal_mol":
        return val, "declared_kcal_mol"
    return val, "unknown_assumed_kcal_mol"


def _summarize_unit_source(unit_sources: set[str]) -> str:
    if not unit_sources:
        return "unknown_assumed_kcal_mol"
    if len(unit_sources) == 1:
        return next(iter(unit_sources))
    return "mixed"


def import_openfe_gather(
    gather_table_path: str | Path,
    *,
    max_cycle_error_kcal: float = 1.0,
) -> dict[str, Any]:
    """Import real `openfe gather --report dg|ddg` TSV/CSV output and audit thermodynamic cycle-closure hysteresis."""
    if not math.isfinite(float(max_cycle_error_kcal)) or float(max_cycle_error_kcal) <= 0.0:
        raise ValueError("`max_cycle_error_kcal` must be finite and > 0 kcal/mol.")
    safe = validate_safe_path(gather_table_path, must_exist=True, allowed_suffixes={".tsv", ".csv", ".txt"})
    raw = safe.read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        raise ValueError(f"Empty OpenFE gather file: {safe.name}")
    first_line = raw.splitlines()[0]
    delim = "\t" if "\t" in first_line else ","
    reader = csv.DictReader(raw.splitlines(), delimiter=delim)
    fields_low = {f.strip().lower() for f in (reader.fieldnames or []) if f}

    # Strictly separate pairwise ddG vs single-ligand dG header specs (ZERO cross-column leakage!)
    ddg_key_specs: tuple[tuple[str, str], ...] = (
        ("ddg(i->j) (kcal/mol)", "kcal_mol"),
        ("ddg(a->b) (kcal/mol)", "kcal_mol"),
        ("ddg(mle) (kcal/mol)", "kcal_mol"),
        ("ddg (kcal/mol)", "kcal_mol"),
        ("ddg(i->j) (kj/mol)", "kj_mol"),
        ("ddg(a->b) (kj/mol)", "kj_mol"),
        ("ddg(mle) (kj/mol)", "kj_mol"),
        ("ddg (kj/mol)", "kj_mol"),
        ("ddg(i->j)", "unknown_assumed_kcal_mol"),
        ("ddg(a->b)", "unknown_assumed_kcal_mol"),
        ("ddg(mle)", "unknown_assumed_kcal_mol"),
        ("ddg", "unknown_assumed_kcal_mol"),
    )
    ddg_err_key_specs: tuple[tuple[str, str], ...] = (
        ("ddg uncertainty (kcal/mol)", "kcal_mol"),
        ("uncertainty (kcal/mol)", "kcal_mol"),
        ("error (kcal/mol)", "kcal_mol"),
        ("ddg uncertainty (kj/mol)", "kj_mol"),
        ("uncertainty (kj/mol)", "kj_mol"),
        ("error (kj/mol)", "kj_mol"),
        ("ddg uncertainty", "unknown_assumed_kcal_mol"),
        ("uncertainty", "unknown_assumed_kcal_mol"),
        ("error", "unknown_assumed_kcal_mol"),
    )
    dg_key_specs: tuple[tuple[str, str], ...] = (
        ("dg(mle) (kcal/mol)", "kcal_mol"),
        ("dg (kcal/mol)", "kcal_mol"),
        ("mle (kcal/mol)", "kcal_mol"),
        ("dg(mle) (kj/mol)", "kj_mol"),
        ("dg (kj/mol)", "kj_mol"),
        ("mle (kj/mol)", "kj_mol"),
        ("dg(mle)", "unknown_assumed_kcal_mol"),
        ("dg", "unknown_assumed_kcal_mol"),
        ("mle", "unknown_assumed_kcal_mol"),
    )
    dg_err_key_specs: tuple[tuple[str, str], ...] = (
        ("dg uncertainty (kcal/mol)", "kcal_mol"),
        ("uncertainty (kcal/mol)", "kcal_mol"),
        ("error (kcal/mol)", "kcal_mol"),
        ("dg uncertainty (kj/mol)", "kj_mol"),
        ("uncertainty (kj/mol)", "kj_mol"),
        ("error (kj/mol)", "kj_mol"),
        ("dg uncertainty", "unknown_assumed_kcal_mol"),
        ("uncertainty", "unknown_assumed_kcal_mol"),
        ("error", "unknown_assumed_kcal_mol"),
    )

    # Detect pairwise ddG edge table (supports real OpenFE `ligand_i`/`ligand_j` AND `ligand_a`/`ligand_b` aliases!)
    is_ddg_table = bool(
        {"ligand_i", "ligand_j"}.issubset(fields_low)
        or {"ligand i", "ligand j"}.issubset(fields_low)
        or {"ligand_a", "ligand_b"}.issubset(fields_low)
        or {"ligand a", "ligand b"}.issubset(fields_low)
        or {"lig_a", "lig_b"}.issubset(fields_low)
    )

    if is_ddg_table:
        edges: list[dict[str, Any]] = []
        failed_rows: list[dict[str, str]] = []
        import_warnings: list[str] = []
        bare_val_headers: set[str] = set()
        bare_err_scaled_headers: set[str] = set()
        unit_sources_seen: set[str] = set()
        absent_err_count = 0
        invalid_err_count = 0
        rows_seen = 0
        # Store ALL directional observations per unordered pair `(u, v)` to detect forward/reverse hysteresis!
        pair_obs: dict[tuple[str, str], list[tuple[float, float | None, str]]] = {}
        g = nx.Graph()
        for row_idx, row in enumerate(reader, start=1):
            rows_seen += 1
            norm = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
            la = norm.get("ligand_i") or norm.get("ligand i") or norm.get("ligand_a") or norm.get("ligand a") or norm.get("lig_a") or ""
            lb = norm.get("ligand_j") or norm.get("ligand j") or norm.get("ligand_b") or norm.get("ligand b") or norm.get("lig_b") or ""
            if not la or not lb:
                failed_rows.append(
                    {
                        "row": str(row_idx),
                        "edge": f"{la}->{lb}",
                        "reason": "Missing ligand_a/ligand_b identifier.",
                    }
                )
                continue
            if la == lb:
                failed_rows.append({"row": str(row_idx), "edge": f"{la}->{lb}", "reason": "Self-loop edge ignored."})
                continue

            val_pick = _pick_header_value(norm, ddg_key_specs)
            if val_pick is None or val_pick[2] == "":
                failed_rows.append(
                    {
                        "row": str(row_idx),
                        "edge": f"{la}->{lb}",
                        "reason": "Missing or empty ddG value.",
                    }
                )
                continue
            val_col, val_unit_kind, ddg_str = val_pick
            ddg_raw = _safe_finite_float(ddg_str)
            if ddg_raw is None:
                failed_rows.append({"row": str(row_idx), "edge": f"{la}->{lb}", "reason": f"Non-finite or invalid ddG value `{ddg_str}`."})
                continue
            ddg_val, val_unit_source = _convert_energy_to_kcal(ddg_raw, val_unit_kind)
            unit_sources_seen.add(val_unit_source)
            if val_unit_kind == "unknown_assumed_kcal_mol":
                bare_val_headers.add(val_col)

            err_pick = _pick_header_value(norm, ddg_err_key_specs)
            err_val: float | None = None
            err_source = "absent"
            if err_pick is not None and err_pick[2] != "":
                err_col, err_unit_kind, err_str = err_pick
                parsed_err = _safe_finite_float(err_str)
                if parsed_err is None or parsed_err < 0.0:
                    err_val = None
                    err_source = "invalid"
                    invalid_err_count += 1
                else:
                    eff_err_unit = err_unit_kind
                    if eff_err_unit == "unknown_assumed_kcal_mol" and val_unit_kind == "kj_mol":
                        eff_err_unit = "kj_mol"
                        bare_err_scaled_headers.add(err_col)
                    err_val, _ = _convert_energy_to_kcal(parsed_err, eff_err_unit)
                    err_source = "reported"
            else:
                absent_err_count += 1

            unit_label = (
                "kcal/mol (converted from kJ/mol via /4.184; OpenFE pairwise ddG)"
                if val_unit_source == "converted_from_kj_mol"
                else (
                    "kcal/mol (assumed; unit header unspecified)"
                    if val_unit_source == "unknown_assumed_kcal_mol"
                    else "kcal/mol (OpenFE pairwise ddG)"
                )
            )
            edges.append(
                {
                    "ligand_a": la,
                    "ligand_b": lb,
                    "ddg_kcal_mol": round(ddg_val, 3),
                    "uncertainty_kcal_mol": round(err_val, 3) if err_val is not None else None,
                    "uncertainty_source": err_source,
                    "unit_source": val_unit_source,
                    "unit": unit_label,
                }
            )
            canon_pair = (la, lb) if la < lb else (lb, la)
            signed_val = ddg_val if la < lb else -ddg_val
            direction = "forward" if la < lb else "reverse"
            pair_obs.setdefault(canon_pair, []).append((signed_val, err_val, direction))
            g.add_edge(la, lb)

        if not edges:
            raise ValueError(f"No valid OpenFE pairwise ddG rows (finite) parsed from `{safe.name}`.")

        rows_parsed = len(edges)
        if rows_parsed != rows_seen:
            import_warnings.append(
                f"Skipped {rows_seen - rows_parsed} of {rows_seen} row(s) during OpenFE ddG import (see failed_rows)."
            )
        if bare_val_headers:
            import_warnings.append(
                f"Header(s) {sorted(bare_val_headers)} omit explicit energy unit; treated as `unknown_assumed_kcal_mol` "
                "(verify table is not in kJ/mol, which differs by 4.184x)."
            )
        if bare_err_scaled_headers:
            import_warnings.append(
                f"Uncertainty header(s) {sorted(bare_err_scaled_headers)} lacked an explicit unit alongside kJ/mol ddG values "
                "and were scaled by /4.184 to kcal/mol."
            )
        if absent_err_count > 0:
            import_warnings.append(
                f"{absent_err_count} of {rows_parsed} parsed ddG row(s) lacked reported uncertainty; "
                "`uncertainty_kcal_mol` set to None (`uncertainty_source='absent'`, never fabricated as 0.0)."
            )
        if invalid_err_count > 0:
            import_warnings.append(
                f"{invalid_err_count} of {rows_parsed} parsed ddG row(s) had non-finite or negative uncertainty; "
                "`uncertainty_kcal_mol` set to None (`uncertainty_source='invalid'`)."
            )

        directed_ddg: dict[tuple[str, str], tuple[float, float | None]] = {}
        forward_reverse_checks: list[dict[str, Any]] = []
        hysteresis_warnings: list[str] = []
        max_obs = 0.0

        for (u, v), obs_list in sorted(pair_obs.items()):
            # Check explicit forward vs reverse 2-edge hysteresis when both directions exist
            fwd_vals = [o[0] for o in obs_list if o[2] == "forward"]
            rev_vals = [o[0] for o in obs_list if o[2] == "reverse"]
            if fwd_vals and rev_vals:
                # Note: rev_vals were negated into (u->v) orientation, so |mean(fwd) - mean(rev)| == |ddg(u->v) + ddg(v->u)|!
                fr_hyst = abs(sum(fwd_vals) / len(fwd_vals) - sum(rev_vals) / len(rev_vals))
                max_obs = max(max_obs, fr_hyst)
                fr_pass = fr_hyst <= float(max_cycle_error_kcal)
                forward_reverse_checks.append(
                    {
                        "pair": [u, v],
                        "abs_hysteresis_kcal_mol": round(fr_hyst, 3),
                        "passes_gate": fr_pass,
                    }
                )
                if not fr_pass:
                    hysteresis_warnings.append(
                        f"Forward/reverse edge hysteresis {u} <-> {v} = {fr_hyst:.3f} kcal/mol "
                        f"(exceeds gate {max_cycle_error_kcal:.2f} kcal/mol)."
                    )
            # Flag same-direction duplicate disagreement exceeding gate (never silently mask discordant replicates!)
            for dir_lbl, vals_dir in (("forward", fwd_vals), ("reverse", rev_vals)):
                if len(vals_dir) >= 2:
                    spread = max(vals_dir) - min(vals_dir)
                    if spread > float(max_cycle_error_kcal):
                        hysteresis_warnings.append(
                            f"Duplicate {dir_lbl} edge disagreement on {u} <-> {v}: spread = {spread:.3f} kcal/mol "
                            f"(exceeds gate {max_cycle_error_kcal:.2f} kcal/mol)."
                        )
            # Combine replicate/bidirectional observations via inverse-variance weighting (guarded against None/overflow)
            use_ivw = False
            comb_err: float | None = None
            obs_errs = [o[1] for o in obs_list]
            if all(e is not None and e > 1e-9 for e in obs_errs):
                ws = [1.0 / (float(e) * float(e)) for e in obs_errs if e is not None]
                wsum = sum(ws)
                if wsum > 0.0 and math.isfinite(wsum):
                    mean_d = sum(o[0] * w for o, w in zip(obs_list, ws, strict=True)) / wsum
                    comb_err = math.sqrt(1.0 / wsum)
                    use_ivw = True
            if not use_ivw:
                mean_d = sum(o[0] for o in obs_list) / len(obs_list)
                if all(e is not None for e in obs_errs):
                    comb_err = math.sqrt(sum(float(e) * float(e) for e in obs_errs if e is not None)) / len(obs_list)
                else:
                    comb_err = None
            directed_ddg[(u, v)] = (mean_d, comb_err)
            directed_ddg[(v, u)] = (-mean_d, comb_err)

        cycles_report: list[dict[str, Any]] = []
        for idx, raw_cyc in enumerate(nx.minimum_cycle_basis(g), start=1):
            cyc = _order_cycle_nodes(g, raw_cyc)
            k = len(cyc)
            sum_ddg = 0.0
            sum_var = 0.0
            all_cycle_errs_present = True
            missing_edge = False
            for ci in range(k):
                u, v = cyc[ci], cyc[(ci + 1) % k]
                pair_val = directed_ddg.get((u, v))
                if pair_val is None:
                    missing_edge = True
                    hysteresis_warnings.append(f"Cycle C{idx} missing directed ddG edge `{u} -> {v}`; skipped hysteresis sum.")
                    break
                dv, ev = pair_val
                sum_ddg += dv
                if ev is None:
                    all_cycle_errs_present = False
                else:
                    sum_var += ev * ev
            if missing_edge:
                continue
            abs_hyst = abs(sum_ddg)
            prop_err: float | None = round(math.sqrt(sum_var), 3) if all_cycle_errs_present else None
            max_obs = max(max_obs, abs_hyst)
            passed = abs_hyst <= float(max_cycle_error_kcal)
            if not passed:
                hysteresis_warnings.append(
                    f"Cycle C{idx} ({' -> '.join(cyc + [cyc[0]])}) closure hysteresis = {abs_hyst:.3f} kcal/mol "
                    f"(exceeds gate {max_cycle_error_kcal:.2f} kcal/mol)."
                )
            cycles_report.append(
                {
                    "cycle_id": f"C{idx}",
                    "nodes": cyc,
                    "length": k,
                    "signed_cycle_sum_kcal_mol": round(sum_ddg, 3),
                    "abs_hysteresis_kcal_mol": round(abs_hyst, 3),
                    "propagated_uncertainty_kcal_mol": prop_err,
                    "passes_gate": passed,
                }
            )

        has_any_check = len(cycles_report) > 0 or len(forward_reverse_checks) > 0
        all_pass: bool | None = (
            all(c["passes_gate"] for c in cycles_report) and all(fr["passes_gate"] for fr in forward_reverse_checks)
            if has_any_check
            else None
        )
        return {
            "source": str(safe),
            "report_type": "ddg",
            "count": rows_parsed,
            "rows_seen": rows_seen,
            "rows_parsed": rows_parsed,
            "unit_source": _summarize_unit_source(unit_sources_seen),
            "edges": edges,
            "failed_rows": failed_rows,
            "warnings": import_warnings,
            "cycle_closure": {
                "has_cycle_closure": len(cycles_report) > 0,
                "cycle_count": len(cycles_report),
                "forward_reverse_checks": forward_reverse_checks,
                "max_cycle_error_kcal": float(max_cycle_error_kcal),
                "max_observed_hysteresis_kcal": round(max_obs, 3) if has_any_check else None,
                "all_cycles_pass": all_pass,
                "status": ("PASS" if all_pass else "FAIL") if all_pass is not None else "NOT_APPLICABLE_NO_CYCLES",
                "cycles": cycles_report,
                "warnings": hysteresis_warnings,
            },
        }

    rows: list[dict[str, Any]] = []
    failed_dg_rows: list[dict[str, str]] = []
    dg_warnings: list[str] = []
    dg_bare_val_headers: set[str] = set()
    dg_bare_err_scaled_headers: set[str] = set()
    dg_unit_sources: set[str] = set()
    dg_absent_err_count = 0
    dg_invalid_err_count = 0
    dg_rows_seen = 0

    for row_idx, row in enumerate(reader, start=1):
        dg_rows_seen += 1
        norm = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
        lig = norm.get("ligand") or norm.get("ligand_a") or norm.get("ligand_i") or norm.get("name") or ""
        if not lig:
            failed_dg_rows.append({"row": str(row_idx), "ligand": "", "reason": "Missing ligand identifier."})
            continue
        val_pick = _pick_header_value(norm, dg_key_specs)
        if val_pick is None or val_pick[2] == "":
            failed_dg_rows.append({"row": str(row_idx), "ligand": lig, "reason": "Missing or empty DG value."})
            continue
        val_col, val_unit_kind, dg_str = val_pick
        dg_raw = _safe_finite_float(dg_str)
        if dg_raw is None:
            failed_dg_rows.append({"row": str(row_idx), "ligand": lig, "reason": f"Non-finite or invalid DG `{dg_str}`."})
            continue
        dg_val, val_unit_source = _convert_energy_to_kcal(dg_raw, val_unit_kind)
        dg_unit_sources.add(val_unit_source)
        if val_unit_kind == "unknown_assumed_kcal_mol":
            dg_bare_val_headers.add(val_col)

        err_pick = _pick_header_value(norm, dg_err_key_specs)
        err_val_dg: float | None = None
        err_source_dg = "absent"
        if err_pick is not None and err_pick[2] != "":
            err_col, err_unit_kind, err_str = err_pick
            parsed_err = _safe_finite_float(err_str)
            if parsed_err is None or parsed_err < 0.0:
                err_val_dg = None
                err_source_dg = "invalid"
                dg_invalid_err_count += 1
            else:
                eff_err_unit = err_unit_kind
                if eff_err_unit == "unknown_assumed_kcal_mol" and val_unit_kind == "kj_mol":
                    eff_err_unit = "kj_mol"
                    dg_bare_err_scaled_headers.add(err_col)
                err_val_dg, _ = _convert_energy_to_kcal(parsed_err, eff_err_unit)
                err_source_dg = "reported"
        else:
            dg_absent_err_count += 1

        unit_label = (
            "kcal/mol (converted from kJ/mol via /4.184; OpenFE RBFE/MLE)"
            if val_unit_source == "converted_from_kj_mol"
            else (
                "kcal/mol (assumed; unit header unspecified)"
                if val_unit_source == "unknown_assumed_kcal_mol"
                else "kcal/mol (OpenFE RBFE/MLE)"
            )
        )
        rows.append(
            {
                "ligand_id": lig,
                "dg_kcal_mol": round(dg_val, 3),
                "uncertainty_kcal_mol": round(err_val_dg, 3) if err_val_dg is not None else None,
                "uncertainty_source": err_source_dg,
                "unit_source": val_unit_source,
                "unit": unit_label,
            }
        )

    if not rows:
        raise ValueError(
            f"No valid OpenFE gather rows (finite) parsed from `{safe.name}` (expected headers like `ligand` + `DG(MLE) (kcal/mol)` / `DG (kcal/mol)`)."
        )
    dg_rows_parsed = len(rows)
    if dg_rows_parsed != dg_rows_seen:
        dg_warnings.append(
            f"Skipped {dg_rows_seen - dg_rows_parsed} of {dg_rows_seen} row(s) during OpenFE dG import (see failed_rows)."
        )
    if dg_bare_val_headers:
        dg_warnings.append(
            f"Header(s) {sorted(dg_bare_val_headers)} omit explicit energy unit; treated as `unknown_assumed_kcal_mol` "
            "(verify table is not in kJ/mol, which differs by 4.184x)."
        )
    if dg_bare_err_scaled_headers:
        dg_warnings.append(
            f"Uncertainty header(s) {sorted(dg_bare_err_scaled_headers)} lacked an explicit unit alongside kJ/mol dG values "
            "and were scaled by /4.184 to kcal/mol."
        )
    if dg_absent_err_count > 0:
        dg_warnings.append(
            f"{dg_absent_err_count} of {dg_rows_parsed} parsed dG row(s) lacked reported uncertainty; "
            "`uncertainty_kcal_mol` set to None (`uncertainty_source='absent'`, never fabricated as 0.0)."
        )
    if dg_invalid_err_count > 0:
        dg_warnings.append(
            f"{dg_invalid_err_count} of {dg_rows_parsed} parsed dG row(s) had non-finite or negative uncertainty; "
            "`uncertainty_kcal_mol` set to None (`uncertainty_source='invalid'`)."
        )

    rows.sort(key=lambda r: r["dg_kcal_mol"])
    return {
        "source": str(safe),
        "report_type": "dg",
        "count": dg_rows_parsed,
        "rows_seen": dg_rows_seen,
        "rows_parsed": dg_rows_parsed,
        "unit_source": _summarize_unit_source(dg_unit_sources),
        "predictions": rows,
        "failed_rows": failed_dg_rows,
        "warnings": dg_warnings,
    }
