"""Standard FigMOL Studio handoff bundle (`figdock_triage_bundle`) & reproducible delivery generator.

Produces:
  - Assembled clean complex `.cif` files (protein chains + docked ligand chain `L`) + original `.sdf` + sidecar
    `<stem>_metrics.json` directly readable by `FigMOL Studio`'s `triage_folder` (`figmol triage <dir>`).
  - Formula-injection-safe `figdock_leaderboard.csv` (neutralizing `= + - @ \\t \\r`).
  - Scale-separated `figdock_scores.json` & publication SAR scatter SVG (`sar_scatter.svg`).
  - Reproducible `docking_recipe.yaml` + honest academic `methods.txt` disclosing units, licenses & OOD caveats.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import gemmi
import yaml

from figdock._version import __version__
from figdock.compat import safe_read_sdf
from figdock.security import safe_hex_color, sanitize_csv_cell, sanitize_identifier, validate_safe_path


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _assemble_complex_cif(receptor_path: Path, pose_sdf: Path, out_cif: Path, ligand_resname: str = "LIG") -> Path:
    """Merge clean receptor structure + docked 3D ligand SDF into a single clean mmCIF for FigMOL Studio."""
    st = gemmi.read_structure(str(receptor_path))
    if len(st) == 0:
        raise ValueError(f"Receptor structure `{receptor_path.name}` is empty.")
    model = st[0]
    used_chains = {c.name for c in model}
    lig_chain_id = next((c for c in "LXYZMNOPQRSTUV" if c not in used_chains), "Z")

    mols = safe_read_sdf(pose_sdf, remove_hs=True, sanitize=False)
    mol = next((m for m in mols if m is not None), None)
    if mol is None or mol.GetNumConformers() == 0:
        raise ValueError(f"Cannot assemble complex: invalid 3D SDF `{pose_sdf.name}`.")

    conf = mol.GetConformer()
    lig_res = gemmi.Residue()
    lig_res.name = sanitize_identifier(ligand_resname, fallback="LIG", max_len=3).upper()[:3]
    lig_res.seqid = gemmi.SeqId(1, " ")
    lig_res.het_flag = "H"

    elem_counts: dict[str, int] = {}
    for i in range(mol.GetNumAtoms()):
        rd_atom = mol.GetAtomWithIdx(i)
        sym = rd_atom.GetSymbol()
        elem_counts[sym] = elem_counts.get(sym, 0) + 1
        atom = gemmi.Atom()
        atom.name = f"{sym}{elem_counts[sym]}"[:4]
        atom.element = gemmi.Element(sym)
        pos = conf.GetAtomPosition(i)
        atom.pos = gemmi.Position(float(pos.x), float(pos.y), float(pos.z))
        atom.occ = 1.0
        atom.b_iso = 20.0
        lig_res.add_atom(atom)

    lig_chain = gemmi.Chain(lig_chain_id)
    lig_chain.add_residue(lig_res)
    model.add_chain(lig_chain)

    out_cif.parent.mkdir(parents=True, exist_ok=True)
    st.make_mmcif_document().write_file(str(out_cif))
    return out_cif


def render_sar_scatter_svg(ranked_poses: list[dict[str, Any]], title: str = "FigDock Affinity vs Interface SAR") -> str:
    """Render a publication-ready SVG scatter plot keeping native physical/AI units transparent."""
    width, height = 740, 440
    ml, mr, mt, mb = 74, 34, 58, 60
    pw, ph = width - ml - mr, height - mt - mb

    # Pick primary x-axis metric honestly without blending scales
    x_field = "vina_kcal_mol"
    x_label = "Vina Affinity (kcal/mol, more negative = stronger)"
    if not any(r.get("vina_kcal_mol") is not None for r in ranked_poses):
        if any(r.get("boltz2_affinity_pred") is not None for r in ranked_poses):
            x_field = "boltz2_affinity_pred"
            x_label = "Boltz-2 Affinity Proxy (log10 IC50 uM, lower = tighter)"
        else:
            x_field = "consensus_rank_score"
            x_label = "Scale-Free Consensus Rank Score (0-1)"

    y_field = "buried_dsasa_a2"
    y_label = "Buried Ligand ΔSASA (A^2, Shrake-Rupley rdFreeSASA)"

    pts = [
        r for r in ranked_poses if r.get(x_field) is not None and r.get(y_field) is not None
    ]
    xs = [float(r[x_field]) for r in pts] or [-10.0, -4.0]
    ys = [float(r[y_field]) for r in pts] or [0.0, 400.0]
    xmin, xmax = min(xs) - 0.5, max(xs) + 0.5
    ymin, ymax = max(0.0, min(ys) - 20.0), max(ys) + 40.0
    if abs(xmax - xmin) < 1e-6:
        xmin, xmax = xmin - 1.0, xmax + 1.0
    if abs(ymax - ymin) < 1e-6:
        ymin, ymax = ymin - 10.0, ymax + 10.0

    def sx(v: float) -> float:
        return ml + (v - xmin) / (xmax - xmin) * pw

    def sy(v: float) -> float:
        return mt + ph - (v - ymin) / (ymax - ymin) * ph

    c_pass = safe_hex_color("#0F766E")
    c_pareto = safe_hex_color("#2563EB")
    c_fail = safe_hex_color("#DC2626")
    c_unval = safe_hex_color("#64748B")

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" font-family="Inter, Arial, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#FFFFFF" rx="8"/>',
        f'<text x="{ml}" y="28" font-size="15" font-weight="700" fill="#0F172A">{escape(title)}</text>',
        f'<text x="{ml}" y="46" font-size="11" fill="#475569">Blue = Pareto (PB PASS) | Teal = PB PASS | Red X = PB FAIL | Gray O = Not Evaluated</text>',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>',
    ]

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        xv = xmin + frac * (xmax - xmin)
        yv = ymin + frac * (ymax - ymin)
        px = sx(xv)
        py = sy(yv)
        lines.append(f'<line x1="{px:.1f}" y1="{mt}" x2="{px:.1f}" y2="{mt+ph}" stroke="#E2E8F0" stroke-width="1"/>')
        lines.append(f'<line x1="{ml}" y1="{py:.1f}" x2="{ml+pw}" y2="{py:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        lines.append(f'<text x="{px:.1f}" y="{mt+ph+18}" text-anchor="middle" font-size="10" fill="#475569">{xv:.2f}</text>')
        lines.append(f'<text x="{ml-8}" y="{py+3:.1f}" text-anchor="end" font-size="10" fill="#475569">{yv:.0f}</text>')

    lines.append(f'<text x="{ml + pw / 2:.1f}" y="{height - 14}" text-anchor="middle" font-size="12" font-weight="600" fill="#1E293B">{escape(x_label)}</text>')
    lines.append(
        f'<text x="20" y="{mt + ph / 2:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#1E293B" transform="rotate(-90 20 {mt + ph / 2:.1f})">{escape(y_label)}</text>'
    )

    pareto_label_idx = 0
    for r in pts:
        px = sx(float(r[x_field]))
        py = sy(float(r[y_field]))
        lid = str(r.get("ligand_id") or "")[:14]
        pb_val = r.get("pb_valid")
        if pb_val is None:
            lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5" fill="none" stroke="{c_unval}" stroke-width="1.8"/>')
        elif pb_val is False:
            lines.append(f'<path d="M {px-5:.1f} {py-5:.1f} L {px+5:.1f} {py+5:.1f} M {px+5:.1f} {py-5:.1f} L {px-5:.1f} {py+5:.1f}" stroke="{c_fail}" stroke-width="2"/>')
        elif r.get("is_pareto_front"):
            lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6.5" fill="{c_pareto}" stroke="#FFFFFF" stroke-width="1.5"/>')
            # Stagger adjacent Pareto labels vertically so nearby hits stay readable
            dy_off = -10.0 if (pareto_label_idx % 2 == 0) else 16.0
            pareto_label_idx += 1
            lines.append(f'<text x="{px+9:.1f}" y="{py+dy_off:.1f}" font-size="9.5" font-weight="600" fill="#1E293B">{escape(lid)}</text>')
        else:
            lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5" fill="{c_pass}" opacity="0.88"/>')

    lines.append("</svg>")
    return "\n".join(lines)


def export_figmol_triage_bundle(
    *,
    output_dir: str | Path,
    receptor_path: str | Path,
    ranked_poses: list[dict[str, Any]],
    recipe_meta: dict[str, Any] | None = None,
    top_n: int = 20,
    created_at_override: str | None = None,
) -> dict[str, Any]:
    """Export a lossless, portable `figdock_triage_bundle` directory directly consumable by `FigMOL Studio`."""
    out_dir = validate_safe_path(output_dir, allow_dir=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_safe = validate_safe_path(receptor_path, must_exist=True, allowed_suffixes={".cif", ".mmcif", ".pdb"})

    selected = ranked_poses[: max(1, int(top_n))]
    exported_complexes: list[dict[str, Any]] = []
    skipped_poses: list[dict[str, Any]] = []
    used_stems: set[str] = set()

    for idx, pose in enumerate(selected, start=1):
        raw_lid = str(pose.get("ligand_id") or f"pose_{idx}")
        lid = sanitize_identifier(raw_lid, fallback=f"pose_{idx}")
        stem = f"rank{idx:02d}_{lid}"
        if stem in used_stems:
            stem = f"{stem}_{idx:02d}"
        used_stems.add(stem)
        cif_path = out_dir / f"{stem}.cif"
        sdf_copy: Path | None = None

        src_cif = pose.get("complex_cif_path")
        src_sdf = pose.get("sdf_path")

        try:
            if src_cif and Path(src_cif).exists():
                shutil.copy2(src_cif, cif_path)
            elif src_sdf and Path(src_sdf).exists():
                _assemble_complex_cif(rec_safe, Path(src_sdf), cif_path)
            else:
                skipped_poses.append(
                    {
                        "rank": idx,
                        "ligand_id": raw_lid,
                        "parent_id": pose.get("parent_id"),
                        "reason": "Neither complex_cif_path nor sdf_path exists on disk.",
                    }
                )
                continue
        except Exception as exc:
            skipped_poses.append(
                {
                    "rank": idx,
                    "ligand_id": raw_lid,
                    "parent_id": pose.get("parent_id"),
                    "reason": f"Complex assembly failed: {exc}",
                }
            )
            continue

        if src_sdf and Path(src_sdf).exists():
            sdf_copy = out_dir / f"{stem}.sdf"
            shutil.copy2(src_sdf, sdf_copy)

        # Lossless FigDock sidecar (`figdock.triage_sidecar.v1`): preserves EVERY native score & identity field!
        pb_val = pose.get("pb_valid")
        engine_name = str(pose.get("engine") or "vina")
        sidecar = {
            "schema": "figdock.triage_sidecar.v1",
            "generator": f"figdock:{engine_name}",
            "engine": engine_name,
            "ligand_id": raw_lid,
            "parent_id": pose.get("parent_id") or raw_lid,
            "pose_rank": pose.get("pose_rank", idx),
            "consensus_rank": pose.get("consensus_rank", idx),
            "figdock_consensus_rank_score": pose.get("consensus_rank_score"),
            "is_pareto_front": bool(pose.get("is_pareto_front", False)),
            "iptm": pose.get("boltz2_iptm") if pose.get("boltz2_iptm") is not None else pose.get("chai1_iptm"),
            "ptm": pose.get("boltz2_ptm"),
            "vina_kcal_mol": pose.get("vina_kcal_mol"),
            "vinardo_kcal_mol": pose.get("vinardo_kcal_mol"),
            "affinity_pred_value": pose.get("boltz2_affinity_pred"),
            "affinity_probability_binary": pose.get("boltz2_affinity_prob"),
            "chai1_aggregate_score": pose.get("chai1_aggregate_score"),
            "chai1_iptm": pose.get("chai1_iptm"),
            "gnina_cnn_score": pose.get("gnina_cnn_score"),
            "gnina_cnn_affinity": pose.get("gnina_cnn_affinity"),
            "pb_valid": pb_val,
            "pb_status": "PASS" if pb_val is True else ("FAIL" if pb_val is False else "NOT_EVALUATED"),
            "pb_pass_count": pose.get("pb_pass_count"),
            "pb_total_checks": pose.get("pb_total_checks"),
            "pb_pass_ratio": pose.get("pb_pass_ratio"),
            "pb_failed_checks": pose.get("pb_failed_checks", []),
            "rmsd": pose.get("ref_rmsd_a"),
            "ref_rmsd_a": pose.get("ref_rmsd_a"),
            "rmsd_lb_a": pose.get("rmsd_lb_a"),
            "rmsd_ub_a": pose.get("rmsd_ub_a"),
            "cross_engine_rmsd_a": pose.get("cross_engine_rmsd_a"),
            "interface_hbonds": pose.get("interface_hbonds"),
            "min_protein_dist_a": pose.get("min_protein_dist_a"),
            "contact_atoms_4a": pose.get("contact_atoms_4a"),
            "buried_dsasa_a2": pose.get("buried_dsasa_a2"),
            "sasa_method": pose.get("sasa_method", "rdFreeSASA_ShrakeRupley"),
            "metal_chelation_count": pose.get("metal_chelation_count", 0),
            "min_metal_dist_a": pose.get("min_metal_dist_a"),
            "metal_clash_detected": bool(pose.get("metal_clash_detected", False)),
            "dual_paradigm_consensus": bool(pose.get("dual_paradigm_consensus", False)),
            "rank_contributions": pose.get("rank_contributions") or {},
            "zscore_contributions": pose.get("zscore_contributions") or {},
            "extra_metrics": pose.get("extra_metrics") or {},
        }
        metrics_file = out_dir / f"{stem}_metrics.json"
        metrics_file.write_text(
            json.dumps(sidecar, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

        if pose.get("boltz2_affinity_pred") is not None or pose.get("boltz2_affinity_prob") is not None:
            aff_file = out_dir / f"affinity_{stem}.json"
            aff_file.write_text(
                json.dumps(
                    {
                        "affinity_pred_value": pose.get("boltz2_affinity_pred"),
                        "affinity_probability_binary": pose.get("boltz2_affinity_prob"),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
                newline="\n",
            )

        # Store portable POSIX relative paths inside bundle JSON (cross-OS copy-safe!)
        exported_complexes.append(
            {
                "rank": idx,
                "ligand_id": raw_lid,
                "parent_id": pose.get("parent_id") or raw_lid,
                "engine": engine_name,
                "complex_cif": cif_path.name,
                "ligand_sdf": sdf_copy.name if sdf_copy else None,
                "metrics_json": metrics_file.name,
            }
        )

    ts = created_at_override or datetime.now(UTC).isoformat(timespec="seconds")
    # 1. Scale-separated, portable figdock_scores.json (sanitizing absolute paths from pose copies)
    portable_poses: list[dict[str, Any]] = []
    for pose in selected:
        clean_p = dict(pose)
        for path_k in ("sdf_path", "complex_cif_path"):
            if clean_p.get(path_k):
                clean_p[path_k] = Path(str(clean_p[path_k])).name
        portable_poses.append(clean_p)

    scores_path = out_dir / "figdock_scores.json"
    scores_payload = {
        "schema": "figdock_triage_bundle.v2",
        "figdock_version": __version__,
        "created_at": ts,
        "receptor_file": rec_safe.name,
        "receptor_sha256": _file_sha256(rec_safe),
        "exported_count": len(exported_complexes),
        "skipped_count": len(skipped_poses),
        "complexes": exported_complexes,
        "skipped_poses": skipped_poses,
        "ranked_poses": portable_poses,
    }
    scores_path.write_text(
        json.dumps(scores_payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # 2. Formula-injection-safe figdock_leaderboard.csv
    csv_path = out_dir / "figdock_leaderboard.csv"
    cols = [
        "consensus_rank",
        "ligand_id",
        "parent_id",
        "engine",
        "pb_valid",
        "pb_pass_ratio",
        "vina_kcal_mol",
        "vinardo_kcal_mol",
        "boltz2_affinity_pred",
        "boltz2_affinity_prob",
        "ref_rmsd_a",
        "interface_hbonds",
        "buried_dsasa_a2",
        "metal_chelation_count",
        "min_metal_dist_a",
        "metal_clash_detected",
        "dual_paradigm_consensus",
        "is_pareto_front",
        "consensus_rank_score",
        "pb_failed_checks",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for pose in selected:
            row_vals = []
            for c in cols:
                v = pose.get(c)
                if c == "pb_valid" and v is None:
                    v = "NOT_EVALUATED"
                elif isinstance(v, list):
                    v = "; ".join(str(x) for x in v)
                row_vals.append(sanitize_csv_cell(v))
            w.writerow(row_vals)

    # 3. SAR scatter vector SVG
    sar_svg = render_sar_scatter_svg(selected)
    sar_svg_path = out_dir / "sar_scatter.svg"
    sar_svg_path.write_text(sar_svg, encoding="utf-8", newline="\n")

    # 4. Reproducible docking_recipe.yaml
    recipe = {
        "schema": "figdock.recipe.v1",
        "figdock_version": __version__,
        "generated_at": ts,
        "receptor": {"filename": rec_safe.name, "sha256": _file_sha256(rec_safe)},
        "parameters": recipe_meta or {},
        "exported_complexes": len(exported_complexes),
        "skipped_poses": len(skipped_poses),
    }
    recipe_path = out_dir / "docking_recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8", newline="\n")

    # 5. Honest academic methods.txt (exact PoseBusters coverage disclosure — never overclaims partial gating!)
    engines_used = sorted({str(p.get("engine") or "unknown") for p in selected})
    pb_eval_n = sum(1 for p in selected if p.get("pb_valid") is not None)
    if selected and pb_eval_n == len(selected):
        pb_sentence = (
            f"All {pb_eval_n}/{len(selected)} exported poses were gated through PoseBusters v0.6.5 (BSD-3-Clause) physical plausibility checks and ranked via "
            "scale-separated evidence-weighted ordinal rank averaging and Pareto frontier analysis without blending incompatible scoring units. "
        )
    elif pb_eval_n > 0:
        pb_sentence = (
            f"Partial PoseBusters coverage: {pb_eval_n}/{len(selected)} exported poses were gated through PoseBusters v0.6.5 (BSD-3-Clause); "
            f"the remaining {len(selected) - pb_eval_n} pose(s) are explicitly marked `NOT_EVALUATED`. "
        )
    else:
        pb_sentence = (
            "PoseBusters physical gating was not run on these poses (`pb_valid=NOT_EVALUATED`); run `figdock validate` before publication. "
        )
    methods_text = (
        f"Molecular docking and affinity funnel curation were performed with FigDock v{__version__} (MIT license, zero GPL).\n"
        f"Receptor preparation used Gemmi (MPL-2.0) altloc/buffer cleaning with explicit catalytic metal and cofactor preservation, "
        f"pH-aware protonation (PDB2PQR>=3.0.0 BSD-3 / PROPKA or Hydride BSD-3), and unmodified Meeko (LGPL-2.1) PDBQT compilation. "
        f"Ligands were standardized and desalted with RDKit MolStandardize (BSD-3), protonated at physiological pH via Dimorphite-DL (Apache-2.0), "
        f"embedded in 3D via ETKDGv3/MMFF94s, and compiled with Meeko.\n"
        f"Active docking/co-folding engine(s): {', '.join(engines_used)}. "
        f"{pb_sentence}"
        f"Buried ligand interface area (buried_dsasa_a2) was computed via Shrake-Rupley rdFreeSASA (1.4 A probe). "
        f"Note: empirical docking energies (Vina/Vinardo, kcal/mol) and AI affinity proxies (Boltz-2 log10 IC50 uM) exhibit target-dependent error "
        f"on out-of-distribution targets and activity cliffs; top congeneric leads should undergo relative binding free energy (OpenFE RBFE, MIT) "
        f"refinement and experimental assay validation.\n"
    )
    methods_path = out_dir / "methods.txt"
    methods_path.write_text(methods_text, encoding="utf-8", newline="\n")

    return {
        "bundle_dir": str(out_dir),
        "exported_count": len(exported_complexes),
        "skipped_count": len(skipped_poses),
        "skipped_poses": skipped_poses,
        "complexes": [
            {
                **c,
                "complex_cif": str(out_dir / c["complex_cif"]),
                "ligand_sdf": str(out_dir / c["ligand_sdf"]) if c.get("ligand_sdf") else None,
                "metrics_json": str(out_dir / c["metrics_json"]),
            }
            for c in exported_complexes
        ],
        "scores_json": str(scores_path),
        "leaderboard_csv": str(csv_path),
        "sar_svg_path": str(sar_svg_path),
        "sar_svg": sar_svg,
        "recipe_yaml": str(recipe_path),
        "methods_txt": str(methods_path),
        "figmol_handoff_command": f'figmol triage "{out_dir}"',
    }
