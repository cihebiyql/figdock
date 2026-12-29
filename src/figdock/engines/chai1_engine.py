"""Chai-1 (Apache-2.0 code + weights) AI co-folding cross-validation adapter.

Compliance guarantee:
  - Strictly supports Apache-2.0 Chai-1 open weights ONLY.
  - Explicitly rejects proprietary closed-weight models per `license_ci_policy.json`.
  - Honestly probes `chai_lab` availability; never fabricates scores.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shlex
from pathlib import Path
from typing import Any

import numpy as np

from figdock.engines.base import BaseDockingEngine, EngineStatus, PoseResult
from figdock.engines.boltz2_engine import _extract_ligand_sdf_from_cif, extract_protein_sequences_from_structure
from figdock.jobs.compute_backend import ComputeBackend, plan_staged_input_names
from figdock.science.validation_rank import infer_parent_id
from figdock.security import sanitize_identifier, validate_safe_path


class Chai1Engine(BaseDockingEngine):
    """Apache-2.0 Chai-1 co-folding cross-validation engine."""

    engine_name = "chai1"

    def check_available(self) -> EngineStatus:
        has_pkg = importlib.util.find_spec("chai_lab") is not None
        version: str | None = None
        if has_pkg:
            try:
                import importlib.metadata as md

                version = md.version("chai_lab")
            except Exception:
                version = "installed"
        return EngineStatus(
            name="chai1",
            display_name="Chai-1 (Apache-2.0 Cross-Validation)",
            category="ai_cofold",
            license="Apache-2.0 (code + weights)",
            installed=has_pkg,
            available=has_pkg,
            version=version,
            executable_path="python:chai_lab" if has_pkg else None,
            bundled=False,
            supports_local=False,
            supports_remote_bundle=True,
            score_unit="aggregate_score & ipTM in [0, 1] (structural confidence; not kcal/mol)",
            notes=(
                "Open-weight Apache-2.0 co-folding model (`chai_lab` detected; currently supports `remote_bundle` export and output parsing only)."
                if has_pkg
                else "Not installed locally. Currently supports `remote_bundle` export (Chai-1 FASTA + Slurm GPU script) and output parsing."
            ),
            install_hint="Install on Linux/WSL2 CUDA GPU: `pip install chai_lab` (Apache-2.0).",
        )

    def prepare_inputs(
        self,
        *,
        output_dir: str | Path,
        receptor_path: str | Path | None = None,
        protein_sequences: list[dict[str, str]] | None = None,
        ligands: list[dict[str, str]],
        model_tag: str = "chai1",
    ) -> dict[str, Any]:
        # Hard guard against proprietary closed-weight models per license_ci_policy.json
        if "protenix_v2" in model_tag.lower() or "protenix-v2" in model_tag.lower():  # compliance-allow: WEIGHTS-PROTENIX-V2
            raise PermissionError(
                "WEIGHTS-PROTENIX-V2 blocked: proprietary weights are disallowed by FigDock license policy."  # compliance-allow: WEIGHTS-PROTENIX-V2
            )

        out_dir = validate_safe_path(output_dir, allow_dir=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        if protein_sequences:
            chains = protein_sequences
        elif receptor_path is not None:
            chains = extract_protein_sequences_from_structure(Path(receptor_path))
        else:
            raise ValueError("Either `receptor_path` or `protein_sequences` is required for Chai-1.")
        if not ligands:
            raise ValueError("At least one ligand with SMILES is required for Chai-1.")

        fasta_jobs: list[dict[str, str]] = []
        for idx, item in enumerate(ligands, start=1):
            lid = sanitize_identifier(str(item.get("variant_id") or item.get("id") or f"LIG_{idx:03d}"), fallback=f"LIG_{idx:03d}")
            smi = (item.get("canonical_smiles") or item.get("smiles") or "").strip()
            if not smi:
                raise ValueError(f"Ligand `{lid}` missing SMILES for Chai-1 FASTA.")
            lines: list[str] = []
            for c in chains:
                lines.append(f">protein|name=chain_{c['chain_id']}")
                lines.append(c["sequence"])
            lines.append(f">ligand|name={lid}")
            lines.append(smi)
            fp = out_dir / f"chai1_{lid}.fasta"
            fp.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
            fasta_jobs.append({"ligand_id": lid, "fasta_path": str(fp)})

        return {"engine": "chai1", "output_dir": str(out_dir), "fasta_jobs": fasta_jobs}

    def run_local(self, **kwargs: Any) -> dict[str, Any]:
        status = self.check_available()
        if not status.available:
            raise RuntimeError(
                f"Chai-1 (`chai_lab`) is not installed locally ({status.install_hint}). "
                "Use `export_remote_bundle()` to run on a Linux/CUDA GPU node."
            )
        raise RuntimeError(
            "Chai-1 local GPU inference should be launched via the generated GPU worker script or `export_remote_bundle()`."
        )

    def export_remote_bundle(
        self,
        *,
        output_dir: str | Path,
        receptor_path: str | Path | None = None,
        protein_sequences: list[dict[str, str]] | None = None,
        ligands: list[dict[str, str]] | None = None,
        slurm_partition: str = "gpu",
        gpu_profile: str = "rtx4090",
    ) -> dict[str, Any]:
        prep = self.prepare_inputs(
            output_dir=Path(output_dir) / "_fasta_staging",
            receptor_path=receptor_path,
            protein_sequences=protein_sequences,
            ligands=ligands or [],
        )
        input_files = [Path(j["fasta_path"]) for j in prep["fasta_jobs"]]
        planned = plan_staged_input_names(input_files)
        cmd_lines = [
            f"chai-lab fold {shlex.quote(rel_staged)} {shlex.quote('outputs/' + j['ligand_id'])}"
            for (_, rel_staged), j in zip(planned, prep["fasta_jobs"], strict=True)
        ]
        backend = ComputeBackend(mode="remote_bundle", slurm_partition=slurm_partition, gpus=1, gpu_profile=gpu_profile)  # type: ignore[arg-type]
        bundle = backend.build_remote_bundle(
            out_dir=Path(output_dir),
            engine_name="chai1",
            job_name="figdock_chai1",
            input_files=input_files,
            command_lines=cmd_lines,
            metadata={"fasta_count": len(input_files)},
        )
        bundle["fasta_jobs"] = prep["fasta_jobs"]
        return bundle

    def parse_outputs(self, output_dir: Path, **kwargs: Any) -> list[PoseResult]:
        safe_dir = validate_safe_path(output_dir, must_exist=True, allow_dir=True)
        extract_dir_arg = kwargs.get("extract_dir")
        extract_dir = validate_safe_path(extract_dir_arg, allow_dir=True) if extract_dir_arg else None
        if extract_dir is not None:
            extract_dir.mkdir(parents=True, exist_ok=True)
        poses: list[PoseResult] = []
        for cif_path in sorted(safe_dir.rglob("pred.model_idx_*.cif")):
            stem = cif_path.stem
            parent = cif_path.parent
            m = re.search(r"model_idx_(\d+)", stem)
            rank = int(m.group(1)) + 1 if m else 1
            lid = sanitize_identifier(parent.name, fallback=stem)

            agg: float | None = None
            iptm: float | None = None
            score_stem = stem.replace("pred.", "scores.")
            j_path = parent / f"{score_stem}.json"
            n_path = parent / f"{score_stem}.npz"
            if j_path.exists():
                cdata = json.loads(j_path.read_text(encoding="utf-8"))
                agg = float(cdata["aggregate_score"]) if cdata.get("aggregate_score") is not None else None
                iptm = float(cdata["iptm"]) if cdata.get("iptm") is not None else None
            elif n_path.exists():
                with np.load(n_path) as npz:
                    if "aggregate_score" in npz:
                        agg = float(np.asarray(npz["aggregate_score"]).flat[0])
                    if "iptm" in npz:
                        iptm = float(np.asarray(npz["iptm"]).flat[0])

            sdf_out = (extract_dir / f"{lid}_{stem}_ligand.sdf") if extract_dir is not None else (parent / f"{stem}_ligand.sdf")
            extracted = _extract_ligand_sdf_from_cif(cif_path, sdf_out)
            poses.append(
                PoseResult(
                    ligand_id=lid,
                    parent_id=infer_parent_id(lid, sdf_path=extracted),
                    engine="chai1",
                    pose_rank=rank,
                    sdf_path=str(extracted) if extracted else "",
                    complex_cif_path=str(cif_path),
                    chai1_aggregate_score=agg,
                    chai1_iptm=iptm,
                )
            )
        return poses
