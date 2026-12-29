"""Unified FigDockEngine service facade shared by Local Web UI, Typer CLI, and MCP Server.

Maintains isolated per-session state (receptor prep, ligand prep, pocket box, latest ranked poses)
backed by a persistent SQLite JobStore and workspace directory.
"""

from __future__ import annotations

import math
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any, Literal

from figdock._version import __version__
from figdock.compat import safe_read_sdf
from figdock.engines.boltz2_engine import Boltz2Engine
from figdock.engines.chai1_engine import Chai1Engine
from figdock.engines.gnina_ext_cli import GninaExternalCliEngine
from figdock.engines.unidock_engine import UniDockEngine
from figdock.engines.vina_engine import VinaEngine
from figdock.jobs.compute_backend import (
    GPU_PROFILES,
    _sha256_file,
    _strict_child_path,
    detect_compute_capabilities,
    verify_and_collect_remote_bundle,
)
from figdock.jobs.store import JobStore
from figdock.science.assay_calibration import calibrate_dry_wet_sar
from figdock.science.figmol_handoff import export_figmol_triage_bundle
from figdock.science.ligand_prep import prepare_ligands
from figdock.science.openfe_bridge import check_openfe_ecosystem, export_openfe_project, import_openfe_gather
from figdock.science.pocket_box import box_from_reference_ligand, box_from_residues, detect_pockets_blind
from figdock.science.receptor_prep import prepare_receptor
from figdock.science.validation_rank import check_openmm_relaxation_available, validate_and_rank_poses
from figdock.security import is_offline_mode, sanitize_identifier, validate_safe_path

PKG_BENCHMARK_DIR = Path(__file__).resolve().parent / "benchmarks"
REPO_BENCHMARK_DIR = Path(__file__).resolve().parents[2] / "benchmarks"


def _locate_benchmark_file(filename: str) -> Path | None:
    for base in (PKG_BENCHMARK_DIR, REPO_BENCHMARK_DIR):
        cand = base / filename
        if cand.exists():
            return cand
    return None

BENCHMARK_CATALOG: dict[str, dict[str, str]] = {
    "3HTB": {
        "name": "3HTB — T4 Lysozyme L99A + 2-propylphenol (JZ4)",
        "file": "3HTB.cif",
        "native_ligand": "JZ4",
        "sample_smiles": (
            "CCCc1ccccc1O JZ4_native\n"
            "CCCCc1ccccc1O JZ4_butyl\n"
            "CCCc1ccc(F)cc1O JZ4_4F\n"
            "CCCc1ccc(C[NH3+])cc1O JZ4_charged_amine\n"
        ),
    },
    "1M17": {
        "name": "1M17 — EGFR Kinase + Erlotinib (AQ4)",
        "file": "1M17.cif",
        "native_ligand": "AQ4",
        "sample_smiles": (
            "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC Erlotinib_AQ4\n"
            "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1 Gefitinib_analog\n"
            "C=CC(=O)Nc1cccc(Oc2ccccc2)c1 Covalent_Acrylamide\n"
        ),
    },
    "1A3N": {
        "name": "1A3N — Hemoglobin Tetramer + 4x Heme (HEM/FE metal protection)",
        "file": "1A3N.cif",
        "native_ligand": "HEM",
        "sample_smiles": "CCCc1ccccc1O probe_phenol\n",
    },
    "1A4G": {
        "name": "1A4G — Influenza Neuraminidase + Zanamivir (ZMR) + Catalytic CA",
        "file": "1A4G.cif",
        "native_ligand": "ZMR",
        "sample_smiles": "CC(=O)N[C@@H]1[C@@H](NC(=N)N)C=C(C(=O)O)O[C@H]1[C@H](O)[C@H](O)CO Zanamivir_ZMR\n",
    },
    "1AZM": {
        "name": "1AZM — Carbonic Anhydrase II + Acetazolamide (AZM) + Catalytic Zn2+",
        "file": "1AZM.cif",
        "native_ligand": "AZM",
        "sample_smiles": (
            "CC(=O)Nc1nnc(S(N)(=O)=O)s1 Acetazolamide_AZM\n"
            "NS(=O)(=O)c1ccc(C(=O)O)cc1 Benzenesulfonamide_acid\n"
        ),
    },
    "1HVR": {
        "name": "1HVR — HIV-1 Protease Homodimer + Cyclic Urea (XK2)",
        "file": "1HVR.cif",
        "native_ligand": "XK2",
        "sample_smiles": (
            "O=C1N(Cc2ccc3ccccc3c2)[C@H](Cc2ccccc2)[C@H](O)[C@@H](O)[C@@H](Cc2ccccc2)N1Cc1ccc2ccccc2c1 XK2_cyclic_urea\n"
            "O=C1CCCCCCCCCCCCO1 Macrocycle_14\n"
        ),
    },
}


class FigDockEngine:
    """Session-isolated CADD docking & affinity funnel controller."""

    def __init__(self, work_dir: Path | None = None, job_store: JobStore | None = None) -> None:
        self._lock = threading.RLock()
        if work_dir is None:
            base = Path(tempfile.mkdtemp(prefix="figdock_ws_"))
            self._owns_workdir = True
        else:
            base = validate_safe_path(work_dir, allow_dir=True)
            base.mkdir(parents=True, exist_ok=True)
            self._owns_workdir = False
        self.work_dir = base
        self.job_store = job_store or JobStore(db_path=self.work_dir / "jobs.sqlite", max_workers=2)

        self.vina = VinaEngine()
        self.unidock = UniDockEngine()
        self.boltz2 = Boltz2Engine()
        self.chai1 = Chai1Engine()
        self.gnina = GninaExternalCliEngine()

        # Session state
        self.receptor_state: dict[str, Any] | None = None
        self.ligand_state: dict[str, Any] | None = None
        self.pocket_box: dict[str, Any] | None = None
        self.last_poses: list[dict[str, Any]] = []
        self.last_ranking: dict[str, Any] | None = None
        self.last_openfe: dict[str, Any] | None = None
        self.last_sar_calibration: dict[str, Any] | None = None

    def check_engines(self) -> dict[str, Any]:
        """Honestly report status of all engines, OpenMM relaxation, OpenFE, and compute hardware."""
        statuses = {
            "vina": self.vina.check_available().to_dict(),
            "unidock": self.unidock.check_available().to_dict(),
            "boltz2": self.boltz2.check_available().to_dict(),
            "chai1": self.chai1.check_available().to_dict(),
            "gnina_ext_cli": self.gnina.check_available().to_dict(),
        }
        return {
            "version": __version__,
            "offline_mode": is_offline_mode(),
            "compute": detect_compute_capabilities().to_dict(),
            "gpu_profiles": {k: {"label": v["label"], "vram_gb": v["vram_gb"], "notes": v["notes"]} for k, v in GPU_PROFILES.items()},
            "engines": statuses,
            "openmm_relaxation": check_openmm_relaxation_available(),
            "openfe": check_openfe_ecosystem(),
            "benchmarks": {
                k: {**v, "available_locally": _locate_benchmark_file(v["file"]) is not None}
                for k, v in BENCHMARK_CATALOG.items()
            },
        }

    def resolve_benchmark_path(self, benchmark_id: str) -> Path:
        key = benchmark_id.strip().upper()
        meta = BENCHMARK_CATALOG.get(key)
        if not meta:
            raise ValueError(f"Unknown benchmark `{benchmark_id}`; available: {sorted(BENCHMARK_CATALOG.keys())}")
        path = _locate_benchmark_file(meta["file"])
        if path is None:
            raise FileNotFoundError(f"Benchmark file missing: {meta['file']}")
        return path

    def _resolve_jail_path(self, raw: str | Path, *, allow_dir: bool = False, must_exist: bool = False, enforce_jail: bool = False) -> Path:
        raw_p = Path(raw)
        if enforce_jail and not raw_p.is_absolute():
            raw_p = self.work_dir / raw_p
        return validate_safe_path(
            raw_p,
            allow_dir=allow_dir,
            must_exist=must_exist,
            base_dir=self.work_dir if enforce_jail else None,
        )

    def run_prepare_receptor(
        self,
        *,
        receptor_input: str | Path | None = None,
        benchmark_id: str | None = None,
        uploaded_bytes: bytes | None = None,
        uploaded_filename: str | None = None,
        output_dir: str | Path | None = None,
        ph: float = 7.4,
        keep_chains: list[str] | None = None,
        keep_metals: bool = True,
        keep_cofactors: bool = True,
        keep_bridge_waters: bool = False,
        protonation_method: Literal["auto", "pdb2pqr", "hydride", "reduce"] = "auto",
        protonation_overrides: dict[str, str] | None = None,
        flex_residues: list[str] | None = None,
        enforce_jail: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            out_dir = (
                self._resolve_jail_path(output_dir, allow_dir=True, enforce_jail=enforce_jail)
                if output_dir
                else (self.work_dir / "receptor_prep")
            )
            src: str | Path
            if benchmark_id:
                src = self.resolve_benchmark_path(benchmark_id)
            elif uploaded_bytes is not None:
                fname = sanitize_identifier(Path(uploaded_filename or "receptor.cif").stem, fallback="receptor")
                ext = Path(uploaded_filename or "receptor.cif").suffix.lower()
                if ext not in (".cif", ".mmcif", ".pdb"):
                    raise ValueError(f"Unsupported uploaded receptor extension `{ext}`; expected .cif, .mmcif, or .pdb.")
                up_dir = self.work_dir / "uploads"
                up_dir.mkdir(parents=True, exist_ok=True)
                up_path = up_dir / f"{fname}{ext}"
                up_path.write_bytes(uploaded_bytes)
                src = up_path
            elif receptor_input is not None:
                raw_s = str(receptor_input).strip()
                # Allow 4-char RCSB PDB IDs (blocked by ensure_online under --offline), otherwise apply workspace jail!
                if len(raw_s) == 4 and raw_s[0].isdigit() and raw_s.isalnum() and not Path(raw_s).exists():
                    src = raw_s
                else:
                    src = self._resolve_jail_path(receptor_input, must_exist=True, enforce_jail=enforce_jail)
            else:
                raise ValueError("Provide `receptor_input`, `benchmark_id`, or an uploaded file.")

            res = prepare_receptor(
                receptor_input=src,
                output_dir=out_dir,
                ph=ph,
                keep_chains=keep_chains,
                keep_metals=keep_metals,
                keep_cofactors=keep_cofactors,
                keep_bridge_waters=keep_bridge_waters,
                protonation_method=protonation_method,
                protonation_overrides=protonation_overrides,
                flex_residues=flex_residues,
            )
            self.receptor_state = res
            self.last_poses = []
            self.last_ranking = None
            # Auto-initialize pocket box from primary extracted native ligand if available!
            if res["extracted_ligands"]:
                prim = max(res["extracted_ligands"], key=lambda x: x["heavy_atom_count"])
                ref_p = prim.get("sdf_path") or prim.get("pdb_path")
                if ref_p:
                    try:
                        b = box_from_reference_ligand(res["outputs"]["receptor_clean_cif"], ref_p, padding_a=4.0)
                        self.pocket_box = b.to_dict()
                    except Exception as exc:
                        res.setdefault("warnings", []).append(f"Auto reference-ligand pocket box skipped: {exc}")
            return {**res, "auto_pocket_box": self.pocket_box}

    def run_prepare_ligands(
        self,
        *,
        smiles_text: str | None = None,
        input_path: str | Path | None = None,
        ligands: list[dict[str, str]] | None = None,
        output_dir: str | Path | None = None,
        ph: float = 7.4,
        ph_window: float = 0.5,
        enumerate_protonation: bool = True,
        enumerate_tautomers: bool = True,
        max_tautomers: int = 4,
        enumerate_stereoisomers: bool = True,
        max_stereoisomers: int = 8,
        flexible_macrocycles: bool = True,
        min_flexible_ring_size: int = 7,
        num_conformers: int = 1,
        high_flex_mode: bool = False,
        exclude_pains: bool = False,
        exclude_brenk: bool = False,
        exclude_covalent_warheads: bool = False,
        seed: int = 2026,
        enforce_jail: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            out_dir = (
                self._resolve_jail_path(output_dir, allow_dir=True, enforce_jail=enforce_jail)
                if output_dir
                else (self.work_dir / "ligand_prep")
            )
            inp_p = (
                self._resolve_jail_path(input_path, must_exist=True, enforce_jail=enforce_jail)
                if input_path is not None
                else None
            )
            res = prepare_ligands(
                output_dir=out_dir,
                smiles_text=smiles_text,
                input_path=inp_p,
                ligands=ligands,
                ph=ph,
                ph_window=ph_window,
                enumerate_protonation=enumerate_protonation,
                enumerate_tautomers=enumerate_tautomers,
                max_tautomers=max_tautomers,
                enumerate_stereoisomers=enumerate_stereoisomers,
                max_stereoisomers=max_stereoisomers,
                flexible_macrocycles=flexible_macrocycles,
                min_flexible_ring_size=min_flexible_ring_size,
                num_conformers=num_conformers,
                high_flex_mode=high_flex_mode,
                exclude_pains=exclude_pains,
                exclude_brenk=exclude_brenk,
                exclude_covalent_warheads=exclude_covalent_warheads,
                seed=seed,
            )
            self.ligand_state = res
            self.last_poses = []
            self.last_ranking = None
            return res

    def define_pocket(
        self,
        *,
        mode: Literal["reference_ligand", "residue_selection", "manual", "blind"] = "reference_ligand",
        receptor_path: str | Path | None = None,
        ligand_path: str | Path | None = None,
        residue_selectors: str | list[str] | None = None,
        center: list[float] | None = None,
        size: list[float] | None = None,
        padding_a: float = 4.0,
        min_size_a: float = 18.0,
        top_k: int = 5,
    ) -> dict[str, Any]:
        with self._lock:
            rec_p = receptor_path or (self.receptor_state["outputs"]["receptor_clean_cif"] if self.receptor_state else None)
            if rec_p is None:
                raise ValueError("Prepare or specify a receptor before defining a pocket box.")

            if mode == "manual":
                if not center or not size or len(center) != 3 or len(size) != 3:
                    raise ValueError("Manual pocket box requires 3-float `center` and `size`.")
                c_vals = [float(x) for x in center]
                s_vals = [float(x) for x in size]
                if not all(math.isfinite(v) for v in (*c_vals, *s_vals)):
                    raise ValueError("Manual pocket box coordinates and sizes must be finite numbers (no NaN/Inf).")
                if any(s <= 0.0 or s > 80.0 for s in s_vals):
                    raise ValueError("Manual pocket box sizes must be strictly > 0 A and <= 80 A.")
                box_dict = {
                    "center": [round(x, 3) for x in c_vals],
                    "size": [round(x, 3) for x in s_vals],
                    "volume_a3": round(float(s_vals[0] * s_vals[1] * s_vals[2]), 1),
                    "method": "manual",
                    "backend": "user_defined",
                    "pocket_residues": [],
                    "warnings": ["Box size > 30 A"] if max(s_vals) > 30.0 else [],
                }
                self.pocket_box = box_dict
                return box_dict

            if mode == "reference_ligand":
                lig_p = ligand_path
                if lig_p is None and self.receptor_state and self.receptor_state["extracted_ligands"]:
                    prim = max(self.receptor_state["extracted_ligands"], key=lambda x: x["heavy_atom_count"])
                    lig_p = prim.get("sdf_path") or prim.get("pdb_path")
                if lig_p is None:
                    raise ValueError("No reference ligand available; use `residue_selection`, `blind`, or `manual` mode.")
                box = box_from_reference_ligand(rec_p, lig_p, padding_a=padding_a, min_size_a=min_size_a).to_dict()
                self.pocket_box = box
                return box

            if mode == "residue_selection":
                if not residue_selectors:
                    raise ValueError("`residue_selectors` is required for residue_selection mode.")
                box = box_from_residues(rec_p, residue_selectors, padding_a=padding_a, min_size_a=min_size_a).to_dict()
                self.pocket_box = box
                return box

            if mode == "blind":
                blind = detect_pockets_blind(rec_p, top_k=top_k, padding_a=padding_a, min_size_a=min_size_a)
                if blind["pockets"]:
                    self.pocket_box = blind["pockets"][0]
                return blind

            raise ValueError(f"Unsupported pocket mode `{mode}`.")

    def submit_docking_job(
        self,
        *,
        engine: Literal["auto", "vina", "unidock", "boltz2", "chai1", "gnina_ext_cli"] = "vina",
        backend_mode: Literal["auto", "local", "remote_bundle"] = "auto",
        scoring: Literal["vina", "vinardo"] = "vina",
        exhaustiveness: int = 8,
        num_modes: int = 9,
        num_starts: int = 1,
        seed: int = 2026,
        slurm_partition: str = "gpu",
        gpu_profile: Literal["cpu", "rtx3080", "rtx4090", "a100", "auto"] = "rtx4090",
        output_dir: str | Path | None = None,
        run_sync: bool = False,
    ) -> dict[str, Any]:
        """Submit a docking/co-folding job to the SQLite persistent queue (or execute synchronously for CLI/tests)."""
        if self.receptor_state is None:
            raise ValueError("Prepare a receptor first before launching docking.")
        if self.ligand_state is None or not self.ligand_state.get("variants"):
            raise ValueError("Prepare at least one ligand before launching docking.")

        rec_out = self.receptor_state["outputs"]
        variants = self.ligand_state["variants"]

        if engine == "auto":
            engine = "vina" if self.vina.check_available().available else "boltz2"

        out_base = Path(output_dir) if output_dir else (self.work_dir / f"run_{engine}_{seed}")

        eng_map = {
            "vina": self.vina,
            "unidock": self.unidock,
            "boltz2": self.boltz2,
            "chai1": self.chai1,
            "gnina_ext_cli": self.gnina,
        }
        adapter = eng_map.get(engine)
        if adapter is None:
            raise ValueError(f"Unsupported engine `{engine}`.")
        status = adapter.check_available()

        resolved_mode = backend_mode
        if resolved_mode == "auto":
            resolved_mode = "local" if (status.available and status.supports_local) else "remote_bundle"
        if resolved_mode == "local" and (not status.available or not status.supports_local):
            raise RuntimeError(
                f"Engine `{engine}` is not runnable locally (`available: {status.available}`, `supports_local: {status.supports_local}`). "
                f"{status.install_hint} Switch `backend_mode` to `remote_bundle` to export an HPC/Slurm job package."
            )

        if engine in ("vina", "unidock", "gnina_ext_cli") and self.pocket_box is None:
            raise ValueError(f"Engine `{engine}` requires a defined docking pocket box first.")

        box = self.pocket_box or {"center": [0.0, 0.0, 0.0], "size": [20.0, 20.0, 20.0]}
        params_summary = {
            "engine": engine,
            "resolved_mode": resolved_mode,
            "scoring": scoring,
            "exhaustiveness": exhaustiveness,
            "num_modes": num_modes,
            "num_starts": num_starts,
            "seed": seed,
            "gpu_profile": gpu_profile,
            "ligand_count": len(variants),
            "box_center": box["center"],
            "box_size": box["size"],
        }

        def _attach_rel_bundle(res: dict[str, Any]) -> dict[str, Any]:
            bdir = res.get("bundle_dir")
            if bdir:
                try:
                    res["bundle_rel_dir"] = Path(str(bdir)).resolve().relative_to(self.work_dir.resolve()).as_posix()
                except Exception:
                    res["bundle_rel_dir"] = str(bdir)
            return res

        def _execute(job_id: str, report_progress: Any, is_canceled: Any) -> dict[str, Any]:
            job_dir = out_base / job_id
            if engine == "vina":
                lig_pdbqts = [
                    {"ligand_id": v["variant_id"], "parent_id": v["parent_id"], "pdbqt_path": v["pdbqt_path"]}
                    for v in variants
                    if v.get("pdbqt_path")
                ]
                if resolved_mode == "remote_bundle":
                    return _attach_rel_bundle(
                        self.vina.export_remote_bundle(
                            receptor_pdbqt=rec_out["receptor_rigid_pdbqt"],
                            flex_pdbqt=rec_out.get("receptor_flex_pdbqt"),
                            ligand_pdbqts=lig_pdbqts,
                            box_center=box["center"],
                            box_size=box["size"],
                            output_dir=job_dir,
                            scoring=scoring,
                            exhaustiveness=exhaustiveness,
                            num_modes=num_modes,
                            num_starts=num_starts,
                            seed=seed,
                            slurm_partition=slurm_partition,
                        )
                    )
                res = self.vina.run_local(
                    receptor_pdbqt=rec_out["receptor_rigid_pdbqt"],
                    flex_pdbqt=rec_out.get("receptor_flex_pdbqt"),
                    ligand_pdbqts=lig_pdbqts,
                    box_center=box["center"],
                    box_size=box["size"],
                    output_dir=job_dir,
                    scoring=scoring,
                    exhaustiveness=exhaustiveness,
                    num_modes=num_modes,
                    num_starts=num_starts,
                    seed=seed,
                    progress_cb=report_progress,
                    cancel_check=is_canceled,
                )
                with self._lock:
                    self.last_poses = res["poses"]
                    self.last_ranking = None
                return res

            if engine == "boltz2":
                pocket_residues = box.get("pocket_residues") or None
                if resolved_mode == "remote_bundle":
                    return _attach_rel_bundle(
                        self.boltz2.export_remote_bundle(
                            output_dir=job_dir,
                            receptor_path=rec_out["receptor_clean_cif"],
                            ligands=variants,
                            pocket_residues=pocket_residues,
                            predict_affinity=True,
                            slurm_partition=slurm_partition,
                            gpu_profile=gpu_profile,
                        )
                    )
                res = self.boltz2.run_local(
                    output_dir=job_dir,
                    receptor_path=rec_out["receptor_clean_cif"],
                    ligands=variants,
                    pocket_residues=pocket_residues,
                    predict_affinity=True,
                    cancel_check=is_canceled,
                )
                with self._lock:
                    self.last_poses = res["poses"]
                    self.last_ranking = None
                return res

            if engine == "unidock":
                lig_files = [v["pdbqt_path"] or v["sdf_path"] for v in variants]
                if resolved_mode == "remote_bundle":
                    return _attach_rel_bundle(
                        self.unidock.export_remote_bundle(
                            receptor_pdbqt=rec_out["receptor_rigid_pdbqt"],
                            ligand_files=lig_files,
                            box_center=box["center"],
                            box_size=box["size"],
                            output_dir=job_dir,
                            scoring=scoring,
                            num_modes=num_modes,
                            seed=seed,
                            slurm_partition=slurm_partition,
                            gpu_profile=gpu_profile,
                        )
                    )
                res = self.unidock.run_local(
                    receptor_pdbqt=rec_out["receptor_rigid_pdbqt"],
                    ligand_files=lig_files,
                    box_center=box["center"],
                    box_size=box["size"],
                    output_dir=job_dir,
                    scoring=scoring,
                    num_modes=num_modes,
                    seed=seed,
                    cancel_check=is_canceled,
                )
                with self._lock:
                    self.last_poses = res["poses"]
                    self.last_ranking = None
                return res

            if engine == "chai1":
                return _attach_rel_bundle(
                    self.chai1.export_remote_bundle(
                        output_dir=job_dir,
                        receptor_path=rec_out["receptor_clean_cif"],
                        ligands=variants,
                        slurm_partition=slurm_partition,
                        gpu_profile=gpu_profile,
                    )
                )

            if engine == "gnina_ext_cli":
                combined_sdf = (self.ligand_state or {}).get("combined_sdf") or variants[0]["sdf_path"]
                if resolved_mode == "remote_bundle":
                    return _attach_rel_bundle(
                        self.gnina.export_remote_bundle(
                            receptor_path=rec_out["receptor_clean_pdb"],
                            ligand_sdf=combined_sdf,
                            box_center=box["center"],
                            box_size=box["size"],
                            output_dir=job_dir,
                            exhaustiveness=exhaustiveness,
                            num_modes=num_modes,
                            seed=seed,
                            slurm_partition=slurm_partition,
                            gpu_profile=gpu_profile,
                        )
                    )
                res = self.gnina.run_local(
                    receptor_path=rec_out["receptor_clean_pdb"],
                    ligand_sdf=combined_sdf,
                    box_center=box["center"],
                    box_size=box["size"],
                    output_dir=job_dir,
                    exhaustiveness=exhaustiveness,
                    num_modes=num_modes,
                    seed=seed,
                    cancel_check=is_canceled,
                )
                with self._lock:
                    self.last_poses = res["poses"]
                    self.last_ranking = None
                return res

            raise ValueError(f"Unhandled engine `{engine}`.")

        if run_sync:
            rec = self.job_store.create_job(
                job_type=f"dock_{engine}",
                engine_name=engine,
                engine_version=status.version or "remote",
                backend_mode=resolved_mode,
                params=params_summary,
                output_dir=str(out_base),
                status="running",
            )
            try:
                result = _execute(rec.job_id, lambda pct, msg="": self.job_store.update_job(rec.job_id, progress=pct, append_log=msg), lambda: False)
                final_status: Literal["done", "exported_remote"] = "exported_remote" if result.get("mode") == "remote_bundle" else "done"
                updated = self.job_store.update_job(rec.job_id, status=final_status, progress=100.0, result=result)
                return updated.to_dict() if updated else rec.to_dict()
            except Exception as exc:
                self.job_store.update_job(rec.job_id, status="failed", error_message=str(exc))
                raise

        rec = self.job_store.submit_async(
            job_type=f"dock_{engine}",
            engine_name=engine,
            engine_version=status.version or "remote",
            backend_mode=resolved_mode,
            params=params_summary,
            output_dir=str(out_base),
            fn=_execute,
        )
        return rec.to_dict()

    def run_validate_and_rank(
        self,
        *,
        poses: list[dict[str, Any]] | None = None,
        receptor_path: str | Path | None = None,
        ref_ligand_sdf: str | Path | None = None,
        hard_pb_gate: bool = True,
        max_poses_to_bust: int = 30,
    ) -> dict[str, Any]:
        with self._lock:
            target_poses = poses if poses is not None else self.last_poses
            if not target_poses:
                raise ValueError("No poses available to validate; run a docking job or pass `poses`.")
            rec_p = receptor_path or (self.receptor_state["outputs"]["receptor_clean_pdb"] if self.receptor_state else None)
            if rec_p is None:
                raise ValueError("Receptor path is required for PoseBusters validation.")

            ref_p = ref_ligand_sdf
            if ref_p is None and self.receptor_state and self.receptor_state["extracted_ligands"]:
                prim = max(self.receptor_state["extracted_ligands"], key=lambda x: x["heavy_atom_count"])
                ref_p = prim.get("sdf_path") or prim.get("pdb_path")

            # Round-robin across parent_ids by pose_rank so ligand #1 with many tautomers never starves other ligands!
            by_parent: dict[str, list[dict[str, Any]]] = {}
            for p in target_poses:
                pid = str(p.get("parent_id") or p.get("ligand_id") or "lig")
                by_parent.setdefault(pid, []).append(p)
            for grp in by_parent.values():
                grp.sort(key=lambda x: (int(x.get("pose_rank") or 999), float(x["vina_kcal_mol"]) if x.get("vina_kcal_mol") is not None else 999.0))
            balanced: list[dict[str, Any]] = []
            cap = max(1, int(max_poses_to_bust))
            depth = 0
            while len(balanced) < cap:
                added = False
                for grp in by_parent.values():
                    if depth < len(grp):
                        balanced.append(grp[depth])
                        added = True
                        if len(balanced) >= cap:
                            break
                if not added:
                    break
                depth += 1

            res = validate_and_rank_poses(
                poses=balanced,
                receptor_path=rec_p,
                ref_ligand_sdf=ref_p,
                hard_pb_gate=hard_pb_gate,
            )
            self.last_ranking = res
            return res

    def run_openfe_export(
        self,
        *,
        output_dir: str | Path | None = None,
        topology: Literal["mst", "star", "mst_cycle_closure"] = "mst",
        hub_ligand_id: str | None = None,
        ligands: list[dict[str, str]] | None = None,
        slurm_partition: str = "gpu",
        allow_solvent_only: bool = False,
        partition_by_charge: bool = False,
        enforce_jail: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            out_dir = (
                self._resolve_jail_path(output_dir, allow_dir=True, enforce_jail=enforce_jail)
                if output_dir
                else (self.work_dir / "openfe_export")
            )
            rec_p = self.receptor_state["outputs"]["receptor_clean_pdb"] if self.receptor_state else None
            sdf_paths: list[str | Path] | None = None
            lig_list = ligands
            if lig_list is None:
                if self.last_ranking and self.last_ranking.get("ranked_poses"):
                    seen_parents: set[str] = set()
                    sdf_paths = []
                    for r in self.last_ranking["ranked_poses"]:
                        pid = str(r.get("parent_id") or r.get("ligand_id"))
                        if pid in seen_parents or not r.get("sdf_path"):
                            continue
                        seen_parents.add(pid)
                        sdf_paths.append(r["sdf_path"])
                if (not sdf_paths or len(sdf_paths) < 2) and self.ligand_state and self.ligand_state.get("variants"):
                    # Fall back to one representative prepared variant per distinct parent_id
                    seen_p: set[str] = set()
                    lig_list = []
                    for v in self.ligand_state["variants"]:
                        pid = str(v.get("parent_id") or v.get("variant_id"))
                        if pid not in seen_p:
                            seen_p.add(pid)
                            lig_list.append(v)

            res = export_openfe_project(
                output_dir=out_dir,
                receptor_path=rec_p,
                ligand_sdf_paths=sdf_paths if (sdf_paths and len(sdf_paths) >= 2) else None,
                ligands=lig_list if not (sdf_paths and len(sdf_paths) >= 2) else None,
                topology=topology,
                hub_ligand_id=hub_ligand_id,
                slurm_partition=slurm_partition,
                allow_solvent_only=allow_solvent_only,
                partition_by_charge=partition_by_charge,
            )
            self.last_openfe = res
            return res

    def run_sar_calibration(
        self,
        *,
        assay_text: str | None = None,
        assay_path: str | Path | None = None,
        assay_payload: dict[str, Any] | None = None,
        modality: Literal["auto", "kd", "ki", "xc50"] = "auto",
        score_metric: Literal["vina_kcal_mol", "vinardo_kcal_mol", "boltz2_affinity_pred"] = "vina_kcal_mol",
        active_threshold_nm: float | None = None,
        active_kd_nm: float | None = None,
        active_ki_nm: float | None = None,
        active_xc50_nm: float | None = None,
        respect_qc_gates: bool = True,
        allow_embedded_fallback: bool | None = False,
        output_dir: str | Path | None = None,
        enforce_jail: bool = False,
    ) -> dict[str, Any]:
        """Calibrate FigDock ranked/docked poses against read-only AssayLink wet-lab Kd/Ki/IC50 exports."""
        with self._lock:
            safe_assay_p = (
                self._resolve_jail_path(assay_path, must_exist=True, enforce_jail=enforce_jail)
                if assay_path is not None
                else None
            )
            out_dir = (
                self._resolve_jail_path(output_dir, allow_dir=True, enforce_jail=enforce_jail)
                if output_dir
                else (self.work_dir / "sar_calibration")
            )
            poses = (self.last_ranking or {}).get("ranked_poses") or self.last_poses
            res = calibrate_dry_wet_sar(
                ranked_poses=poses,
                assay_text=assay_text,
                assay_path=safe_assay_p,
                assay_payload=assay_payload,
                modality=modality,
                score_metric=score_metric,
                active_threshold_nm=active_threshold_nm,
                active_kd_nm=active_kd_nm,
                active_ki_nm=active_ki_nm,
                active_xc50_nm=active_xc50_nm,
                respect_qc_gates=respect_qc_gates,
                allow_embedded_fallback=allow_embedded_fallback,
                output_dir=out_dir,
            )
            self.last_sar_calibration = res
            return res

    def verify_remote_bundle(
        self,
        bundle_dir: str | Path,
        *,
        require_output_seal: bool = False,
        enforce_jail: bool = False,
    ) -> dict[str, Any]:
        safe_dir = self._resolve_jail_path(bundle_dir, allow_dir=True, must_exist=True, enforce_jail=enforce_jail)
        return verify_and_collect_remote_bundle(safe_dir, require_output_seal=require_output_seal)

    def ingest_remote_bundle(
        self,
        bundle_dir: str | Path,
        *,
        require_output_seal: bool = True,
        merge_into_session: bool = True,
        enforce_jail: bool = False,
    ) -> dict[str, Any]:
        """Verify SHA-256 checksum integrity of a returned remote_bundle strictly read-only, stage ONLY verified
        files into a fresh private directory under `self.work_dir/ingested_bundles/` (NEVER writing inside the
        untrusted bundle!), re-verify post-copy to close TOCTOU, and merge poses into session."""
        with self._lock:
            safe_dir = self._resolve_jail_path(bundle_dir, allow_dir=True, must_exist=True, enforce_jail=enforce_jail)
            if safe_dir.is_symlink():
                raise PermissionError("Refusing to ingest a symlinked remote bundle directory.")
            # Strict session boundary (independent of FIGDOCK_ALLOWED_ROOTS!)
            if enforce_jail and not safe_dir.resolve().is_relative_to(self.work_dir.resolve()):
                raise PermissionError("Remote bundle path escapes session workspace.")
            verified = verify_and_collect_remote_bundle(safe_dir, require_output_seal=require_output_seal)
            if not verified["ok"]:
                reasons = [
                    *(f"input:{m['file']}({m['reason']})" for m in verified["input_mismatches"]),
                    *(f"output:{m['file']}({m['reason']})" for m in verified["output_mismatches"]),
                ]
                raise ValueError(
                    f"Remote bundle verification FAILED ({safe_dir.name}); refusing to ingest unsealed or tampered poses: "
                    + (", ".join(reasons) or "no valid output files")
                )

            eng_name = str(verified.get("engine") or "").strip().lower()
            outputs_dir = Path(verified["outputs_dir"])

            # Stage snapshot & parsed poses strictly inside our OWN trusted `self.work_dir/ingested_bundles/`
            # — NEVER create `_parsed_poses` or `_verified_snapshot` inside the untrusted bundle directory!
            ingested_root = _strict_child_path(self.work_dir, "ingested_bundles")
            ingested_root.mkdir(parents=True, exist_ok=True)
            stage_root = Path(tempfile.mkdtemp(prefix=f"{sanitize_identifier(safe_dir.name, fallback='bundle')}_", dir=ingested_root))
            snap_root = stage_root / "_verified_snapshot"
            extract_dir = stage_root / "_parsed_poses"
            snap_root.mkdir(parents=True, exist_ok=False)
            extract_dir.mkdir(parents=True, exist_ok=False)

            pre_hashes = {f["rel_path"]: f["sha256"] for f in verified["collected_files"]}
            outputs_rel = outputs_dir.relative_to(safe_dir).as_posix().rstrip("/")
            snap_outputs_dir = _strict_child_path(snap_root, outputs_rel)
            snap_outputs_dir.mkdir(parents=True, exist_ok=True)

            for rel_p, expected_h in pre_hashes.items():
                src_fp = _strict_child_path(safe_dir, rel_p)
                if src_fp.is_symlink() or not src_fp.is_file():
                    raise PermissionError(f"Refusing symlink or non-regular source file `{rel_p}` in remote bundle.")
                # Preserve FULL relative path under `snap_root` (zero basename flattening & explicit collision refusal!)
                dst_fp = _strict_child_path(snap_root, rel_p)
                if dst_fp.exists() or dst_fp.is_symlink():
                    raise ValueError(f"Snapshot path collision for `{rel_p}`.")
                dst_fp.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_fp, dst_fp)
                if _sha256_file(dst_fp) != expected_h:
                    raise ValueError(f"TOCTOU integrity violation: `{rel_p}` changed during snapshot copy.")

            # Verify no files were mutated or newly injected into `outputs/` concurrently during snapshot copy
            post_check = verify_and_collect_remote_bundle(safe_dir, require_output_seal=require_output_seal)
            post_hashes = {f["rel_path"]: f["sha256"] for f in post_check["collected_files"]}
            if not post_check["ok"] or post_hashes != pre_hashes:
                raise ValueError("TOCTOU integrity violation: bundle outputs changed concurrently during verification.")

            meta = verified.get("metadata") or {}
            adapter_map = {
                "vina": self.vina,
                "unidock": self.unidock,
                "boltz2": self.boltz2,
                "chai1": self.chai1,
                "gnina_ext_cli": self.gnina,
            }
            adapter = adapter_map.get(eng_name)
            if adapter is None:
                raise ValueError(f"Unsupported engine `{eng_name}` in bundle_manifest.json.")

            if eng_name == "boltz2":
                parsed_objs = self.boltz2.parse_outputs(
                    snap_outputs_dir,
                    ligand_chain=meta.get("ligand_chain"),
                    parent_map=meta.get("parent_map"),
                    smiles_map=meta.get("smiles_map"),
                    extract_dir=extract_dir,
                )
            elif eng_name == "vina":
                parsed_objs = self.vina.parse_outputs(
                    snap_outputs_dir,
                    scoring=str(meta.get("scoring") or "vina"),
                    num_starts=int(meta.get("num_starts") or 1),
                    num_modes=int(meta.get("num_modes") or 9),
                    parent_map=meta.get("parent_map"),
                    start_tag_map=meta.get("start_tag_map"),
                    extract_dir=extract_dir,
                )
            elif eng_name == "unidock":
                parsed_objs = self.unidock.parse_outputs(
                    snap_outputs_dir,
                    scoring=str(meta.get("scoring") or "vina"),
                    extract_dir=extract_dir,
                )
            elif eng_name == "chai1":
                parsed_objs = self.chai1.parse_outputs(snap_outputs_dir, extract_dir=extract_dir)
            elif eng_name == "gnina_ext_cli":
                parsed_objs = self.gnina.parse_outputs(snap_outputs_dir, extract_dir=extract_dir)
            else:
                parsed_objs = adapter.parse_outputs(snap_outputs_dir)

            ingested_dicts = [p.to_dict() for p in parsed_objs]
            if not ingested_dicts:
                raise ValueError(
                    f"Verified remote bundle `{safe_dir.name}` (engine={eng_name}) contained 0 parseable poses."
                )

            added_count = 0
            duplicate_skipped = 0
            conflicting_duplicates = 0
            if merge_into_session:
                existing_by_key = {
                    (str(p.get("engine")), str(p.get("ligand_id")), int(p.get("pose_rank") or 0)): p
                    for p in self.last_poses
                }
                score_fields = (
                    "vina_kcal_mol",
                    "vinardo_kcal_mol",
                    "boltz2_affinity_pred",
                    "boltz2_affinity_prob",
                    "chai1_aggregate_score",
                    "chai1_iptm",
                    "gnina_cnn_score",
                    "gnina_cnn_affinity",
                )
                for d in ingested_dicts:
                    k = (str(d.get("engine")), str(d.get("ligand_id")), int(d.get("pose_rank") or 0))
                    prev = existing_by_key.get(k)
                    if prev is None:
                        self.last_poses.append(d)
                        existing_by_key[k] = d
                        added_count += 1
                    else:
                        if all(prev.get(sf) == d.get(sf) for sf in score_fields):
                            duplicate_skipped += 1
                        else:
                            conflicting_duplicates += 1
                if added_count > 0:
                    self.last_ranking = None

            return {
                **verified,
                "ingested_pose_count": len(ingested_dicts),
                "added_pose_count": added_count if merge_into_session else len(ingested_dicts),
                "duplicate_skipped_count": duplicate_skipped,
                "conflicting_duplicate_count": conflicting_duplicates,
                "total_session_poses": len(self.last_poses),
                "extract_dir": str(extract_dir),
                "poses": ingested_dicts,
            }

    def run_import_openfe_gather(
        self,
        gather_path: str | Path,
        *,
        max_cycle_error_kcal: float = 1.0,
        enforce_jail: bool = False,
    ) -> dict[str, Any]:
        safe_p = self._resolve_jail_path(gather_path, must_exist=True, enforce_jail=enforce_jail)
        return import_openfe_gather(safe_p, max_cycle_error_kcal=max_cycle_error_kcal)

    def run_export_figmol_bundle(
        self,
        *,
        output_dir: str | Path | None = None,
        top_n: int = 20,
        enforce_jail: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            # Always validate workspace jail on output_dir FIRST so escape attempts fail with PermissionError (HTTP 403)!
            out_dir = (
                self._resolve_jail_path(output_dir, allow_dir=True, enforce_jail=enforce_jail)
                if output_dir
                else (self.work_dir / "figdock_triage_bundle")
            )
            if self.receptor_state is None:
                raise ValueError("No receptor prepared in this session.")
            ranked = (self.last_ranking or {}).get("ranked_poses") or self.last_poses
            if not ranked:
                raise ValueError("No docked or validated poses available to hand off to FigMOL Studio.")
            return export_figmol_triage_bundle(
                output_dir=out_dir,
                receptor_path=self.receptor_state["outputs"]["receptor_clean_cif"],
                ranked_poses=ranked,
                recipe_meta={
                    "ph": self.receptor_state.get("ph"),
                    "protonation": self.receptor_state.get("protonation_method_used"),
                    "pocket_box": self.pocket_box,
                    "engines": self.check_engines()["engines"],
                },
                top_n=top_n,
            )

    def get_preview_coordinates(self) -> dict[str, Any]:
        """Return lightweight CA backbone + pocket box + top pose coordinates for the interactive 3D canvas preview."""
        import gemmi

        if self.receptor_state is None:
            return {"has_receptor": False}
        cif_p = Path(self.receptor_state["outputs"]["receptor_clean_cif"])
        st = gemmi.read_structure(str(cif_p))
        ca_pts: list[list[float]] = []
        het_pts: list[dict[str, Any]] = []
        for chain in st[0]:
            for res in chain:
                info = gemmi.find_tabulated_residue(res.name)
                if info.is_amino_acid():
                    ca = res.find_atom("CA", "*")
                    if ca is not None:
                        ca_pts.append([round(float(ca.pos.x), 2), round(float(ca.pos.y), 2), round(float(ca.pos.z), 2)])
                elif not res.is_water():
                    for a in res:
                        if a.element.name not in ("H", "D"):
                            het_pts.append({"el": a.element.name, "res": res.name, "xyz": [round(float(a.pos.x), 2), round(float(a.pos.y), 2), round(float(a.pos.z), 2)]})

        pose_pts: list[dict[str, Any]] = []
        ranked = (self.last_ranking or {}).get("ranked_poses") or self.last_poses
        if ranked and ranked[0].get("sdf_path") and Path(ranked[0]["sdf_path"]).exists():
            mols = safe_read_sdf(ranked[0]["sdf_path"], remove_hs=True, sanitize=False)
            mol = next((m for m in mols if m is not None), None)
            if mol is not None and mol.GetNumConformers() > 0:
                conf = mol.GetConformer()
                for i in range(mol.GetNumAtoms()):
                    pos = conf.GetAtomPosition(i)
                    pose_pts.append({"el": mol.GetAtomWithIdx(i).GetSymbol(), "xyz": [round(float(pos.x), 2), round(float(pos.y), 2), round(float(pos.z), 2)]})

        return {
            "has_receptor": True,
            "pdb_name": self.receptor_state.get("pdb_name"),
            "ca_trace": ca_pts,
            "cofactors_metals": het_pts,
            "top_pose_atoms": pose_pts,
            "pocket_box": self.pocket_box,
        }

    def close(self) -> None:
        self.job_store.shutdown()
        if self._owns_workdir and self.work_dir.exists():
            shutil.rmtree(self.work_dir, ignore_errors=True)
