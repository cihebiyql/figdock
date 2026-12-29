"""Boltz-2 (MIT code + weights) AI full-atom co-folding & binding affinity engine adapter.

Features:
  - Extracts polymer chains WITH exact `(auth_seq, icode) -> 1-based seq_index` mapping, chain-break
    detection, AND preserved biological cofactors (`ccd` entries) so pocket constraints NEVER overflow
    or shift on PDB structures whose `auth_seq` starts > 1 (e.g. EGFR 1M17 `auth_seq 672..995`).
  - Validates `1 <= contact_idx <= len(sequence)` inside `validate_boltz2_yaml_schema()`.
  - Honestly probes local `boltz` CLI executable (`available=True` only when executable is runnable).
  - Supports local GPU execution (`shell=False`, active `cancel_check`) AND quoted Slurm GPU `remote_bundle`.
  - Parses genuine Boltz-2 `.cif`, `confidence_*.json`, and `affinity_*.json` outputs using verified `parent_id`.
"""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path
from typing import Any

import gemmi
import yaml
from rdkit import Chem
from rdkit.Chem import AllChem

from figdock.compat import safe_write_sdf
from figdock.engines.base import BaseDockingEngine, EngineStatus, PoseResult
from figdock.jobs.compute_backend import ComputeBackend, plan_staged_input_names
from figdock.science.receptor_prep import (
    PROTECTED_COFACTORS,
    PROTECTED_METALS,
    _build_rdkit_mol_from_gemmi_residue,
    _parse_cif_chem_comp_bonds,
)
from figdock.science.validation_rank import infer_parent_id
from figdock.security import resolve_executable, run_safe_subprocess, sanitize_identifier, validate_safe_path

_AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "HID": "H", "HIE": "H", "HIP": "H", "ASH": "D", "GLH": "E",
    "CYM": "C", "CYX": "C", "LYN": "K", "MSE": "M", "SEC": "U",
}


def extract_protein_sequences_from_structure(structure_path: Path) -> list[dict[str, Any]]:
    """Extract polymer chains with exact `(auth_seq, icode) -> 1-based seq_index` mapping, chain breaks & cofactors."""
    safe = validate_safe_path(structure_path, must_exist=True, allowed_suffixes={".cif", ".mmcif", ".pdb"})
    st = gemmi.read_structure(str(safe))
    if len(st) == 0:
        raise ValueError(f"Structure `{safe.name}` has no models.")

    chains_out: list[dict[str, Any]] = []
    standalone_cofactors: list[dict[str, str]] = []
    for chain in st[0]:
        letters: list[str] = []
        auth_to_seq: dict[tuple[int, str], int] = {}
        chain_breaks: list[dict[str, Any]] = []
        cofactors: list[dict[str, str]] = []
        prev_c_pos: gemmi.Position | None = None
        prev_auth: int | None = None

        for res in chain:
            if res.is_water():
                continue
            rname = res.name.upper()
            aa = _AA3_TO_1.get(rname)
            if aa:
                c_atom = res.find_atom("C", "*")
                n_atom = res.find_atom("N", "*")
                if prev_c_pos is not None and n_atom is not None:
                    dist = float(prev_c_pos.dist(n_atom.pos))
                    if dist > 1.85:
                        chain_breaks.append(
                            {
                                "chain": chain.name,
                                "after_auth_seq": prev_auth,
                                "before_auth_seq": int(res.seqid.num),
                                "cn_distance_a": round(dist, 2),
                            }
                        )
                letters.append(aa)
                seq_idx = len(letters)  # Strictly 1-based Boltz-2 sequence index!
                icode = (res.seqid.icode or "").strip()
                auth_to_seq[(int(res.seqid.num), icode)] = seq_idx
                prev_c_pos = c_atom.pos if c_atom is not None else None
                prev_auth = int(res.seqid.num)
            elif rname in PROTECTED_COFACTORS or rname in PROTECTED_METALS:
                cofactors.append({"source_chain": chain.name, "ccd": rname})

        if letters:
            chains_out.append(
                {
                    "chain_id": chain.name,
                    "sequence": "".join(letters),
                    "auth_to_seq_idx": auth_to_seq,
                    "chain_breaks": chain_breaks,
                    "cofactors": cofactors,
                }
            )
        elif cofactors:
            # Preserve cofactors/metals located in standalone non-polymer HETATM chains!
            standalone_cofactors.extend(cofactors)
    if not chains_out:
        raise ValueError(f"No protein chains found in `{safe.name}` for Boltz-2 YAML compilation.")
    if standalone_cofactors:
        chains_out[0]["cofactors"].extend(standalone_cofactors)
    return chains_out


def map_pocket_residues_to_boltz_contacts(
    chains: list[dict[str, Any]],
    pocket_residues: list[dict[str, Any]],
    *,
    max_contacts: int = 12,
) -> tuple[list[list[Any]], list[str]]:
    """Convert receptor `(chain, auth_seq, icode)` pocket residues to exact 1-based Boltz-2 `[chain_id, seq_idx]` contacts."""
    by_chain = {c["chain_id"]: c for c in chains}
    contacts: list[list[Any]] = []
    warnings: list[str] = []
    seen: set[tuple[str, int]] = set()

    for res in pocket_residues:
        if res.get("is_polymer") is False:
            continue
        ch = str(res.get("chain") or "")
        if ch not in by_chain:
            continue
        seq_map: dict[tuple[int, str], int] = by_chain[ch].get("auth_to_seq_idx") or {}
        auth_seq = int(res["auth_seq"])
        icode = str(res.get("icode") or "").strip()
        seq_idx = seq_map.get((auth_seq, icode))
        if seq_idx is None:
            warnings.append(f"Pocket residue {ch}:{auth_seq}{icode} could not be mapped to Boltz-2 polymer sequence index.")
            continue
        key = (ch, seq_idx)
        if key not in seen:
            seen.add(key)
            contacts.append([ch, seq_idx])
        if len(contacts) >= max_contacts:
            break
    return contacts, warnings


def validate_boltz2_yaml_schema(doc: dict[str, Any]) -> list[str]:
    """Validate generated Boltz-2 YAML schema AND verify every pocket contact index lies within `1..len(sequence)`."""
    errors: list[str] = []
    if doc.get("version") != 1:
        errors.append("Missing or invalid `version: 1`.")
    seqs = doc.get("sequences")
    if not isinstance(seqs, list) or not seqs:
        errors.append("`sequences` must be a non-empty list.")
        return errors

    protein_lens: dict[str, int] = {}
    ligand_ids: set[str] = set()
    seen_all_ids: set[str] = set()
    for entry in seqs:
        if not isinstance(entry, dict) or len(entry) != 1:
            errors.append(f"Invalid sequence entry: {entry}")
            continue
        kind, body = next(iter(entry.items()))
        if kind not in ("protein", "ligand", "dna", "rna"):
            errors.append(f"Unknown sequence entity `{kind}`.")
        cid = body.get("id")
        cids = [cid] if isinstance(cid, str) else [str(c) for c in (cid or [])]
        for c in cids:
            if c in seen_all_ids:
                errors.append(f"Duplicate chain ID `{c}` in Boltz-2 sequences.")
            seen_all_ids.add(c)
        if kind == "protein":
            seq_s = str(body.get("sequence") or "")
            if not seq_s:
                errors.append("Protein entity missing `sequence`.")
            for c in cids:
                protein_lens[c] = len(seq_s)
        elif kind == "ligand":
            if not (body.get("smiles") or body.get("ccd")):
                errors.append("Ligand entity must specify `smiles` or `ccd`.")
            for c in cids:
                ligand_ids.add(c)

    for con in doc.get("constraints") or []:
        if isinstance(con, dict) and "pocket" in con:
            pocket = con["pocket"]
            if pocket.get("binder") not in ligand_ids:
                errors.append(f"Pocket constraint binder `{pocket.get('binder')}` not found in ligands.")
            for ct in pocket.get("contacts") or []:
                if not isinstance(ct, list) or len(ct) != 2:
                    errors.append(f"Malformed pocket contact `{ct}`; expected [chain_id, 1-based seq_idx].")
                    continue
                c_chain, c_idx = str(ct[0]), ct[1]
                if c_chain not in protein_lens:
                    errors.append(f"Pocket contact chain `{c_chain}` not found in protein sequences.")
                elif not isinstance(c_idx, int) or c_idx < 1 or c_idx > protein_lens[c_chain]:
                    errors.append(
                        f"Pocket contact index `{c_chain}:{c_idx}` out of bounds for Boltz-2 1-based sequence length {protein_lens[c_chain]}."
                    )

    for prop in doc.get("properties") or []:
        if isinstance(prop, dict) and "affinity" in prop:
            binder = prop["affinity"].get("binder")
            if binder not in ligand_ids:
                errors.append(f"Affinity binder `{binder}` does not match any ligand chain id ({sorted(ligand_ids)}).")
    return errors


def _next_free_chain_id(used: set[str]) -> str:
    for ch in "LXYZMNOPQRSTUVWABCDEFGHIJK":
        if ch not in used:
            return ch
    idx = 1
    while f"L{idx}" in used:
        idx += 1
    return f"L{idx}"


def _extract_ligand_sdf_from_cif(
    cif_path: Path,
    out_sdf: Path,
    ligand_chain: str | None = None,
    template_smiles: str | None = None,
) -> Path | None:
    """Extract the largest organic non-polymer ligand from a Boltz-2 output mmCIF to 3D SDF with accurate bond orders & explicit Hs."""
    try:
        st = gemmi.read_structure(str(cif_path))
        if len(st) == 0:
            return None
        cif_bonds_map, cif_charges_map = _parse_cif_chem_comp_bonds(cif_path)
        best_res: tuple[int, str, gemmi.Residue] | None = None
        # Strict chain fidelity: when `ligand_chain` is explicitly declared, NEVER silently fall back to an arbitrary chain
        # (which could misidentify a large receptor cofactor such as HEM/FAD as the ligand!).
        for chain in st[0]:
            if ligand_chain and chain.name != ligand_chain:
                continue
            for res in chain:
                if res.is_water():
                    continue
                info = gemmi.find_tabulated_residue(res.name)
                if info.is_amino_acid() or info.is_nucleic_acid():
                    continue
                n_heavy = sum(1 for a in res if a.element.name not in ("H", "D"))
                if n_heavy >= 4 and (best_res is None or n_heavy > best_res[0]):
                    best_res = (n_heavy, chain.name, res)
        if best_res is None:
            return None
        _, ch_name, res = best_res
        lig_st = gemmi.Structure()
        lig_st.add_model(gemmi.Model("1"))
        c = gemmi.Chain(ch_name)
        c.add_residue(res.clone())
        lig_st[0].add_chain(c)
        rkey = res.name.strip().upper()
        has_cif_bonds = bool(cif_bonds_map.get(rkey))
        mol = _build_rdkit_mol_from_gemmi_residue(
            res,
            cif_bonds_map.get(rkey),
            cif_charges_map.get(rkey),
            lig_st.make_pdb_string(),
        )
        if mol is None:
            return None
        # Restore exact aromatic/double bond orders from manifest SMILES template when mmCIF lacks `_chem_comp_bond`!
        if not has_cif_bonds and template_smiles:
            tmpl = Chem.MolFromSmiles(template_smiles)
            if tmpl is not None:
                try:
                    mol = AllChem.AssignBondOrdersFromTemplate(tmpl, Chem.RemoveHs(mol))
                except Exception:
                    pass
        if not any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()):
            mol = Chem.AddHs(mol, addCoords=True)
        out_sdf.parent.mkdir(parents=True, exist_ok=True)
        safe_write_sdf([mol], out_sdf)
        return out_sdf
    except Exception:
        return None


class Boltz2Engine(BaseDockingEngine):
    """MIT Boltz-2 v2.2.1 full-atom AI co-folding & binding affinity predictor."""

    engine_name = "boltz2"

    def check_available(self) -> EngineStatus:
        boltz_bin = resolve_executable(["boltz"], env_var="FIGDOCK_BOLTZ_BIN", allowed_basenames={"boltz"})
        version: str | None = None
        if boltz_bin is not None:
            try:
                import importlib.metadata as md

                version = md.version("boltz")
            except Exception:
                version = "cli-installed"
        available = boltz_bin is not None
        return EngineStatus(
            name="boltz2",
            display_name="Boltz-2 (AI Co-Folding + Affinity)",
            category="ai_cofold",
            license="MIT (code + weights)",
            installed=available,
            available=available,
            version=version,
            executable_path=str(boltz_bin) if boltz_bin else None,
            bundled=False,
            supports_local=available,
            supports_remote_bundle=True,
            score_unit="affinity_pred_value: log10(IC50 uM) proxy (lower = tighter); affinity_probability_binary in [0, 1]",
            notes=(
                "Supports full-atom receptor-ligand co-folding, macrocycles, 1-based pocket contacts, cofactors, covalent bonds & affinity head."
                if available
                else "Not installed locally. Use `export_remote_bundle()` to generate schema-validated Boltz-2 YAML + Slurm GPU scripts."
            ),
            install_hint="Install on Linux/WSL2 CUDA GPU: `pip install boltz>=2.2.1` (MIT license) or set `FIGDOCK_BOLTZ_BIN`.",
        )

    def prepare_inputs(
        self,
        *,
        receptor_path: str | Path | None = None,
        protein_sequences: list[dict[str, Any]] | None = None,
        ligands: list[dict[str, str]],
        output_dir: str | Path,
        pocket_contacts: list[list[Any]] | None = None,
        pocket_residues: list[dict[str, Any]] | None = None,
        covalent_bonds: list[dict[str, Any]] | None = None,
        include_cofactors: bool = True,
        predict_affinity: bool = True,
        on_chain_break: str = "warn",
    ) -> dict[str, Any]:
        out_dir = validate_safe_path(output_dir, allow_dir=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        prep_warnings: list[str] = []
        if protein_sequences:
            chains: list[dict[str, Any]] = []
            seen_chain_ids: set[str] = set()
            for p in protein_sequences:
                if not str(p.get("sequence") or "").strip():
                    continue
                cid = sanitize_identifier(str(p.get("chain_id") or "A"), fallback="A", max_len=4)
                if cid in seen_chain_ids:
                    raise ValueError(f"Duplicate sanitized protein chain ID `{cid}` in Boltz-2 input.")
                seen_chain_ids.add(cid)
                chains.append(
                    {
                        "chain_id": cid,
                        "sequence": str(p["sequence"]).strip().upper(),
                        "auth_to_seq_idx": p.get("auth_to_seq_idx") or {},
                        "chain_breaks": p.get("chain_breaks") or [],
                        "cofactors": p.get("cofactors") or [],
                    }
                )
        elif receptor_path is not None:
            chains = extract_protein_sequences_from_structure(Path(receptor_path))
        else:
            raise ValueError("Either `receptor_path` or `protein_sequences` is required for Boltz-2.")

        if not ligands:
            raise ValueError("At least one ligand (with SMILES or CCD) is required for Boltz-2.")

        for c in chains:
            if c.get("chain_breaks"):
                msg = (
                    f"Chain {c['chain_id']} has {len(c['chain_breaks'])} backbone gap(s) in crystal structure; "
                    "Boltz-2 sequence reflects observed residues and pocket contact indices are mapped strictly to 1-based sequence positions."
                )
                if on_chain_break == "reject":
                    raise ValueError(f"Chain break policy `reject` triggered: {msg}")
                prep_warnings.append(msg)

        # Convert auth_seq pocket_residues into exact 1-based Boltz-2 sequence indices when supplied!
        resolved_contacts: list[list[Any]] | None = pocket_contacts
        if pocket_residues and resolved_contacts is None:
            mapped, map_warns = map_pocket_residues_to_boltz_contacts(chains, pocket_residues)
            prep_warnings.extend(map_warns)
            if mapped:
                resolved_contacts = mapped

        used_ids = {c["chain_id"] for c in chains}
        lig_chain = _next_free_chain_id(used_ids)
        used_ids.add(lig_chain)

        # Assign distinct chain IDs to any preserved biological cofactors/metals (e.g. HEM, NAD, ZN)
        cofactor_entries: list[dict[str, Any]] = []
        if include_cofactors:
            for c in chains:
                for cof in c.get("cofactors") or []:
                    cid = _next_free_chain_id(used_ids)
                    used_ids.add(cid)
                    cofactor_entries.append({"ligand": {"id": cid, "ccd": cof["ccd"]}})

        yaml_files: list[dict[str, Any]] = []
        for idx, item in enumerate(ligands, start=1):
            lid = sanitize_identifier(str(item.get("variant_id") or item.get("id") or f"LIG_{idx:03d}"), fallback=f"LIG_{idx:03d}")
            pid = sanitize_identifier(str(item.get("parent_id") or lid), fallback=lid)
            smi = (item.get("canonical_smiles") or item.get("smiles") or "").strip()
            ccd = (item.get("ccd") or "").strip().upper()
            if not smi and not ccd:
                raise ValueError(f"Ligand `{lid}` must specify `smiles` or `ccd` for Boltz-2.")

            seq_entries: list[dict[str, Any]] = [
                {"protein": {"id": c["chain_id"], "sequence": c["sequence"]}} for c in chains
            ]
            seq_entries.extend(cofactor_entries)
            lig_entry: dict[str, Any] = {"id": lig_chain}
            if smi:
                lig_entry["smiles"] = smi
            else:
                lig_entry["ccd"] = ccd
            seq_entries.append({"ligand": lig_entry})

            doc: dict[str, Any] = {"version": 1, "sequences": seq_entries}
            constraints: list[dict[str, Any]] = []
            if resolved_contacts:
                constraints.append({"pocket": {"binder": lig_chain, "contacts": resolved_contacts}})
            if covalent_bonds:
                for b in covalent_bonds:
                    constraints.append({"bond": {"atom1": b["atom1"], "atom2": b["atom2"]}})
            if constraints:
                doc["constraints"] = constraints
            if predict_affinity:
                doc["properties"] = [{"affinity": {"binder": lig_chain}}]

            schema_errs = validate_boltz2_yaml_schema(doc)
            if schema_errs:
                raise ValueError(f"Invalid Boltz-2 YAML for `{lid}`: {'; '.join(schema_errs)}")

            y_path = out_dir / f"boltz2_{lid}.yaml"
            y_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8", newline="\n")
            yaml_files.append(
                {
                    "ligand_id": lid,
                    "parent_id": pid,
                    "ligand_chain": lig_chain,
                    "yaml_path": str(y_path),
                    "smiles": smi or None,
                    "ccd": ccd or None,
                }
            )

        # Persist parent_id & SMILES template manifest so `parse_outputs()` preserves parent_ids AND exact bond orders!
        parent_map = {j["ligand_id"]: j["parent_id"] for j in yaml_files}
        smiles_map = {j["ligand_id"]: j["smiles"] for j in yaml_files if j.get("smiles")}
        (out_dir / "boltz2_job_manifest.json").write_text(
            json.dumps({"ligand_chain": lig_chain, "parent_map": parent_map, "smiles_map": smiles_map}, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )

        return {
            "engine": "boltz2",
            "output_dir": str(out_dir),
            "protein_chains": [c["chain_id"] for c in chains],
            "ligand_chain": lig_chain,
            "cofactor_count": len(cofactor_entries),
            "predict_affinity": bool(predict_affinity),
            "yaml_jobs": yaml_files,
            "parent_map": parent_map,
            "smiles_map": smiles_map,
            "warnings": prep_warnings,
        }

    def run_local(
        self,
        *,
        output_dir: str | Path,
        receptor_path: str | Path | None = None,
        protein_sequences: list[dict[str, Any]] | None = None,
        ligands: list[dict[str, str]] | None = None,
        pocket_contacts: list[list[Any]] | None = None,
        pocket_residues: list[dict[str, Any]] | None = None,
        covalent_bonds: list[dict[str, Any]] | None = None,
        predict_affinity: bool = True,
        recycling_steps: int = 3,
        diffusion_samples: int = 1,
        use_msa_server: bool = False,
        timeout_s: int = 3600,
        cancel_check: Any | None = None,
    ) -> dict[str, Any]:
        status = self.check_available()
        if not status.available or not status.executable_path:
            raise RuntimeError(
                f"Boltz-2 is not installed locally ({status.install_hint}). "
                "Use `export_remote_bundle()` to generate schema-validated YAML + Slurm GPU scripts."
            )

        prep = self.prepare_inputs(
            receptor_path=receptor_path,
            protein_sequences=protein_sequences,
            ligands=ligands or [],
            output_dir=output_dir,
            pocket_contacts=pocket_contacts,
            pocket_residues=pocket_residues,
            covalent_bonds=covalent_bonds,
            predict_affinity=predict_affinity,
        )
        out_dir = Path(prep["output_dir"])
        pred_out = out_dir / "predictions"
        if pred_out.exists():
            import shutil

            shutil.rmtree(pred_out, ignore_errors=True)
        pred_out.mkdir(exist_ok=True)

        for job in prep["yaml_jobs"]:
            argv = [
                status.executable_path,
                "predict",
                job["yaml_path"],
                "--out_dir",
                str(pred_out),
                "--recycling_steps",
                str(max(1, int(recycling_steps))),
                "--diffusion_samples",
                str(max(1, int(diffusion_samples))),
            ]
            if use_msa_server:
                argv.append("--use_msa_server")
            proc = run_safe_subprocess(argv, timeout_s=timeout_s, cancel_check=cancel_check)
            if proc.returncode != 0:
                raise RuntimeError(f"Boltz-2 execution failed for {job['ligand_id']}: {(proc.stderr or proc.stdout)[:600]}")

        poses = self.parse_outputs(pred_out, ligand_chain=prep["ligand_chain"], parent_map=prep.get("parent_map"))
        return {
            "mode": "local",
            "engine": "boltz2",
            "engine_version": status.version,
            "output_dir": str(out_dir),
            "pose_count": len(poses),
            "poses": [p.to_dict() for p in poses],
            "warnings": prep["warnings"],
        }

    def export_remote_bundle(
        self,
        *,
        output_dir: str | Path,
        receptor_path: str | Path | None = None,
        protein_sequences: list[dict[str, Any]] | None = None,
        ligands: list[dict[str, str]] | None = None,
        pocket_contacts: list[list[Any]] | None = None,
        pocket_residues: list[dict[str, Any]] | None = None,
        covalent_bonds: list[dict[str, Any]] | None = None,
        predict_affinity: bool = True,
        slurm_partition: str = "gpu",
        gpu_profile: str = "rtx4090",
        use_msa_server: bool = False,
    ) -> dict[str, Any]:
        prep = self.prepare_inputs(
            receptor_path=receptor_path,
            protein_sequences=protein_sequences,
            ligands=ligands or [],
            output_dir=Path(output_dir) / "_yaml_staging",
            pocket_contacts=pocket_contacts,
            pocket_residues=pocket_residues,
            covalent_bonds=covalent_bonds,
            predict_affinity=predict_affinity,
        )
        input_files = [Path(j["yaml_path"]) for j in prep["yaml_jobs"]]
        planned = plan_staged_input_names(input_files)
        msa_flag = " --use_msa_server" if use_msa_server else ""
        cmd_lines = [
            f"boltz predict {shlex.quote(rel_staged)} --out_dir outputs{msa_flag}"
            for _, rel_staged in planned
        ]
        backend = ComputeBackend(mode="remote_bundle", slurm_partition=slurm_partition, gpus=1, gpu_profile=gpu_profile)  # type: ignore[arg-type]
        bundle = backend.build_remote_bundle(
            out_dir=Path(output_dir),
            engine_name="boltz2",
            job_name="figdock_boltz2",
            input_files=input_files,
            command_lines=cmd_lines,
            metadata={
                "ligand_chain": prep["ligand_chain"],
                "predict_affinity": predict_affinity,
                "yaml_count": len(input_files),
                "parent_map": prep.get("parent_map") or {},
                "smiles_map": prep.get("smiles_map") or {},
                "warnings": prep["warnings"],
            },
        )
        bundle["yaml_jobs"] = prep["yaml_jobs"]
        bundle["warnings"] = prep["warnings"]
        return bundle

    def parse_outputs(self, output_dir: Path, **kwargs: Any) -> list[PoseResult]:
        safe_dir = validate_safe_path(output_dir, must_exist=True, allow_dir=True)
        lig_chain = kwargs.get("ligand_chain")
        extract_dir_arg = kwargs.get("extract_dir")
        extract_dir = validate_safe_path(extract_dir_arg, allow_dir=True) if extract_dir_arg else None
        if extract_dir is not None:
            extract_dir.mkdir(parents=True, exist_ok=True)
        parent_map: dict[str, str] = dict(kwargs.get("parent_map") or {})
        smiles_map: dict[str, str] = dict(kwargs.get("smiles_map") or {})
        for cand_m in (safe_dir / "boltz2_job_manifest.json", safe_dir.parent / "boltz2_job_manifest.json", safe_dir.parent / "bundle_manifest.json"):
            if cand_m.exists():
                try:
                    mdata = json.loads(cand_m.read_text(encoding="utf-8"))
                    if not lig_chain:
                        lig_chain = mdata.get("ligand_chain") or (mdata.get("metadata") or {}).get("ligand_chain")
                    pm = mdata.get("parent_map") or (mdata.get("metadata") or {}).get("parent_map") or {}
                    for k, v in pm.items():
                        parent_map.setdefault(str(k), str(v))
                    sm = mdata.get("smiles_map") or (mdata.get("metadata") or {}).get("smiles_map") or {}
                    for k, v in sm.items():
                        smiles_map.setdefault(str(k), str(v))
                except Exception:
                    pass
        poses: list[PoseResult] = []

        for cif_path in sorted(safe_dir.rglob("*.cif")):
            stem = cif_path.stem
            parent = cif_path.parent
            m_rank = re.search(r"_model_(\d+)$", stem)
            pose_rank = int(m_rank.group(1)) + 1 if m_rank else 1
            base_stem = stem[: m_rank.start()] if m_rank else stem
            lid = base_stem.removeprefix("boltz2_")

            conf_data: dict[str, Any] = {}
            for cand in (parent / f"confidence_{stem}.json", parent / f"{stem}_confidence.json"):
                if cand.exists():
                    conf_data = json.loads(cand.read_text(encoding="utf-8"))
                    break

            aff_data: dict[str, Any] = {}
            for cand in (parent / f"affinity_{base_stem}.json", parent / f"affinity_{stem}.json"):
                if cand.exists():
                    aff_data = json.loads(cand.read_text(encoding="utf-8"))
                    break

            # Write extracted SDF into extract_dir when provided so sealed `outputs/` directories are NEVER mutated!
            sdf_out = (extract_dir / f"{stem}_ligand.sdf") if extract_dir is not None else (parent / f"{stem}_ligand.sdf")
            extracted_sdf = _extract_ligand_sdf_from_cif(
                cif_path,
                sdf_out,
                ligand_chain=lig_chain,
                template_smiles=smiles_map.get(lid),
            )
            if extracted_sdf is None and lig_chain:
                raise ValueError(
                    f"Boltz-2 explicit ligand_chain `{lig_chain}` did not contain an extractable organic ligand in `{cif_path.name}`."
                )
            aff_val = aff_data.get("affinity_pred_value")
            aff_prob = aff_data.get("affinity_probability_binary")
            iptm = conf_data.get("iptm")
            ptm = conf_data.get("ptm")

            poses.append(
                PoseResult(
                    ligand_id=lid,
                    parent_id=infer_parent_id(lid, explicit_parent_id=parent_map.get(lid), sdf_path=extracted_sdf),
                    engine="boltz2",
                    pose_rank=pose_rank,
                    sdf_path=str(extracted_sdf) if extracted_sdf else "",
                    complex_cif_path=str(cif_path),
                    boltz2_affinity_pred=float(aff_val) if aff_val is not None else None,
                    boltz2_affinity_prob=float(aff_prob) if aff_prob is not None else None,
                    boltz2_iptm=float(iptm) if iptm is not None else None,
                    boltz2_ptm=float(ptm) if ptm is not None else None,
                    extra_metrics={
                        "confidence_score": conf_data.get("confidence_score"),
                        "complex_plddt": conf_data.get("complex_plddt"),
                        "affinity_unit": "log10(IC50 uM) proxy (Boltz-2)",
                    },
                )
            )
        return poses
