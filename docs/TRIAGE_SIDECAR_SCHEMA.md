# FigDock ↔ FigMOL Studio Triage Sidecar Contract (`figdock.triage_sidecar.v1`)

Every pose exported by `figdock handoff-figmol` or `POST /api/handoff/figmol` emits:

1. `rankNN_<ligand_id>.cif` — Assembled receptor + docked ligand complex mmCIF.
2. `rankNN_<ligand_id>.sdf` — Original 3D docked ligand SDF with bond orders & formal charges.
3. `rankNN_<ligand_id>_metrics.json` — Scale-separated provenance sidecar (`schema: "figdock.triage_sidecar.v1"`):
   - `generator`: `"figdock:<engine>"` (e.g. `figdock:vina`, `figdock:boltz2`, `figdock:unidock`)
   - `vina_kcal_mol` / `vinardo_kcal_mol`: empirical docking affinity in kcal/mol (never blended with AI metrics)
   - `affinity_pred_value` / `affinity_probability_binary`: Boltz-2 log10(IC50 uM) proxy & binder probability (also mirrored to `affinity_<stem>.json` when present)
   - `pb_valid`: `true | false | null` (NEVER defaulted to `true` without running PoseBusters!)
   - `pb_status`: `"PASS" | "FAIL" | "NOT_EVALUATED"`
   - `pb_pass_ratio` & `pb_failed_checks`: detailed PoseBusters diagnostics
   - `rmsd` & `ref_rmsd_a`: symmetry-aware heavy-atom RMSD (Angstrom)
   - `figdock_consensus_rank_score`: scale-free median-imputed ordinal rank score (kept distinct from AI `confidence_score`)
   - `buried_dsasa_a2` & `sasa_method`: genuine Shrake-Rupley ΔSASA via `rdFreeSASA`
   - `dual_paradigm_consensus`: boolean flag when classic docking and AI co-folding agree within ≤ 2.0 Å RMSD
4. `figdock_leaderboard.csv` (formula-injection-neutralized), `sar_scatter.svg`, `docking_recipe.yaml`, and `methods.txt`.

`FigMOL Studio` (`figmol.science.batch_triage.detect_model_provenance_and_metrics`) natively parses all `figdock.triage_sidecar.v1` fields with 100% fidelity and sets `model_family = "figdock"`.
