# FigDock Local Demo Showcase

This guide documents a 100% reproducible, offline-capable local demonstration of **FigDock Studio** (`127.0.0.1`) on the built-in CC0 benchmark **`3HTB`** (T4 Lysozyme L99A + 2-propylphenol `JZ4` series).

> **Static Showcase & Local Runtime Note**: You can preview these five stages interactively on the lightweight GitHub Pages static showcase at **[https://cihebiyql.github.io/figdock/](https://cihebiyql.github.io/figdock/)**. There is no cloud docking backend — all screenshots below were captured locally from a live `127.0.0.1` FigDock Studio session running `AutoDock Vina v1.2.7`, real `PoseBusters v0.6.5`, and the built-in AssayLink sample dataset. Values shown in the screenshots reflect that single demo run (`exhaustiveness=4`) and are **not** presented as benchmark accuracy claims.

---

## Reproducible Local Launch Commands (`v0.2.0`)

Install from the [GitHub Release `v0.2.0`](https://github.com/cihebiyql/figdock/releases/tag/v0.2.0) prebuilt wheel (bundles the static Web Studio) or build from a local source checkout. Run each command on its own line (compatible with Windows PowerShell 5.1, Linux Bash, and macOS zsh):

```bash
pip install -e ".[dev,prep]"
cd web
npm ci
npm run build
cd ..
figdock engines
figdock open --port 8767 --offline
```

Open `http://127.0.0.1:8767/` in a desktop browser. On Windows, ensure the official Apache-2.0 `vina.exe` is placed at `~/.figdock/bin/vina.exe` (or set `FIGDOCK_VINA_BIN`) so `AutoDock Vina` reports `Local Ready`.

---

## Click-by-Click Walkthrough & Verified Screenshot Index

All tab titles and button labels below match `web/src/App.tsx` verbatim.

### Step 1 — Tab `1. PrepWizard & LigPrep`

1. Keep the default CC0 benchmark **`3HTB — T4 Lysozyme L99A + 2-propylphenol (JZ4)`** and `Target pH` `7.4`.
2. Click **`Clean, Protonate (pH 7.4) & Compile Meeko PDBQT`**. Wait for `Receptor Ready: 3HTB`.
3. Keep the 4 default SMILES (`JZ4_native`, `JZ4_butyl`, `JZ4_4F`, `JZ4_charged_amine`) and click **`Desalt + Dimorphite-DL pH 7.4 + PAINS/Brenk + ETKDGv3 3D + Meeko PDBQT`**.
4. Inspect the summary counters (`Clean`, `Warn`, `Alert`) and filter chips (`All`, `Clean Only`, `Hide PAINS`, `Hide Brenk`, `Hide Warheads`, `Alerts / Warns`).

![Stage 1: PrepWizard & LigPrep](./assets/01-prep-receptor-ligands.png)

---

### Step 2 — Tab `2. Pocket & 3D Box`

1. Switch to **`2. Pocket & 3D Box`**.
2. Click **`Auto Reference Ligand Box`** (or try **`Blind Cavity Detection`** / **`Apply Manual Box`** / **`Wrap`** with `chain:seq` selectors).
3. Drag or use arrow keys on **`Interactive 3D Pocket & Docking Box Preview`** to inspect the receptor Cα backbone, cyan wireframe box, box-enclosed pocket residues, and (after docking/validation) the emerald top-pose atoms.

![Stage 2: Pocket & 3D Box](./assets/02-pocket-3d-box.png)

---

### Step 3 — Tab `3. Engines & Jobs`

1. Switch to **`3. Engines & Jobs`**.
2. Confirm **`AutoDock Vina`** displays `Local Ready`, while unavailable GPU/external engines (`Uni-Dock`, `Boltz-2`, `Chai-1`, `GNINA`) honestly display `Remote Bundle Only`.
3. Set `Exhaustiveness` (e.g., `4` for a quick demo, `8` default) and click **`Launch Persistent Job (vina)`**; wait until the **`SQLite Persistent Job Ledger`** reports `done · 100%`.
4. Optionally select **`Boltz-2 (AI Co-Folding + Affinity)`** and click **`Launch Persistent Job (boltz2)`** to verify self-contained Slurm `remote_bundle` export (`exported_remote · 100%`) with one-click **`Load into Step 4 Ingest`**.

![Stage 3: Engines & Jobs](./assets/03-engines-job-ledger.png)

---

### Step 4 — Tab `4. PoseBusters & SAR`

1. Switch to **`4. PoseBusters & SAR`**.
2. Keep `Hard PoseBusters Gate` checked and click **`Run PoseBusters & Rank`**. Inspect real `PASS` / `FAIL` PoseBusters flags, native `kcal/mol` scores (never blended across incompatible engine units), `ΔSASA (Å²)`, `Ref RMSD (Å)`, and `Pareto` tags.
3. In **`AssayLink Dry-Wet SAR Calibration (Read-Only Closed Loop)`**, click **`Load AssayLink Sample`**, verify the score dropdown is set to **`Score: Vina`**, and click **`Calibrate Dry-Wet SAR`**.
4. Inspect `Provenance: live_figdock_poses`, censoring warnings, KPI cards (`Matched`, `Spearman ρ`, `Pearson r`, `RMSE (kcal/mol)`, `ROC-AUC`, `QC Excluded`), the dual scatter + ROC SVG, and **`QC-Excluded Records (Zero Silent Drops)`**.

![Stage 4: PoseBusters & SAR](./assets/04-posebusters-sar-calibration.png)

---

### Step 5 — Tab `5. OpenFE & FigMOL`

1. Switch to **`5. OpenFE & FigMOL`**.
2. Choose `MST + Cycle Closure` (optionally toggle `Iso-Charge Split`) and click **`Build OpenFE Network & Cycle/Charge Pre-Flight`**. Inspect thermodynamic cycle counts, redundant edges, cycle coverage, any red-light FEP alerts, and the vector perturbation network SVG.
3. Click **`Export Standard FigMOL Studio Triage Bundle`** to package Top-20 poses (`.cif` + `.sdf` + `*_metrics.json` + formula-safe CSV + `sar_scatter.svg` + `docking_recipe.yaml` + `methods.txt`) for `figmol triage <dir>`.

![Stage 5: OpenFE & FigMOL](./assets/05-openfe-rbfe-handoff.png)
