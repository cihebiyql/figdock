# FigDock

**Open-source, local-first AI-native molecular docking, virtual screening & five-stage CADD affinity funnel workbench (`MIT`, zero GPL) with a local React/FastAPI Studio, 14-command CLI, and 16-tool MCP server.**

> **中文简介**：FigDock 是一款完全开源（MIT 协议、零 GPL 运行时依赖与二进制捆绑）、本地优先（`127.0.0.1` 沙箱，支持 `--offline` 离线气隙模式）的分子对接、虚拟筛选与五阶段 CADD 亲和力漏斗工作台，覆盖受体/配体预处理（含金属酶配位几何质控与高柔性大环多构象）、交互式口袋定义、AutoDock Vina / Uni-Dock / Boltz-2 / Chai-1 多引擎编排与 Slurm 远端作业包、PoseBusters 物理硬门控与尺度隔离共识排序、AssayLink 只读干湿实验 SAR 校准、OpenFE RBFE 扰动网络规划及 FigMOL Studio 一键交付，提供本地 Web Studio、14 个 CLI 子命令与 16 个 MCP 工具。

Part of the [**FigMOL Open-Source Protein & Drug Design Suite**](https://bio.xueguo.us/) alongside [**FigMOL**](https://cihebiyql.github.io/figmol/) ([GitHub](https://github.com/cihebiyql/figmol) — 3D/2D publication visualization & pose triage), [**SeqClone**](https://cihebiyql.github.io/seqclone/) ([GitHub](https://github.com/cihebiyql/seqclone) — 1D MSA/ESPript & 96/384 batch cloning), and [**AssayLink**](https://cihebiyql.github.io/assaylink/) ([GitHub](https://github.com/cihebiyql/assaylink) — wet-lab binding & kinetics QC).

- **Static Interactive Showcase (GitHub Pages)**: **[https://cihebiyql.github.io/figdock/](https://cihebiyql.github.io/figdock/)** — lightweight interactive static viewer of verified local runs (full AutoDock Vina, Uni-Dock, Boltz-2, Chai-1, PoseBusters v0.6.5, OpenFE & 16-tool MCP computation runs locally on `127.0.0.1`; no fabricated cloud backend).
- **Latest Release (`v0.2.0`)**: **[GitHub Release `v0.2.0`](https://github.com/cihebiyql/figdock/releases/tag/v0.2.0)** (prebuilt `.whl`, `.tar.gz`, and `SHA256SUMS.txt`).

> **PyPI & Local Runtime Status (Important)**
> - **PyPI availability**: `figdock` is **not yet published on PyPI** (HTTP 404). Install from the [GitHub Release `v0.2.0` wheel](https://github.com/cihebiyql/figdock/releases/tag/v0.2.0) or from source using the commands below.
> - **Local-first execution**: The GitHub Pages site (`https://cihebiyql.github.io/figdock/`) is a static interactive showcase only. All real docking, AI co-folding, PoseBusters validation, SAR calibration, and OpenFE jobs execute locally on `127.0.0.1` (or via exported SSH/Slurm bundles) for data privacy with unpublished targets and proprietary compound series.

---

## Five-Stage CADD Affinity Funnel

1. **Stage 1 · Receptor & Ligand Preparation** (`PrepWizard` + `LigPrep` commercial-safe equivalent):
   - **Receptor**: `gemmi` (MPL-2.0) altloc/buffer cleaning with **explicit catalytic metal (`ZN/MG/CA/FE/MN/CU/NI/CO`) & cofactor (`HEM/FAD/NAD/ATP/GTP/...`) protection**, **metalloenzyme coordination geometry QC** and automatic metal-coordinated His protonation locks, mmCIF `_chem_comp_bond` exact bond-order native ligand extraction, optional pocket-bridging waters, real `PDB2PQR>=3.0.0` (BSD-3) + `PROPKA` / `Hydride` (BSD-3) pH protonation, explicit per-residue protonation overrides (`HID/HIE/HIP/CYM/LYN/...`) with post-protonation verification, StructLint diagnostics, and unmodified `Meeko>=0.9.0` (LGPL-2.1) rigid/flex PDBQT compilation.
   - **Ligand**: `RDKit MolStandardize` (BSD-3) desalting/normalization, independent PAINS/Brenk catalogs, covalent warhead indexing, metal-chelator motif flagging, **non-destructive MedChem quarantine** (`--exclude-pains` / `--exclude-brenk` / `--exclude-warheads` with zero silent drops), `Dimorphite-DL v2.1.0` (Apache-2.0) physiological pH protonation, `TautomerEnumerator`, `rdEnumerateStereoisomers` (chiral & E/Z), **high-flex / macrocycle multi-conformer** `ETKDGv3`/`MMFF94s` 3D embedding (`--num-conformers`, `--high-flex`) with post-3D chirality audit, and `Meeko>=0.9.0` PDBQT compilation (zero `molscrub` GPL-v3, zero `OpenBabel` GPL-2.0).
2. **Stage 2 · Pocket & Search Box Engine**:
   - Reference-ligand AABB, `(chain, auth_seq, icode)` residue selection, manual coordinates, optional external `fpocket`/`P2Rank` (MIT) CLI integration (`shell=False`), or 3D `Gemmi + SciPy` buried-cavity alpha-voxel detection (respecting preserved metals & cofactors) + interactive 3D canvas preview (`PocketCanvas3D`) with box-enclosed residue chips.
3. **Stage 3 · Multi-Engine Funnel & Persistent SQLite Job Ledger**:
   - **AutoDock Vina v1.2.7** (`Apache-2.0`, Linux/macOS Python package or Windows official `vina.exe` via `FIGDOCK_VINA_BIN` / `~/.figdock/bin/vina.exe`, Vina & Vinardo scoring, deterministic multi-start seeds `1–8` with RMSD deduplication).
   - **Uni-Dock** (`Apache-2.0`, GPU batch screening + Slurm bundle).
   - **Boltz-2** (`MIT` code + weights, 1-based sequence contact YAML compiler with affinity & pocket/covalent constraints + output parser).
   - **Chai-1** (`Apache-2.0` cross-validation, `remote_bundle` FASTA + Slurm GPU export & output parsing; zero proprietary Protenix-v2 weights).
   - **GNINA** (strictly optional user-installed external CLI via `FIGDOCK_GNINA_BIN`, `shell=False`, NEVER bundled).
   - Unavailable or remote-only engines honestly report `Remote Bundle Only` and export self-contained SSH/Slurm `remote_bundle` packages with explicit GPU profiles (`cpu`, `rtx3080`, `rtx4090`, `a100`) — zero fabricated docking scores.
4. **Stage 4 · Physical Gating, Consensus Ranking & Dry-Wet SAR Calibration**:
   - Real `PoseBusters v0.6.5` (BSD-3-Clause) physical/chemical checks with hard gating (demotes invalid poses; unvalidated exports are explicitly marked `NOT_EVALUATED`, never `PASS`).
   - Real Shrake–Rupley buried ligand ΔSASA (`buried_dsasa_a2`) via RDKit `rdFreeSASA.CalcSASA`, donor–acceptor H-bond geometry (`D–H···A ≥ 120°`), metal chelation & clash diagnostics, symmetry-aware heavy-atom RMSD (`CalcRMS`), and Kabsch receptor Cα-aligned Dual-Paradigm Consensus (`<= 2.0 Å`).
   - **SHA-256 Sealed Remote Bundle Collection** (`collect-bundle` / `POST /api/bundles/collect`): verifies `outputs/outputs.sha256` before ingesting returned HPC/Slurm poses without mutating `outputs/`.
   - Strict unit separation (Vina/Vinardo `kcal/mol`, Boltz-2 `log10(IC50 uM)` proxy, Chai-1 `aggregate_score`, GNINA `CNNscore`) ranked via Pareto frontier + tie-safe average-rank (`scipy.stats.rankdata`) evidence-completeness-shrunk ordinal consensus scoring.
   - **Read-Only AssayLink Dry-Wet SAR Calibration** (`calibrate-sar` / `POST /api/sar/calibrate`): imports `assaylink.figmol_wetlab_overlay.v1` JSON, `assaylink_summary.csv`, or generic `Kd`/`Ki`/`IC50`/`EC50` CSV to correlate docking scores against experimental binding free energy (`ΔG_exp` / `ΔG_app`), respecting QC & censoring gates and emitting Spearman ρ, Pearson r, RMSE, ROC-AUC, EF@10%/20%, and a calibration + ROC SVG.
5. **Stage 5 · OpenFE (MIT) RBFE Bridge & FigMOL Studio Handoff**:
   - `mst` / `star` / `mst_cycle_closure` RBFE perturbation network planning (real `Kartograf` when installed, honest `rdkit_2d_mcs_fallback` otherwise), thermodynamic cycle-closure audit, optional **iso-charge sub-network partitioning** (`--partition-by-charge`), 3D MCS shared-core alignment, automatic **RED alerts on net charge changes (`Δcharge != 0`) and macrocycle perturbations**, vector topology SVG, `openfe_project/` cluster package (`run_openfe_planned.py` + Slurm/local scripts), and real `openfe gather --report dg` import.
   - Standard `figdock_triage_bundle` export (`figdock.triage_sidecar.v1`, `.cif` + `.sdf` + sidecar metrics + formula-safe CSV + SAR SVG + `docking_recipe.yaml` + `methods.txt`) natively consumed by `figmol triage <dir>` (see [`docs/TRIAGE_SIDECAR_SCHEMA.md`](./docs/TRIAGE_SIDECAR_SCHEMA.md)).

---

## Local Demo & Live Screenshots

Browse the interactive static showcase at **[https://cihebiyql.github.io/figdock/](https://cihebiyql.github.io/figdock/)**, or inspect the five verified stage captures below. All screenshots were captured directly from a real local `figdock open --offline` session on `127.0.0.1` using the bundled CC0 `3HTB` benchmark, live AutoDock Vina v1.2.7, real PoseBusters v0.6.5 gating, and the built-in AssayLink sample (no cloud docking backend). See [`docs/SHOWCASE.md`](./docs/SHOWCASE.md) for the exact click-by-click reproduction walkthrough.

### 1. Stage 1 · `1. PrepWizard & LigPrep`
Clean receptor preparation (`3HTB` via `gemmi` + `pdb2pqr+propka` + `Meeko`) alongside `RDKit` + `Dimorphite-DL` ligand enumeration, MedChem alert badges, and interactive filter chips:

![Stage 1: Receptor and Ligand Preparation in FigDock Studio](./docs/assets/01-prep-receptor-ligands.png)

### 2. Stage 2 · `2. Pocket & 3D Box`
Interactive 3D canvas preview (`PocketCanvas3D`) displaying receptor Cα backbone, docked top-pose atoms, wireframe docking box controls, and box-enclosed pocket residues:

![Stage 2: Interactive 3D Pocket and Docking Box Preview](./docs/assets/02-pocket-3d-box.png)

### 3. Stage 3 · `3. Engines & Jobs`
Honest local-vs-remote engine availability (`AutoDock Vina` local ready; `Uni-Dock`, `Boltz-2`, `Chai-1`, and optional `GNINA` cleanly marked `Remote Bundle Only`) with SQLite persistent job ledger:

![Stage 3: Dual-Paradigm Engine Selector and SQLite Job Ledger](./docs/assets/03-engines-job-ledger.png)

### 4. Stage 4 · `4. PoseBusters & SAR`
Real `PoseBusters v0.6.5` hard gate (demoting non-planar tautomers rather than hiding failures), scale-separated consensus ranking, SHA-256 remote bundle ingest bar, and read-only AssayLink dry-wet SAR calibration plot:

![Stage 4: PoseBusters Hard Gate, Consensus Ranking, and AssayLink Dry-Wet SAR Calibration](./docs/assets/04-posebusters-sar-calibration.png)

### 5. Stage 5 · `5. OpenFE & FigMOL`
OpenFE (`MIT`) RBFE perturbation network with thermodynamic cycle-closure metrics, iso-charge split option, vector topology graph, and one-click `FigMOL Studio` triage bundle handoff:

![Stage 5: OpenFE RBFE Perturbation Network and FigMOL Studio Handoff](./docs/assets/05-openfe-rbfe-handoff.png)

---

## Input & Output Matrix

| Stage | Accepted Inputs | Key Outputs |
| :--- | :--- | :--- |
| **1. Receptor Prep** | Local `.cif` / `.mmcif` / `.pdb`, built-in CC0 benchmark ID (`3HTB`, `1M17`, `1AZM`, `1A4G`, `1HVR`, `1A3N`), or 4-letter RCSB PDB ID (online mode only) | `receptor_clean.cif`, `receptor_clean.pdb`, `receptor_rigid.pdbqt`, optional `receptor_flex.pdbqt`, extracted native ligand `.sdf`/`.pdb`, metal coordination QC audit |
| **1. Ligand Prep** | SMILES text, `.smi`, `.csv`, `.tsv`, `.sdf`, `.mol2` | Standardized 3D `prepared_ligands.sdf`, per-variant Meeko `.pdbqt`, MedChem alert summary, non-destructive `filtered_out_variants[]` & `rejected_ligands[]` |
| **2. Pocket Box** | Prepared receptor + reference ligand, `chain:seq` residue selectors, manual `center`/`size`, or blind cavity search | Center/size coordinates (Å), box volume (Å³), enclosed pocket residue list |
| **3. Docking / Co-Fold** | Prepared receptor + prepared ligands + pocket box | Local pose `.sdf` files + SQLite job ledger, or self-contained SSH/Slurm `remote_bundle` (`run_slurm.sh`, `manifest.json`, engine inputs, SHA-256 sealing script) |
| **4. Validate & SAR** | Docked pose `.sdf` files, optional returned `remote_bundle` (`outputs/outputs.sha256`), optional AssayLink JSON / CSV (`Kd`, `Ki`, `IC50`, `EC50`) | PoseBusters pass/fail diagnostics, buried ΔSASA (Å²), H-bonds, metal chelation/clash flags, symmetry-aware RMSD, Pareto/ordinal consensus ranking, dry-wet SAR calibration JSON & SVG |
| **5. OpenFE & FigMOL** | Ranked or prepared ligand `.sdf` files + receptor | `openfe_project/` (`run_openfe_planned.py`, Slurm script, topology SVG, cycle/charge audit) & `figdock_triage_bundle/` (`.cif`, `.sdf`, `*_metrics.json`, `figdock_scores.json`, formula-safe `figdock_leaderboard.csv`, `sar_scatter.svg`, `docking_recipe.yaml`, `methods.txt`) |

---

## Built-in CC0 Benchmark Suite (6 RCSB PDB Complexes)

All 6 bundled structures in [`benchmarks/`](./benchmarks/ATTRIBUTION.md) are public wwPDB structures released under **CC0 1.0 Universal (Public Domain Dedication)**:

| PDB ID | Target & Complex | Native Ligand / Cofactor | Validation Role |
| :--- | :--- | :--- | :--- |
| `1M17` | Human EGFR Tyrosine Kinase Domain | `AQ4` (Erlotinib, 10 rotatable bonds) | Flexible kinase receptor prep, Vina redocking & PoseBusters gating |
| `3HTB` | T4 Lysozyme L99A Engineered Cavity | `JZ4` (2-propylphenol) | Hydrophobic cavity prep, buffer filtering, Vina redocking & end-to-end demo |
| `1AZM` | Human Carbonic Anhydrase II | `AZM` (Acetazolamide) + Catalytic `ZN`²⁺ | Catalytic `Zn²⁺` protection, automatic Zn-His (`HIE`/`HID`) protonation lock & metal coordination QC |
| `1A4G` | Influenza Neuraminidase | `ZMR` (Zanamivir, zwitterion) + Catalytic `CA`²⁺ | Polar charged pocket & catalytic `CA` ion preservation |
| `1HVR` | HIV-1 Protease Homodimer | `XK2` (cyclic urea inhibitor, 46 heavy atoms) | Symmetric homodimer interface & large cyclic ligand prep |
| `1A3N` | Human Deoxyhemoglobin Tetramer | `HEM` (4× Heme cofactor with `FE`) | Multi-chain tetramer & explicit `HEM` cofactor/metal preservation |

---

## Installation (GitHub Release `v0.2.0` Wheel or Source) & Local Demo Launch

> **Prerequisites**: Python `3.11+` (and Node.js `20+` / `22+` only when rebuilding the React 19 + Vite Studio from source).
> **Note**: Because `figdock` is not yet published on PyPI (HTTP 404), install from the [GitHub Release `v0.2.0`](https://github.com/cihebiyql/figdock/releases/tag/v0.2.0) prebuilt wheel (which bundles the built static Web Studio and 6 CC0 benchmarks) or from a local source checkout. Commands below are written one command per line so they run cleanly in **Windows PowerShell 5.1**, Linux Bash, and macOS zsh.

### Option A · Install Prebuilt Wheel from GitHub Release `v0.2.0`

```bash
pip install https://github.com/cihebiyql/figdock/releases/download/v0.2.0/figdock-0.2.0-py3-none-any.whl
figdock engines
figdock open --port 8767 --offline
```

### Option B · Clone `main` & Install from Source

```bash
git clone https://github.com/cihebiyql/figdock.git
cd figdock
```

### 2. Install Python Package & Extras

```bash
pip install -e ".[dev,prep]"
```

Optional extras (install from local source checkout as needed):
- Linux / macOS local Vina bindings: `pip install -e ".[prep,docking]"`
- AI co-folding (Linux / WSL2 CUDA GPU): `pip install -e ".[ai]"`
- OpenMM / MDAnalysis (`>=2.8.0` LGPL-3.0+): `pip install -e ".[physics]"`
- OpenFE RBFE ecosystem (`MIT`): `pip install -e ".[openfe]"`

> **Windows AutoDock Vina**: Download the official Apache-2.0 `vina_1.2.7_win.exe` binary and place it at `~/.figdock/bin/vina.exe`, put `vina.exe` on `PATH`, or set `FIGDOCK_VINA_BIN`.

### 3. Build Local Web Studio Frontend

```bash
cd web
npm ci
npm run build
cd ..
```

### 4. Verify Local Engines & Launch FigDock Studio (`127.0.0.1`)

```bash
figdock engines
figdock open --port 8767 --offline
```

Open `http://127.0.0.1:8767/` in your browser (omit `--offline` only if you want on-demand 4-letter RCSB PDB fetching).

---

## Complete CLI Reference (`figdock` — 14 Commands)

| Command | Description |
| :--- | :--- |
| `figdock version` | Print installed FigDock version |
| `figdock engines [--json]` | Probe local availability, licenses & compute hardware for Vina, Uni-Dock, Boltz-2, Chai-1, GNINA ext CLI, OpenMM & OpenFE |
| `figdock open [--port 8767] [--offline] [--no-browser] [--work-dir DIR]` | Launch local-first Web Studio strictly on `127.0.0.1` |
| `figdock prep-receptor <RECEPTOR_OR_PDB> [-o DIR] [--ph 7.4] [--keep-metals/--drop-metals] [--keep-cofactors/--drop-cofactors] [--keep-bridge-waters] [--protonation auto\|pdb2pqr\|hydride\|reduce]` | Clean structure, protect metals/cofactors, run metal coordination QC, protonate & compile Meeko PDBQT |
| `figdock prep-ligands <INPUT_FILE> [-o DIR] [--ph 7.4] [--ph-window 0.5] [--num-conformers 1] [--high-flex] [--exclude-pains] [--exclude-brenk] [--exclude-warheads] [--seed 2026]` | Desalt, protonate via Dimorphite-DL, flag/quarantine MedChem alerts, embed 3D ETKDGv3/MMFF94s conformers & compile Meeko PDBQT |
| `figdock pocket <RECEPTOR> [--ref-ligand FILE \| --residues A:766,A:769 \| --blind] [--padding 4.0]` | Define docking box from reference ligand, residue selectors, or blind cavity detection |
| `figdock dock -r <REC> -l <LIGS> [-o DIR] [-e auto\|vina\|unidock\|boltz2\|chai1\|gnina_ext_cli] [--mode auto\|local\|remote_bundle] [--scoring vina\|vinardo] [--exhaustiveness 8] [--num-starts 1] [--seed 2026] [--gpu-profile cpu\|rtx3080\|rtx4090\|a100\|auto]` | Run end-to-end prep → pocket → docking/co-folding (or `remote_bundle` export) |
| `figdock validate -r <REC> -p <POSE_SDF> [--ref REF_SDF]` | Run PoseBusters v0.6.5 physical validation, Shrake–Rupley ΔSASA & symmetry-aware RMSD |
| `figdock consensus -r <REC> <POSE_SDFS...> [--ref REF_SDF] [--hard-pb-gate/--no-hard-pb-gate]` | Validate multiple poses and emit scale-separated consensus ranking |
| `figdock openfe-export <LIGAND_SDFS...> [-r REC] [-o DIR] [--topology mst\|star\|mst_cycle_closure] [--partition-by-charge] [--allow-solvent-only]` | Build OpenFE RBFE perturbation network with cycle-closure audit, iso-charge partitioning, red-light alerts & Slurm bundle |
| `figdock calibrate-sar <ASSAY_FILE> [-s SCORES_JSON] [-o DIR] [--modality auto\|kd\|ki\|xc50] [--score-metric vina_kcal_mol\|vinardo_kcal_mol\|boltz2_affinity_pred] [--active-nm FLOAT] [--active-kd-nm FLOAT] [--active-ki-nm FLOAT] [--active-xc50-nm FLOAT] [--respect-qc-gates/--no-respect-qc-gates] [--allow-embedded-fallback]` | Calibrate FigDock scores against read-only AssayLink wet-lab `Kd`/`Ki`/`IC50`/`EC50` data and export calibration + ROC SVG |
| `figdock collect-bundle <BUNDLE_DIR> [--require-seal/--no-require-seal] [--ingest] [--allow-unsealed]` | Verify SHA-256 integrity (`outputs/outputs.sha256`) of a returned HPC/Slurm `remote_bundle` and optionally ingest poses |
| `figdock handoff-figmol -r <REC> <POSE_SDFS...> [-o DIR] [--skip-validate]` | Export standard `figdock_triage_bundle` for `figmol triage <dir>` |
| `figdock mcp-install <claude\|cursor\|codex>` | Print copy-pasteable MCP client configuration for `figdock-mcp` |

---

## 16-Tool MCP Server (`figdock-mcp`) & Local HTTP Routes

FigDock ships a standard **16-tool MCP server** (`figdock-mcp`, stdio transport, optional `--offline` flag) for Claude Code, Claude Desktop, Cursor, and Codex:

| # | MCP Tool | Purpose |
| :---: | :--- | :--- |
| 1 | `check_engines` | Check local availability, licenses & compute hardware for all engines |
| 2 | `prepare_receptor` | Clean receptor, protect metals/cofactors, protonate at target pH & compile Meeko PDBQT |
| 3 | `prepare_ligands` | Desalt, protonate via Dimorphite-DL, quarantine/flag MedChem alerts, embed 3D conformers & compile Meeko PDBQT |
| 4 | `define_pocket_box` | Define search box (`reference_ligand`, `residue_selection`, `manual`, or `blind`) |
| 5 | `detect_pockets` | Auto-detect druggable pockets (`fpocket`/`P2Rank` or 3D geometric cavity search) |
| 6 | `submit_docking_job` | Submit docking/co-folding job to SQLite queue or export Slurm `remote_bundle` |
| 7 | `get_job_status` | Query persistent SQLite job status, progress, log tail & outputs |
| 8 | `list_jobs` | List recent jobs from the SQLite ledger |
| 9 | `cancel_job` | Cancel a queued or running job (terminates subprocess tree cleanly) |
| 10 | `validate_poses` | Run real PoseBusters v0.6.5 gating, Shrake–Rupley ΔSASA & symmetry-aware RMSD |
| 11 | `rank_consensus` | Return scale-separated Pareto frontier & average-rank consensus leaderboard |
| 12 | `export_openfe_network` | Export OpenFE RBFE perturbation graph, cycle/charge audit & `run_openfe_planned.py` |
| 13 | `calibrate_sar` | Calibrate poses against read-only AssayLink wet-lab `Kd`/`Ki`/`IC50` data |
| 14 | `collect_remote_bundle` | Verify `outputs/outputs.sha256` checksum seal and ingest returned remote poses |
| 15 | `export_figmol_bundle` | Export Top-N poses into a `figmol triage`-compatible bundle |
| 16 | `export_report` | Export reproducible delivery pack (`docking_recipe.yaml`, `methods.txt`, CSV, SAR SVG) |

Generate a client config snippet with:

```bash
figdock mcp-install claude
```

### Local HTTP Studio Routes (`127.0.0.1`)

- **Public / Read-Only Static**: `GET /`, `GET /api/health`, `GET /robots.txt`, `GET /sitemap.xml`, `GET /llms.txt`, `/assets/*`
- **Token-Protected API (`X-FigDock-Token` + `X-FigDock-Session`)**: `GET /api/engines`, `GET /api/benchmark/{benchmark_id}`, `POST /api/prep/receptor`, `POST /api/prep/receptor-upload`, `POST /api/prep/ligands`, `POST /api/pocket/define`, `GET /api/preview/coords`, `POST /api/jobs/dock`, `GET /api/jobs`, `GET /api/jobs/{job_id}`, `POST /api/jobs/{job_id}/cancel`, `POST /api/validate/rank`, `POST /api/openfe/export`, `POST /api/sar/calibrate`, `POST /api/bundles/collect`, `POST /api/handoff/figmol`

---

## Privacy, Air-Gap Offline Mode & `FIGDOCK_ALLOWED_ROOTS`

- **Loopback-only server**: `figdock open` binds strictly to `127.0.0.1` with `TrustedHostMiddleware`, same-origin CORS, constant-time `X-FigDock-Token` header verification, and per-tab `X-FigDock-Session` isolation.
- **Exact outbound network boundary**: Local `.cif`/`.pdb`/`.sdf`/SMILES files and bundled CC0 benchmarks are processed 100% locally and never uploaded. The only outbound network request in FigDock's codebase is an optional `GET https://files.rcsb.org/download/<PDB_ID>.cif` when you explicitly supply a 4-character RCSB PDB ID to `prep-receptor` / `prepare_receptor`. Passing `--offline` (or setting `FIGDOCK_OFFLINE=1`) blocks RCSB downloads completely and enforces loopback proxy lockdown on child subprocesses.
- **Workspace path jail**: By default, MCP and HTTP API file operations are jailed to the active session workspace and block dotfiles (`.env`, `.ssh`, `.git`, etc.) and OS system roots. Authorize external project directories explicitly via `FIGDOCK_ALLOWED_ROOTS`:

```bash
# Linux / macOS
export FIGDOCK_ALLOWED_ROOTS="/data/cadd_projects:/scratch/docking_runs"
figdock-mcp --offline
```

```powershell
# Windows PowerShell
$env:FIGDOCK_ALLOWED_ROOTS = "C:\Projects\CADD;E:\DockingExports"
figdock-mcp --offline
```

---

## License, Compliance Gate & Citation

- **License**: **MIT License** ([`LICENSE`](./LICENSE)), zero GPL runtime dependencies or bundled binaries.
- **Compliance & Docs**: [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md), [`SECURITY.md`](./SECURITY.md), [`CHANGELOG.md`](./CHANGELOG.md), [`CONTRIBUTING.md`](./CONTRIBUTING.md), [`llms.txt`](./llms.txt), [`docs/SHOWCASE.md`](./docs/SHOWCASE.md), [`docs/TRIAGE_SIDECAR_SCHEMA.md`](./docs/TRIAGE_SIDECAR_SCHEMA.md), and [`docs/geo-release-checklist.md`](./docs/geo-release-checklist.md).
- **Automated license & IP gate**:

```bash
python packaging/collect_third_party_notices.py --check
```

- **Citation**: Metadata is provided in [`CITATION.cff`](./CITATION.cff) (`version: "0.2.0"`, `date-released: "2026-12-30"`, MIT License).
