# FigDock

**Open-source, local-first AI-native molecular docking, virtual screening & CADD affinity funnel workbench (`MIT`, zero GPL) with a 14-tool MCP server.**

Part of the open-source protein & drug design triad alongside [**FigMOL Studio**](https://github.com/cihebiyql/figmol) (3D/2D publication visualization & pose triage) and **SeqClone** (1D MSA/ESPript & 96/384 batch cloning).

## Five-Stage CADD Affinity Funnel

1. **Stage 1 · Receptor & Ligand Preparation** (`PrepWizard` + `LigPrep/Epik` commercial-safe equivalent):
   - **Receptor**: `gemmi` (MPL-2.0) altloc/buffer cleaning with **explicit catalytic metal (`ZN/MG/CA/FE/MN/CU/NI/CO`) & cofactor (`HEM/FAD/NAD/ATP/GTP/...`) protection**, mmCIF `_chem_comp_bond` exact bond-order native ligand extraction, optional pocket-bridging waters, real `PDB2PQR>=3.0.0` (BSD-3) + `PROPKA` / `Hydride` (BSD-3) pH protonation, explicit per-residue protonation overrides (`HID/HIE/HIP/CYM/LYN/...`) with honest post-protonation verification, StructLint diagnostics, and unmodified `Meeko>=0.9.0` (LGPL-2.1) rigid/flex PDBQT compilation.
   - **Ligand**: `RDKit MolStandardize` (BSD-3) desalting/normalization + independent PAINS/Brenk catalogs + covalent warhead indexing + `Dimorphite-DL v2.1.0` (Apache-2.0) physiological pH protonation + `TautomerEnumerator` + `rdEnumerateStereoisomers` (chiral & E/Z) + `ETKDGv3`/`MMFF94s` 3D embedding + post-3D chirality audit + `Meeko>=0.9.0` PDBQT compilation (zero `molscrub` GPL-v3, zero `OpenBabel` GPL-2.0).
2. **Stage 2 · Pocket & Search Box Engine**: reference-ligand AABB, `(chain, auth_seq, icode)` residue selection, optional `fpocket`/`P2Rank` (MIT) CLI integration (`shell=False`), or 3D `Gemmi + SciPy` buried-cavity alpha-voxel detection (respecting preserved metals & cofactors) + interactive 3D box preview.
3. **Stage 3 · Multi-Engine Funnel & Persistent SQLite Job Ledger**:
   - **AutoDock Vina v1.2.7** (`Apache-2.0`, Linux/macOS Python package or Windows official `vina.exe` via `FIGDOCK_VINA_BIN` / `~/.figdock/bin/vina.exe`)
   - **Uni-Dock** (`Apache-2.0`, GPU batch screening + Slurm bundle)
   - **Boltz-2** (`MIT` code + weights, 1-based sequence contact YAML compiler with affinity & pocket/covalent constraints + output parser)
   - **Chai-1** (`Apache-2.0` cross-validation, `remote_bundle` FASTA + Slurm GPU export & output parsing; zero proprietary Protenix-v2 weights)
   - **GNINA** (strictly optional user-installed external CLI via `FIGDOCK_GNINA_BIN`, `shell=False`, NEVER bundled)
   - Unavailable or remote-only engines honestly report availability and export self-contained SSH/Slurm `remote_bundle` packages — zero fabricated docking scores.
4. **Stage 4 · Physical Gating & Honest Scale-Separated Consensus Ranking**:
   - Real `PoseBusters v0.6.5` (BSD-3-Clause) 18+ physical/chemical checks with hard gating (red-flags & demotes invalid poses; unvalidated exports are explicitly marked `NOT_EVALUATED`, never `PASS`).
   - Real Shrake–Rupley buried ligand ΔSASA (`buried_dsasa_a2`) via RDKit `rdFreeSASA.CalcSASA` and donor–acceptor H-bond detection (`D–H···A ≥ 120°`).
   - RDKit symmetry-aware heavy-atom RMSD (`CalcRMS`) for redocking & Kabsch receptor Cα-aligned Dual-Paradigm Consensus (`<= 2.0 Å`).
   - Strict unit separation (Vina `kcal/mol`, Boltz-2 `log10(IC50 uM)` proxy, Chai-1 `aggregate_score`) ranked via Pareto frontier + tie-safe average-rank (`scipy.stats.rankdata`) median-imputed ordinal consensus scoring.
5. **Stage 5 · OpenFE (MIT) RBFE Bridge & FigMOL Studio Handoff**:
   - MST / Star / LOMAP RBFE perturbation network planning (real `Kartograf` when installed, honest `rdkit_2d_mcs_fallback` otherwise) with 3D MCS shared-core ligand alignment, automatic **RED alerts on net charge changes (`Δcharge != 0`) and macrocycle perturbations**, publication topology SVG, `openfe_project/` cluster package (`run_openfe_planned.py` executing FigDock's exact planned edges + `--skip-red-alerts`), and real `openfe gather --report dg` (`DG(MLE) (kcal/mol)`) import.
   - Standard `figdock_triage_bundle` export (`figdock.triage_sidecar.v1`, `.cif` + `.sdf` + sidecar metrics + formula-safe CSV + SAR SVG + `docking_recipe.yaml` + `methods.txt`) natively consumed with 100% metric fidelity by `figmol triage <dir>`.

## Built-in CC0 Benchmark Suite (5 RCSB PDB Complexes)

All 5 bundled structures in [`benchmarks/`](./benchmarks/ATTRIBUTION.md) are public wwPDB structures released under **CC0 1.0 Universal (Public Domain Dedication)**:

| PDB ID | Target & Complex | Native Ligand / Cofactor | Validation Role |
| :--- | :--- | :--- | :--- |
| `1M17` | Human EGFR Tyrosine Kinase Domain | `AQ4` (Erlotinib) | Kinase receptor prep, live Vina redocking RMSD ≤ 2.0 Å & PoseBusters PASS |
| `3HTB` | T4 Lysozyme L99A Engineered Cavity | `JZ4` (2-propylphenol) | Hydrophobic cavity prep, live Vina redocking RMSD ≤ 2.0 Å & PoseBusters PASS |
| `1A4G` | Influenza Neuraminidase | `ZMR` (Zanamivir) + `CA` metal | Polar/charged pocket & catalytic `CA` ion preservation |
| `1HVR` | HIV-1 Protease | `XK2` (cyclic urea inhibitor) | Symmetric homodimer interface + cyclic/macrocycle ligand prep & pocket box |
| `1A3N` | Human Deoxyhemoglobin | `HEM` (Heme cofactor with `FE`) | Multi-chain tetramer + explicit `HEM` cofactor & metal preservation (zero stripping) |

## Installation & Source Development

### Standard Installation (Python 3.11+)

```bash
# Core + receptor pH protonation (PDB2PQR + PROPKA + Hydride)
pip install "figdock[prep]"

# Linux / macOS: also install AutoDock Vina Python bindings
pip install "figdock[prep,docking]"

# Optional extras: [ai] (Boltz-2 / Chai-1), [physics] (OpenMM / MDAnalysis>=2.8), [openfe] (OpenFE / Kartograf)
```

> **Windows AutoDock Vina**: Place the official Apache-2.0 `vina.exe` in `~/.figdock/bin/vina.exe`, on `PATH`, or point `FIGDOCK_VINA_BIN` to it.

### Building from Source (Including Web Studio Frontend)

The local Web Studio (`src/figdock/static_ui/`) is built with React 19, TypeScript, Tailwind CSS v4, and Vite:

```bash
git clone https://github.com/cihebiyql/figdock.git
cd figdock

# 1. Install Python package with dev & prep extras
pip install -e ".[dev,prep]"

# 2. Build static Web Studio into src/figdock/static_ui/
cd web
npm ci
npm run build
cd ..

# 3. Verify engines & launch local Studio on 127.0.0.1:8767
figdock engines
figdock open --port 8767
```

## CLI Reference (`figdock`)

| Command | Description |
| :--- | :--- |
| `figdock version` | Print installed FigDock version |
| `figdock engines [--json]` | Probe local availability, licenses & hardware for Vina, Uni-Dock, Boltz-2, Chai-1, GNINA ext CLI, OpenMM & OpenFE |
| `figdock open [--port 8767] [--offline] [--no-browser] [--work-dir DIR]` | Launch local-first Web Studio strictly on `127.0.0.1` |
| `figdock prep-receptor <RECEPTOR_OR_PDB> [-o DIR] [--ph 7.4]` | Clean structure, protect metals/cofactors, protonate & compile Meeko PDBQT |
| `figdock prep-ligands <INPUT_FILE> [-o DIR] [--ph 7.4] [--ph-window 0.5]` | Desalt, protonate via Dimorphite-DL, embed 3D ETKDGv3/MMFF94s & compile Meeko PDBQT |
| `figdock pocket <RECEPTOR> [--ref-ligand \| --residues \| --blind]` | Define search box from reference ligand, residue selectors (`A:766,A:769`), or blind cavity search |
| `figdock dock -r <REC> -l <LIGS> [-e auto\|vina\|unidock\|boltz2\|chai1\|gnina_ext_cli]` | Run end-to-end prep → pocket → docking/co-folding (or `remote_bundle` export) |
| `figdock validate -r <REC> -p <POSE_SDF> [--ref REF_SDF]` | Run PoseBusters v0.6.5 validation, Shrake–Rupley ΔSASA & symmetry-aware RMSD |
| `figdock consensus -r <REC> <POSE_SDFS...> [--hard-pb-gate/--no-hard-pb-gate]` | Validate multiple poses and emit honest scale-separated consensus ranking |
| `figdock openfe-export <LIGAND_SDFS...> [-r REC] [--topology mst\|star\|lomap]` | Build OpenFE RBFE perturbation network with charge/macrocycle red-light alerts & Slurm bundle |
| `figdock handoff-figmol -r <REC> <POSE_SDFS...> [-o DIR] [--skip-validate]` | Export standard `figdock_triage_bundle` for `figmol triage <dir>` |
| `figdock mcp-install <claude\|cursor\|codex>` | Print copy-pasteable MCP client configuration for `figdock-mcp` |

## 14-Tool MCP Server (`figdock-mcp`) & Path Security

FigDock ships a standard **14-tool MCP server** (`figdock-mcp`, stdio transport, optional `--offline` air-gap flag) for Claude Code, Claude Desktop, Cursor, and Codex:

| # | MCP Tool | Purpose |
| :---: | :--- | :--- |
| 1 | `check_engines` | Check honest local availability & licenses of all engines and hardware |
| 2 | `prepare_receptor` | Clean receptor, protect metals/cofactors, protonate at target pH & compile Meeko PDBQT |
| 3 | `prepare_ligands` | Desalt, protonate via Dimorphite-DL, embed 3D ETKDGv3/MMFF94s & compile Meeko PDBQT |
| 4 | `define_pocket_box` | Define search box (`reference_ligand`, `residue_selection`, `manual`, or `blind`) |
| 5 | `detect_pockets` | Auto-detect druggable pockets (`fpocket`/`P2Rank` or 3D geometric cavity search) |
| 6 | `submit_docking_job` | Submit docking/co-folding job to SQLite queue or export Slurm `remote_bundle` |
| 7 | `get_job_status` | Query persistent SQLite job status, progress, log tail & outputs |
| 8 | `list_jobs` | List recent jobs from the SQLite ledger |
| 9 | `cancel_job` | Cancel a queued or running job (terminates subprocess tree cleanly) |
| 10 | `validate_poses` | Run real PoseBusters v0.6.5 gating, Shrake–Rupley ΔSASA & symmetry-aware RMSD |
| 11 | `rank_consensus` | Return honest scale-separated Pareto frontier & average-rank consensus leaderboard |
| 12 | `export_openfe_network` | Export OpenFE RBFE perturbation graph, red-light alerts & `run_openfe_planned.py` |
| 13 | `export_figmol_bundle` | Export Top-N poses into a `figmol triage`-compatible bundle |
| 14 | `export_report` | Export reproducible delivery pack (`docking_recipe.yaml`, `methods.txt`, CSV, SAR SVG) |

### Configuring `FIGDOCK_ALLOWED_ROOTS` & Air-Gap Mode

By default, MCP and HTTP API file operations are strictly jailed to the active session workspace and block dotfiles (`.env`, `.ssh`, `.git`, etc.) and OS system roots. To authorize reading inputs from or exporting bundles to external project directories via `figdock-mcp` or the local API, set `FIGDOCK_ALLOWED_ROOTS` (OS path-separator delimited: `;` on Windows, `:` on Linux/macOS):

```bash
# Example (Linux / macOS)
export FIGDOCK_ALLOWED_ROOTS="/data/cadd_projects:/scratch/docking_runs"
figdock-mcp --offline

# Example (Windows PowerShell)
$env:FIGDOCK_ALLOWED_ROOTS = "C:\Projects\CADD;E:\DockingExports"
figdock-mcp --offline
```

Generate a ready-to-paste client snippet with:

```bash
figdock mcp-install claude
```

## License & Compliance Gate

Licensed under the **MIT License** ([LICENSE](./LICENSE)). See [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md), [SECURITY.md](./SECURITY.md), [CHANGELOG.md](./CHANGELOG.md), [CONTRIBUTING.md](./CONTRIBUTING.md), and [CITATION.cff](./CITATION.cff).

Full-stack Python + npm + source + binary-bundling compliance is enforced automatically via:

```bash
python packaging/collect_third_party_notices.py --check
```
