# Changelog

All notable changes to **FigDock** are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-25

### Added
- **Five-Stage Local-First CADD Affinity Funnel Workbench** (`MIT`, zero GPL runtime or bundled binaries):
  - **Stage 1 · Receptor & Ligand Preparation**:
    - `gemmi` (MPL-2.0) altloc/buffer cleaning with explicit catalytic metal (`ZN/MG/CA/FE/MN/CU/NI/CO`) & cofactor (`HEM/FAD/NAD/ATP/GTP/...`) protection, mmCIF `_chem_comp_bond` exact bond-order native ligand extraction, optional pocket-bridging waters, real `PDB2PQR>=3.0.0` + `PROPKA` / `Hydride` pH protonation, honest per-residue protonation overrides (`HID/HIE/HIP/CYM/LYN/...`), StructLint diagnostics, and unmodified `Meeko>=0.9.0` (LGPL-2.1) rigid/flex PDBQT compilation.
    - 100% GPL-free ligand prep via `RDKit MolStandardize`, independent PAINS/Brenk catalogs, covalent warhead indexing, `Dimorphite-DL v2.1.0` (Apache-2.0) pH protonation, tautomer & chiral/E-Z stereoisomer enumeration (`rdEnumerateStereoisomers`), `ETKDGv3` + `MMFF94s`/`UFF` 3D embedding with post-3D chirality auditing, and `Meeko>=0.9.0` PDBQT compilation.
  - **Stage 2 · Pocket & Search Box Engine**: reference-ligand AABB, `(chain, auth_seq, icode)` residue selection, external `fpocket`/`P2Rank` (MIT) CLI integration (`shell=False`), and 3D `Gemmi + SciPy` buried-cavity alpha-voxel fallback respecting preserved metals and cofactors.
  - **Stage 3 · Multi-Engine Docking & Co-Folding Adapters + Persistent SQLite Job Ledger**:
    - AutoDock Vina v1.2.7 (`Apache-2.0`), Uni-Dock (`Apache-2.0`), Boltz-2 (`MIT`, 1-based sequence contact mapping & schema validator), Chai-1 (`Apache-2.0`, `remote_bundle` export & output parsing), and strictly optional user-installed external GNINA CLI (`FIGDOCK_GNINA_BIN`, `shell=False`, never bundled).
    - Honest availability probing with self-contained SSH/Slurm `remote_bundle` generation when local engines or GPUs are unavailable.
  - **Stage 4 · Physical Gating & Scale-Separated Consensus Ranking**:
    - Real `PoseBusters v0.6.5` (BSD-3-Clause) physical plausibility gating (demotes invalid poses; unvalidated exports marked `NOT_EVALUATED`, never `PASS`).
    - Real Shrake–Rupley buried ligand ΔSASA (`rdFreeSASA.CalcSASA`), donor–acceptor H-bond geometry (`D–H···A ≥ 120°`), symmetry-aware heavy-atom RMSD (`rdMolAlign.CalcRMS`), Kabsch receptor Cα alignment for Dual-Paradigm Consensus (`<= 2.0 Å`), Pareto frontier, and tie-safe average-rank (`scipy.stats.rankdata`) median-imputed ordinal consensus scoring that strictly preserves native metric units.
  - **Stage 5 · OpenFE (MIT) RBFE Bridge & FigMOL Studio Handoff**:
    - MST / Star / LOMAP perturbation network planning (`Kartograf` when installed, honest `rdkit_2d_mcs_fallback` otherwise), 3D MCS shared-core alignment, automatic **RED alerts** on net charge changes (`Δcharge != 0`) and macrocycle perturbations, publication topology SVG, `openfe_project/` cluster execution bundle (`run_openfe_planned.py` + Slurm/local scripts), and `openfe gather --report dg` import.
    - Standard `figdock_triage_bundle` export (`figdock.triage_sidecar.v1`, `.cif` + `.sdf` + sidecar metrics + formula-safe CSV + SAR SVG + `docking_recipe.yaml` + `methods.txt`) compatible with `figmol triage <dir>`.
- **Local-First Studio UI, Typer CLI & 14-Tool MCP Server**:
  - Loopback-only (`127.0.0.1`) FastAPI + React 19 / Tailwind CSS static Studio with constant-time header-only `X-FigDock-Token` authentication, per-tab `X-FigDock-Session` isolation, and `--offline` air-gap mode.
  - 12-command Typer CLI (`figdock`) and 14-tool Model Context Protocol server (`figdock-mcp`) with workspace path-jail & `FIGDOCK_ALLOWED_ROOTS` controls.
  - Built-in 5-complex CC0 RCSB PDB benchmark suite (`1M17`, `3HTB`, `1A4G`, `1HVR`, `1A3N`) and automated full-stack Python/npm/source/archive license compliance gate (`packaging/collect_third_party_notices.py --check`).
