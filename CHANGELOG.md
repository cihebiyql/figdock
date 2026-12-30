# Changelog

All notable changes to **FigDock** are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-30

### Added
- **Read-Only AssayLink Dry-Wet SAR Calibration (`calibrate-sar` / `POST /api/sar/calibrate` / `calibrate_sar` MCP tool)**:
  - Ingests `assaylink.figmol_wetlab_overlay.v1` JSON, `assaylink_summary.csv`, or generic `Kd`/`Ki`/`IC50`/`EC50` CSV/TSV tables with strict modality separation (never pooling thermodynamic `Kd`, competitive `Ki`, apparent `IC50`/`EC50`, or bare `XC50_UNSPECIFIED`).
  - Supports inline molar units (`fM`–`M`), explicit left/right censored qualifiers (`>`, `<`, `>=`, `<=`, `≥`, `≤`), AssayLink `overall_qc`/`qc_status` fail-closed gating (preserving `WARN`), `kd_method` (`steady_state`/`equilibrium`) and `k_off_status`/`kd_nm_upper_bound` kinetic gates, modality-aware active potency thresholds (`active_kd_nm`, `active_ki_nm`, `active_xc50_nm`), tie-aware Fawcett ROC-AUC & EF@10%/20%, Spearman ρ / Pearson r / RMSE, and dual scatter + ROC SVG export.
- **Metalloenzyme Coordination Geometry QC & 6th CC0 Benchmark (`1AZM`)**:
  - Added `1AZM` (Human Carbonic Anhydrase II + `AZM` + catalytic `ZN²⁺`) to the bundled CC0 benchmark suite (6 total complexes).
  - General-purpose coordination geometry audit (`audit_metal_coordination`) for `ZN/FE/MG/CA/MN/CU/NI/CO` computing coordination number, bond lengths, L–M–L angles, τ4/τ5 geometry classification, `strict_metal_qc` gating, and automatic metal-coordinating His (`HID`/`HIE`) / Cys (`CYM`) protonation locks with `--noopt`/`-NOFLIP` protection.
- **High-Flexibility / Macrocycle Multi-Conformer Sampling & Non-Destructive MedChem Quarantine**:
  - Added `--num-conformers`, `--high-flex`, `--exclude-pains`, `--exclude-brenk`, and `--exclude-warheads` to ligand preparation with zero silent drops (`filtered_out_variants[]` & `rejected_ligands[]`).
- **SHA-256 Sealed Remote Bundle Collection & GPU Profiles**:
  - Added `figdock collect-bundle`, `POST /api/bundles/collect`, and `collect_remote_bundle` MCP tool verifying `outputs/outputs.sha256` seals before ingesting returned HPC/Slurm poses, plus explicit GPU profiles (`cpu`, `rtx3080`, `rtx4090`, `a100`).
- **OpenFE Cycle-Closure Audit & Iso-Charge Sub-Network Partitioning**:
  - Added `mst_cycle_closure` topology, thermodynamic cycle-closure hysteresis auditing in `import_openfe_gather` (supporting both `--report dg` and `--report ddg`, `kJ/mol -> kcal/mol` conversion, and `None` absent uncertainty instead of fabricated `0.0`), and `--partition-by-charge` iso-charge sub-network export.
- **Expanded Interfaces, Static Interactive Showcase & GEO/SEO Assets**:
  - Expanded CLI to **14 commands**, MCP server to **16 tools**, and local Studio API to **21 routes** (including interactive 3D `PocketCanvas3D` box preview and Stage 1–5 workflows).
  - Published zero-CDN editorial static showcase under `site/` (GitHub Pages) with 5 verified local screenshots, `og-card.png` (`1280×640`), `robots.txt`, `sitemap.xml`, Schema.org JSON-LD `@graph`, and 4-way byte-identical `llms.txt`.

### Changed & Hardened
- **Scale-Separated Consensus Ranking (`validation_rank.py`)**: Replaced neutral 0.5 missing-metric imputation with conservative evidence-completeness shrinkage (`evidence_fraction = observed_weight / expected_weight`) and dynamic engine-family weight normalization (`3.0` per active primary engine family) so incomplete poses cannot leapfrog fully evidenced hits.
- **PoseBusters Fail-Closed Gate & Tri-State Completeness**: Preserves `NaN`/unevaluated check columns in `pb_not_evaluated_checks` and denominator, fails closed on empty DataFrames or malformed `.pdb`/`.cif` receptors without crashing ranking, and hardens `rdFreeSASA.CalcSASA` with explicit property-cache/ring initialization and `None` + warning fallback (never fabricating `0.0` ΔSASA).
- **Receptor HETATM PDBQT Fixed-Width & Multi-Char Chain Safety (`receptor_prep.py`)**: Rejects fixed-width PDBQT column overflows (`serial > 99999`, `seqnum > 9999`/`< -999`, `len(resname) > 3`, `len(atom_name) > 4`) with explicit `ValueError`, and deterministically remaps colliding multi-character chain IDs into collision-free 1-character PDBQT chain IDs (up to 62 chains) recorded in `prep_diff_report.json` and warnings.
- **Cross-OS License Gate Determinism & Parser Hardening (`packaging/collect_third_party_notices.py`)**: Eliminates cross-OS/PyPI metadata churn in `THIRD_PARTY_NOTICES.md` while keeping live Python + npm compliance auditing fail-closed; adds `License :: Other/Proprietary License` fail-closed mapping, wider multiline license scanning, FSF LGPL-3.0 preamble handling, and strict SPDX parenthesis/trailing-token validation.
- **Release Workflow Safety (`.github/workflows/release.yml`)**: Publishes GitHub Release artifacts (`.whl`, `.tar.gz`, and `SHA256SUMS.txt`) independently of PyPI Trusted Publishing, gating `publish-pypi` behind repository variable `vars.ENABLE_PYPI_PUBLISH == 'true'`.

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
