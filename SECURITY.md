# Security Policy

## Local-First Security Architecture

FigDock is designed for medicinal chemists and computational biologists handling unpublished protein targets and proprietary small-molecule series:

1. **Loopback-Only Local Server**: FastAPI binds strictly to `127.0.0.1` with `TrustedHostMiddleware` (`127.0.0.1` / `localhost`) and strict same-origin CORS to mitigate DNS rebinding and cross-origin attacks.
2. **Per-Session Constant-Time Token Authentication**: Every `/api/*` endpoint (except minimal `/api/health`) requires a random per-process token in the `X-FigDock-Token` HTTP header (never query strings), compared in constant time via `secrets.compare_digest`.
3. **Per-Tab Session Isolation & Body Size Limits**: Concurrent browser tabs are isolated via `X-FigDock-Session` LRU engine pools with `RLock`, with strict 25 MB JSON body and 50 MB structure upload caps.
4. **Air-Gapped Offline Mode (`--offline` / `FIGDOCK_OFFLINE=1`)**: Local `.cif`/`.pdb`/`.sdf`/SMILES workflows never upload structures or compounds to external services. Outbound RCSB PDB fetches occur only on explicit 4-letter PDB ID requests and are completely blocked (including subprocess proxy lockdown) when `--offline` or `FIGDOCK_OFFLINE=1` is enabled.
5. **Path Hardening & Workspace Jail (`FIGDOCK_ALLOWED_ROOTS`)**: All CLI, HTTP API, and MCP path inputs pass through `validate_safe_path`, blocking null bytes, hidden credential dotfiles (`.env`, `.ssh`, `.aws`, `.git`, etc.), and OS system roots. API and MCP file operations are jailed to the active session workspace unless additional external directories are explicitly opted in via the `FIGDOCK_ALLOWED_ROOTS` environment variable.
6. **Zero Shell Execution & Zero GPL Binary Bundling**: All external tool invocations (`vina`, `unidock`, `boltz`, `fpocket`, `p2rank`, `reduce`, optional user-installed `gnina`) execute strictly with `shell=False` (AST-verified in CI) and sanitized arguments. FigDock never bundles precompiled `gnina`, `smina`, or `openbabel` binaries.
7. **CSV Formula & SVG Sanitization**: Exported CSV leaderboards and canonical SMILES tables neutralize spreadsheet formula prefixes (`=`, `+`, `-`, `@`, `\t`, `\r`) while preserving negative floats, and SVG outputs escape text and validate hex colors.

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `0.1.x` | Yes |

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.
Instead, use GitHub **Private Vulnerability Reporting** (Repository → Security → Advisories → *Report a vulnerability*) with reproduction steps and affected versions. We aim to acknowledge reports within 72 hours and ship a fix promptly.
