# Contributing to FigDock

Thank you for your interest in contributing to **FigDock**! We welcome bug reports, scientific validation improvements, docking/co-folding adapters, frontend polish, and documentation contributions.

## Development Setup

### Prerequisites
- Python **3.11+** (recommended: managed via [`uv`](https://docs.astral.sh/uv/))
- Node.js **20+** and `npm` (required when building or modifying `web/`)
- Optional: AutoDock Vina (`pip install -e ".[docking]"` on Linux/macOS, or official Windows `vina.exe` via `FIGDOCK_VINA_BIN` / `~/.figdock/bin/vina.exe`)

### Local Environment
```bash
git clone https://github.com/cihebiyql/figdock.git
cd figdock

# 1. Python environment with dev & receptor-prep extras
uv venv --python 3.12 .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate
uv pip install -e ".[dev,prep]"

# 2. Build static frontend into src/figdock/static_ui/
cd web
npm ci
npm run build
cd ..
```

## Running Checks Before Opening a PR

```bash
# Lint & formatting
ruff check src tests packaging

# Type checking
mypy src/figdock packaging

# Full scientific, security & compliance test suite
pytest tests -v

# Frontend typecheck, production build & full-stack license/IP compliance gate
cd web && npx tsc --noEmit && npm run build && cd ..
python packaging/collect_third_party_notices.py --check
```

## Scientific & License Compliance Standards

- **Zero GPL / AGPL / Non-Commercial Dependencies**: Never introduce GPL/AGPL/non-commercial Python/npm packages (such as `molscrub`, `openbabel`, `smina`, `plip`) or bundle precompiled `gnina`/`openbabel` binaries. All PRs must pass `packaging/collect_third_party_notices.py --check`.
- **Scientific Honesty**:
  - Never fabricate docking scores, affinity predictions, or PoseBusters pass flags (`pb_valid`) when an engine or validator did not actually run.
  - Keep physical and AI score scales strictly separated (never convert Boltz-2 `log10(IC50 uM)` or Chai-1 `aggregate_score` into fake `kcal/mol`).
  - Protect catalytic metals and biological cofactors by default and preserve `(chain, auth_seq, icode)` keys across receptor prep, pocket boxes, and Boltz-2 contact mapping.
  - Use `shell=False` for all external subprocess calls.

## Pull Request Process

1. Fork the repository and create a feature branch from `main`.
2. Keep commits focused and well-scoped.
3. Ensure `ruff`, `mypy`, `pytest`, `web` build, and `collect_third_party_notices.py --check` all pass.
4. Fill out the Pull Request template with a concise summary and verification output.
