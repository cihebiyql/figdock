## Summary
Describe what changed and why.

## Checklist
- [ ] `ruff check src tests packaging` passes with 0 errors
- [ ] `mypy src/figdock packaging` passes with 0 errors
- [ ] `pytest tests -v` passes with 0 warnings/failures
- [ ] Frontend builds cleanly (`cd web && npm ci && npm run build`) and `python packaging/collect_third_party_notices.py --check` passes
- [ ] No private paths, proprietary coordinates/ligands, or GPL binaries committed
- [ ] `README.md` / `CHANGELOG.md` / `llms.txt` updated if behavior or CLI/MCP surface changed
