# FigDock SEO / GEO & Release Visibility Checklist

This checklist captures the verified GitHub / PyPI baseline, exact Python-measured metadata character counts (`len()`), recommended GitHub repository metadata updates, and post-hosting verification steps for Google Search & Generative Engine Optimization (GEO).

> **Phase A local preparation notice**: No remote GitHub settings, tags, releases, or PyPI packages were modified during Phase A. Apply the remote items below only during Phase C after independent review sign-off.

---

## 1. Verified Remote Baseline & Phase A Preparation Status

Audited directly against `cihebiyql/figdock` (`origin` SSH `git@github.com:cihebiyql/figdock.git`) and `https://pypi.org/pypi/figdock/json`:

| Field | Current Remote Status | Phase A / Phase C Status |
| :--- | :--- | :--- |
| Repository | `https://github.com/cihebiyql/figdock` (`PUBLIC`) | Keep public |
| Default branch | `main` (`2276fbc4`, pre-`v0.2.0` release) | Fast-forward or squash-merge prepared `v0.2.0` branch into `main` before tagging `v0.2.0` |
| License | `MIT License` (`mit`) | Verified |
| Description | 235 chars — mentions `14-tool MCP server` and omits AssayLink SAR calibration | Update to 203-char recommended description below |
| Homepage URL | `""` (empty) | Set to `https://cihebiyql.github.io/figdock/` once GitHub Pages deploys `site/` |
| GitHub Pages | Not enabled (`HTTP 404`) | Static showcase site built under `site/` (with `.nojekyll`, `og-card.png`, `robots.txt`, `sitemap.xml`, `llms.txt`, and `assets/01..05*.png`); deploy in Phase C |
| Releases | `0` releases (`latestRelease: null`) | `.github/workflows/release.yml` publishes GitHub Release `v0.2.0` (`.whl`, `.tar.gz`, `SHA256SUMS.txt`) independently on `tags: v*`, while gating `publish-pypi` behind repository variable `vars.ENABLE_PYPI_PUBLISH == 'true'` so `v0.2.0` succeeds cleanly before PyPI OIDC is configured |
| Topics | 10 topics: `autodock-vina`, `boltz2`, `cadd`, `cheminformatics`, `drug-discovery`, `local-first`, `mcp-server`, `molecular-docking`, `openfe`, `posebusters` | Expand up to 20 verified topics below |
| Custom Social Preview | `usesCustomOpenGraphImage: false` (default GitHub auto-card) | Upload `site/og-card.png` (`1280×640`, chunk-stripped to `IHDR`/`IDAT`/`IEND`) in GitHub Settings → General → Social preview |
| PyPI (`figdock`) | `HTTP 404` (not published, no name conflict detected at audit time) | Keep source-install instructions until PyPI OIDC publish succeeds |
| CI Smoke Test (`ci.yml`) | Line 94 previously asserted `len(srv.mcp._tool_manager.list_tools()) == 14` | **Fixed in Phase A**: updated `.github/workflows/ci.yml` step title & assertion from `14` → `16` |

---

## 2. Recommended GitHub Metadata (Copy-Paste Ready)

### Recommended Repository Description (`len = 203` / GitHub max 350)

```text
Open-source MIT, local-first AI molecular docking & CADD affinity funnel workbench: Vina/Uni-Dock/Boltz-2/Chai-1, PoseBusters, AssayLink SAR calibration, OpenFE RBFE, FigMOL handoff & 16-tool MCP server.
```

### Recommended Homepage URL

```text
https://cihebiyql.github.io/figdock/
```

### Recommended Repository Topics (`20` / GitHub max 20; longest topic `23` chars)

```text
molecular-docking, virtual-screening, cadd, drug-discovery, cheminformatics,
autodock-vina, boltz-2, chai-1, posebusters, openfe,
rdkit, meeko, mcp-server, local-first, computational-chemistry,
structural-biology, sbdd, rbfe, sar-analysis, mit-license
```

### Social Preview Asset (`site/og-card.png`)
- Dimensions: `1280×640` PNG rendered via local headless Chromium, optimized with Pillow, and stripped strictly to `IHDR`/`IDAT`/`IEND` chunks (zero text/EXIF metadata).
- Editorial archival-paper design featuring FigDock lockup, MIT/zero-GPL/local-first badges, five-stage CADD funnel strip, real cropped `3HTB` 3D pocket preview (`-7.22 kcal/mol`, `0.45 Å`), and 4-suite footer.

---

## 3. Exact Metadata Character Counts (Measured via Python `len()`)

All lengths below were programmatically measured with Python `len()` against the actual repository files (`site/index.html`, `web/index.html`, `pyproject.toml`, `CITATION.cff`):

| Metadata Field | Source File | Exact `len()` | Target Range | Status |
| :--- | :--- | :---: | :---: | :---: |
| `<title>` | `site/index.html` | `59` | `50–60` | Optimal |
| `<meta name="description">` | `site/index.html` | `153` | `120–160` | Optimal |
| `og:title` | `site/index.html` | `59` | `<= 65` | Optimal |
| `og:description` | `site/index.html` | `153` | `120–160` | Optimal |
| `twitter:title` | `site/index.html` | `59` | `<= 70` | Optimal |
| `twitter:description` | `site/index.html` | `153` | `<= 200` | Optimal |
| JSON-LD `SoftwareApplication.description` | `site/index.html` | `258` | concise summary | Verified |
| `<title>` | `web/index.html` | `57` | `50–60` | Optimal |
| `<meta name="description">` | `web/index.html` | `153` | `120–160` | Optimal |
| `og:title` | `web/index.html` | `57` | `<= 65` | Optimal |
| `og:description` | `web/index.html` | `153` | `120–160` | Optimal |
| `twitter:title` | `web/index.html` | `57` | `<= 70` | Optimal |
| `twitter:description` | `web/index.html` | `153` | `<= 200` | Optimal |
| JSON-LD `SoftwareApplication.description` | `web/index.html` | `258` | concise summary | Verified |
| `project.description` | `pyproject.toml` | `143` | concise summary | Verified |
| `title` | `CITATION.cff` | `112` | descriptive title | Verified |
| Current GitHub Description | remote repo | `235` | `<= 350` | Stale (`14-tool`) |
| Recommended GitHub Description | this checklist | `203` | `<= 350` | Ready |

---

## 4. GEO / SEO & Static Showcase Assets Implemented & Verified

- **`site/index.html`**: Zero-CDN editorial static interactive showcase (`scientific-web-ui` archival light default + charcoal dark toggle, uniform `1px` borders, zero decorative `border-left:`, explicit image dimensions for `CLS = 0`), 5 switchable Studio stage tabs backed by `site/assets/01..05*.png` (including scrollable tall viewport + zoomable Lightbox for `1440×2222` Stage 4), 4-suite cross-links (`FigMOL`, `SeqClone`, `FigDock`, `AssayLink`) + unified Suite Portal link (`https://bio.xueguo.us/`), `v0.2.0` GitHub Release wheel & PowerShell 5.1-safe source commands, BibTeX synced verbatim with `CITATION.cff` (`version: "0.2.0"`, `date-released: "2026-12-30"`), and complete same-origin Open Graph + Twitter `summary_large_image` + Schema.org JSON-LD `@graph` (`WebSite` + `SoftwareApplication` + `SoftwareSourceCode`, zero fabricated ratings).
- **`site/og-card.png`**: `1280×640` PNG with only `IHDR`/`IDAT`/`IEND` chunks.
- **`site/.nojekyll`**: Present (0 bytes) to prevent Jekyll interference on GitHub Pages.
- **`llms.txt` parity (4-way byte-for-byte identical)**: `llms.txt`, `web/public/llms.txt`, `site/llms.txt`, and built `src/figdock/static_ui/llms.txt`.
- **`site/robots.txt` & `web/public/robots.txt`**: Standard `User-agent: *` / `Allow: /` with `Sitemap: https://cihebiyql.github.io/figdock/sitemap.xml`.
- **`site/sitemap.xml` & `web/public/sitemap.xml`**: Valid same-origin XML sitemap referencing `https://cihebiyql.github.io/figdock/` and `https://cihebiyql.github.io/figdock/llms.txt`.
- **`web/index.html`**: Synced to canonical `https://cihebiyql.github.io/figdock/`, `og:image` (`1280×640`), `twitter:card=summary_large_image`, and JSON-LD `@graph` (`WebSite` + `SoftwareApplication` + `SoftwareSourceCode`).
- **`.github/workflows/ci.yml`**: MCP tool count smoke assertion updated from `== 14` to `== 16` (fixed).

---

## 5. Phase C Post-Merge & Live GitHub Pages Verification Checklist

Complete these items during Phase C after merging to `main` and enabling GitHub Pages for `site/`:

1. **GitHub Repository Settings**:
   - Update Description to the 203-char string above, set Homepage URL to `https://cihebiyql.github.io/figdock/`, apply the 20 topics, and upload `site/og-card.png` as the custom Social Preview.
2. **Verify Live Endpoints (`HTTP 200`)**:
   - Confirm `https://cihebiyql.github.io/figdock/`, `/og-card.png`, `/robots.txt`, `/sitemap.xml`, and `/llms.txt` all return `HTTP 200` with expected `Content-Type`.
3. **Google Search Console & Rich Results**:
   - Submit `https://cihebiyql.github.io/figdock/sitemap.xml` in Google Search Console and inspect live URL for indexability and canonical match.
   - Validate JSON-LD with Google Rich Results Test & Schema Markup Validator (zero errors/warnings).
4. **GitHub Release `v0.2.0` & Future PyPI Hygiene**:
   - Pushing tag `v0.2.0` runs `build-and-verify` and publishes GitHub Release `v0.2.0` with `.whl`, `.tar.gz`, and `SHA256SUMS.txt` while cleanly skipping `publish-pypi` until repository variable `ENABLE_PYPI_PUBLISH=true` is enabled alongside PyPI Trusted Publishing (OIDC).
   - `CITATION.cff` is set to `version: "0.2.0"` and `date-released: "2026-12-30"`. Only remove the "not yet published on PyPI" notices after `https://pypi.org/pypi/figdock/json` returns `HTTP 200`.
