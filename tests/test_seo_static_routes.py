"""Regression tests for read-only SEO/GEO static routes, llms.txt parity, and site/ GitHub Pages showcase."""

from __future__ import annotations

import json
import re
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from figdock.engine import FigDockEngine
from figdock.server import app as server_app

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT / "site"
PAGES_ORIGIN = "https://cihebiyql.github.io/figdock/"


def _read_png_ihdr_and_chunks(png_path: Path) -> tuple[int, int, set[str]]:
    data = png_path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"Not a valid PNG signature: {png_path}"
    pos = 8
    chunks: set[str] = set()
    width = 0
    height = 0
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8].decode("ascii")
        chunks.add(ctype)
        if ctype == "IHDR":
            width, height = struct.unpack(">II", data[pos + 8 : pos + 16])
        pos += 12 + length
    return width, height, chunks


def test_seo_static_routes_serve_when_built_and_degrade_safely_when_unbuilt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    eng = FigDockEngine(work_dir=tmp_path / "ws")
    app = server_app.create_app(engine=eng, session_token="seo-route-test-token")
    client = TestClient(app)

    try:
        # 1. Unbuilt static_ui directory -> safe 404 without leaking local filesystem paths
        missing_dir = tmp_path / "missing_static_ui_secret_dir"
        monkeypatch.setattr(server_app, "STATIC_UI_DIR", missing_dir)
        for path in ("/robots.txt", "/sitemap.xml", "/llms.txt"):
            resp = client.get(path)
            assert resp.status_code == 404
            assert resp.headers["content-type"].lower().startswith("text/plain")
            assert "charset=utf-8" in resp.headers["content-type"].lower()
            assert str(missing_dir) not in resp.text
            assert "missing_static_ui_secret_dir" not in resp.text
            assert resp.headers.get("x-content-type-options") == "nosniff"

        # 2. Built static_ui directory -> HTTP 200 with exact Content-Type and unauthenticated read access
        built_dir = tmp_path / "built_static_ui"
        built_dir.mkdir(parents=True, exist_ok=True)
        public_dir = REPO_ROOT / "web" / "public"
        for fname in ("robots.txt", "sitemap.xml", "llms.txt"):
            (built_dir / fname).write_bytes((public_dir / fname).read_bytes())
        monkeypatch.setattr(server_app, "STATIC_UI_DIR", built_dir)

        r_robots = client.get("/robots.txt")
        assert r_robots.status_code == 200
        assert r_robots.headers["content-type"].lower() == "text/plain; charset=utf-8"
        assert "User-agent: *" in r_robots.text
        assert "Allow: /" in r_robots.text
        assert f"Sitemap: {PAGES_ORIGIN}sitemap.xml" in r_robots.text

        r_sitemap = client.get("/sitemap.xml")
        assert r_sitemap.status_code == 200
        assert r_sitemap.headers["content-type"].lower() == "application/xml; charset=utf-8"
        xml_root = ET.fromstring(r_sitemap.text)
        assert xml_root.tag.endswith("urlset")
        locs = [el.text for el in xml_root.iter() if el.tag.endswith("loc") and el.text]
        assert PAGES_ORIGIN in locs
        assert f"{PAGES_ORIGIN}llms.txt" in locs

        r_llms = client.get("/llms.txt")
        assert r_llms.status_code == 200
        assert r_llms.headers["content-type"].lower() == "text/plain; charset=utf-8"
        assert r_llms.content == (REPO_ROOT / "llms.txt").read_bytes()

        for resp in (r_robots, r_sitemap, r_llms):
            assert "seo-route-test-token" not in resp.text
    finally:
        eng.close()


def test_llms_txt_four_way_byte_parity_and_web_index_metadata() -> None:
    root_llms = (REPO_ROOT / "llms.txt").read_bytes()
    web_llms = (REPO_ROOT / "web" / "public" / "llms.txt").read_bytes()
    site_llms = (SITE_DIR / "llms.txt").read_bytes()
    assert root_llms == web_llms, "Root llms.txt and web/public/llms.txt must be byte-for-byte identical."
    assert root_llms == site_llms, "Root llms.txt and site/llms.txt must be byte-for-byte identical."

    built_llms_path = REPO_ROOT / "src" / "figdock" / "static_ui" / "llms.txt"
    if built_llms_path.is_file():
        assert root_llms == built_llms_path.read_bytes(), (
            "Built src/figdock/static_ui/llms.txt must be byte-for-byte identical to root llms.txt."
        )

    html_text = (REPO_ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert f'<link rel="canonical" href="{PAGES_ORIGIN}" />' in html_text
    assert 'property="og:title"' in html_text
    assert 'property="og:description"' in html_text
    assert f'property="og:image" content="{PAGES_ORIGIN}og-card.png"' in html_text
    assert 'name="twitter:card" content="summary_large_image"' in html_text
    assert 'name="robots" content="index, follow"' in html_text

    m = re.search(r'<script\s+type="application/ld\+json">\s*(\{.*?\})\s*</script>', html_text, flags=re.DOTALL)
    assert m is not None, "Missing Schema.org JSON-LD block in web/index.html"
    payload = json.loads(m.group(1))
    assert payload["@context"] == "https://schema.org"
    types = {item["@type"] for item in payload["@graph"]}
    assert {"WebSite", "SoftwareApplication", "SoftwareSourceCode"}.issubset(types)
    assert "aggregateRating" not in m.group(1)


def test_github_pages_site_metadata_suite_links_and_clean_png_assets() -> None:
    site_html = (SITE_DIR / "index.html").read_text(encoding="utf-8")

    # 1. Same-origin SEO / Open Graph / Twitter Card metadata
    assert f'<link rel="canonical" href="{PAGES_ORIGIN}" />' in site_html
    assert 'name="robots" content="index, follow"' in site_html
    assert f'property="og:url" content="{PAGES_ORIGIN}"' in site_html
    assert f'property="og:image" content="{PAGES_ORIGIN}og-card.png"' in site_html
    assert 'property="og:image:width" content="1280"' in site_html
    assert 'property="og:image:height" content="640"' in site_html
    assert 'name="twitter:card" content="summary_large_image"' in site_html
    assert f'name="twitter:image" content="{PAGES_ORIGIN}og-card.png"' in site_html

    # 2. Schema.org JSON-LD @graph (WebSite + SoftwareApplication + SoftwareSourceCode, zero fabricated ratings)
    m = re.search(r'<script\s+type="application/ld\+json">\s*(\{.*?\})\s*</script>', site_html, flags=re.DOTALL)
    assert m is not None, "Missing Schema.org JSON-LD block in site/index.html"
    payload = json.loads(m.group(1))
    assert payload["@context"] == "https://schema.org"
    types = {item["@type"] for item in payload["@graph"]}
    assert {"WebSite", "SoftwareApplication", "SoftwareSourceCode"}.issubset(types)
    assert "aggregateRating" not in m.group(1)

    # 3. 4-suite cross-links (Pages + GitHub repos)
    for url in (
        "https://cihebiyql.github.io/figmol/",
        "https://cihebiyql.github.io/seqclone/",
        "https://cihebiyql.github.io/figdock/",
        "https://cihebiyql.github.io/assaylink/",
        "https://github.com/cihebiyql/figmol",
        "https://github.com/cihebiyql/seqclone",
        "https://github.com/cihebiyql/figdock",
        "https://github.com/cihebiyql/assaylink",
    ):
        assert url in site_html, f"Missing suite link in site/index.html: {url}"

    # 4. Honest static/PyPI/PowerShell hygiene & zero decorative thick border-left
    assert "pip install figdock" not in site_html
    assert not re.search(r"border-left\s*:\s*[2-9]px", site_html, flags=re.IGNORECASE)
    for pre_match in re.finditer(r'<pre class="cmd-pre"[^>]*>(.*?)</pre>', site_html, flags=re.DOTALL):
        assert "&&" not in pre_match.group(1), "Shell command snippets must be PowerShell 5.1 safe (no &&)."

    # 5. BibTeX title & author verbatim parity with CITATION.cff
    cff_text = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    cff_title = re.search(r'^title:\s*"(.*)"$', cff_text, flags=re.MULTILINE)
    assert cff_title is not None
    # HTML encodes & as &amp; inside <pre>
    expected_title_html = cff_title.group(1).replace("&", "&amp;")
    assert expected_title_html in site_html
    assert "Yu, Qiule and {FigDock Contributors}" in site_html

    # 6. Auxiliary static files (.nojekyll, robots.txt, sitemap.xml)
    assert (SITE_DIR / ".nojekyll").is_file()
    assert f"Sitemap: {PAGES_ORIGIN}sitemap.xml" in (SITE_DIR / "robots.txt").read_text(encoding="utf-8")
    sm_root = ET.fromstring((SITE_DIR / "sitemap.xml").read_text(encoding="utf-8"))
    sm_locs = [el.text for el in sm_root.iter() if el.tag.endswith("loc") and el.text]
    assert sm_locs == [PAGES_ORIGIN, f"{PAGES_ORIGIN}llms.txt"]

    # 7. og-card.png (1280x640) and 5 showcase screenshots: clean PNG chunks only (IHDR/IDAT/IEND)
    og_w, og_h, og_chunks = _read_png_ihdr_and_chunks(SITE_DIR / "og-card.png")
    assert (og_w, og_h) == (1280, 640)
    assert og_chunks == {"IHDR", "IDAT", "IEND"}, f"Unexpected metadata chunks in og-card.png: {og_chunks}"

    expected_assets = {
        "01-prep-receptor-ligands.png": (1440, 900),
        "02-pocket-3d-box.png": (1440, 900),
        "03-engines-job-ledger.png": (1440, 900),
        "04-posebusters-sar-calibration.png": (1440, 2222),
        "05-openfe-rbfe-handoff.png": (1440, 900),
    }
    for fname, dims in expected_assets.items():
        w, h, chunks = _read_png_ihdr_and_chunks(SITE_DIR / "assets" / fname)
        assert (w, h) == dims, f"Unexpected dimensions for site/assets/{fname}: {(w, h)}"
        assert chunks == {"IHDR", "IDAT", "IEND"}, f"Unexpected metadata chunks in site/assets/{fname}: {chunks}"
