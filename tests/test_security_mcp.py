"""Security, FastAPI sandbox, multi-session isolation, path/dotfile protection, CLI & 14-tool MCP tests."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from figdock.cli import app as cli_app
from figdock.engine import FigDockEngine
from figdock.mcp_server import server as mcp_srv
from figdock.security import (
    ensure_online,
    resolve_executable,
    sanitize_csv_cell,
    validate_safe_path,
)
from figdock.server.app import create_app


def test_security_blocks_dotfiles_system_dirs_and_shell_metachars(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Block hidden dotfiles / .ssh / .env
    with pytest.raises(PermissionError):
        validate_safe_path(tmp_path / ".env")
    with pytest.raises(PermissionError):
        validate_safe_path(tmp_path / ".ssh" / "id_rsa")
    with pytest.raises(PermissionError):
        validate_safe_path(tmp_path / ".secret_dir" / "out.cif", allow_dir=False)

    # 2. Block workspace escape when base_dir is set
    outside = tmp_path.parent / "escaped.cif"
    with pytest.raises(PermissionError):
        validate_safe_path(outside, base_dir=tmp_path)

    # P1-16 regression: legitimate user path containing 'sam' or 'etc' subfolder MUST NOT be false-positived!
    sam_ok = validate_safe_path(tmp_path / "sam" / "etc_configs" / "lig.sdf", allow_dir=False)
    assert sam_ok.name == "lig.sdf"

    # P1-15 regression: strict_name rejects shell metacharacters in filename
    with pytest.raises(ValueError, match="metacharacters"):
        validate_safe_path(tmp_path / "lig;whoami.pdbqt", strict_name=True)

    # 3. Reject shell metacharacters in executable lookup
    assert resolve_executable(["vina; calc.exe", "vina | whoami", "vina && dir"]) is None

    # P1-12/P1-17 regression: run_safe_subprocess MUST NOT deadlock on >200 KB stdout AND enforces max_output_bytes cap!
    import sys

    from figdock.jobs.store import JobStore
    from figdock.security import run_safe_subprocess

    proc = run_safe_subprocess([sys.executable, "-c", "print('X' * 220000)"], timeout_s=10)
    assert proc.returncode == 0
    assert len(proc.stdout.strip()) == 220000

    proc_cap = run_safe_subprocess([sys.executable, "-c", "print('Y' * 50000)"], timeout_s=10, max_output_bytes=1024)
    assert proc_cap.returncode == 0
    assert "truncated" in proc_cap.stdout and len(proc_cap.stdout) < 2048

    # Codex P1-14 regression: atomic JobStore cancel-vs-done race guard!
    js = JobStore(db_path=tmp_path / "race.sqlite", max_workers=1)
    try:
        jr = js.create_job(job_type="dock_vina", engine_name="vina", status="running")
        js.cancel_job(jr.job_id)
        after = js.update_job(jr.job_id, status="done", progress=100.0, respect_canceled=True)
        assert after is not None and after.status == "canceled"
    finally:
        js.shutdown()

    # 4. Enforce offline mode strictly
    monkeypatch.setenv("FIGDOCK_OFFLINE", "1")
    with pytest.raises(PermissionError, match="offline"):
        ensure_online("fetch RCSB PDB 1M17")

    # 5. CSV formula neutralization preserves numeric negatives while quoting formulas
    assert sanitize_csv_cell("=HYPERLINK(\"http://evil\")").startswith("'")
    assert sanitize_csv_cell("+cmd|' /C calc'!A0").startswith("'")
    assert sanitize_csv_cell("@SUM(1+1)").startswith("'")
    assert sanitize_csv_cell("-9.42") == "-9.42"
    assert sanitize_csv_cell(-9.42) == "-9.42"


def test_zero_shell_true_across_entire_figdock_source() -> None:
    """AST-verify zero shell=True, os.system, os.popen, or subprocess.getoutput calls across src/figdock."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "figdock"
    hits: list[str] = []
    for py_file in src_root.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8", errors="replace"), filename=str(py_file))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            for kw in node.keywords:
                if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    hits.append(f"{py_file}:{node.lineno} shell=True")
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.value.id == "os" and node.func.attr in ("system", "popen"):
                    hits.append(f"{py_file}:{node.lineno} os.{node.func.attr}()")
                if node.func.value.id == "subprocess" and node.func.attr in ("getoutput", "getstatusoutput"):
                    hits.append(f"{py_file}:{node.lineno} subprocess.{node.func.attr}()")
    assert not hits, f"Forbidden shell execution found in: {hits}"


def test_fastapi_token_auth_session_isolation_and_size_limit(tmp_path: Path) -> None:
    eng = FigDockEngine(work_dir=tmp_path / "default_ws")
    app = create_app(engine=eng, session_token="test-secret-token-12345")
    client = TestClient(app)

    try:
        # Health is unauthenticated
        assert client.get("/api/health").status_code == 200

        # Missing or wrong token MUST be 403; query-string token MUST NOT bypass header check!
        assert client.get("/api/engines").status_code == 403
        assert client.get("/api/engines?token=test-secret-token-12345").status_code == 403
        assert client.get("/api/engines", headers={"X-FigDock-Token": "wrong"}).status_code == 403

        # Valid header token succeeds
        hdr_a = {"X-FigDock-Token": "test-secret-token-12345", "X-FigDock-Session": "tab-alpha"}
        hdr_b = {"X-FigDock-Token": "test-secret-token-12345", "X-FigDock-Session": "tab-beta"}
        r_eng = client.get("/api/engines", headers=hdr_a)
        assert r_eng.status_code == 200
        assert "vina" in r_eng.json()["engines"]

        # Security headers present on responses (Codex P2)
        assert r_eng.headers.get("x-content-type-options") == "nosniff"
        assert r_eng.headers.get("cache-control") == "no-store"
        assert "default-src" in (r_eng.headers.get("content-security-policy") or "")

        # Malformed Content-Length rejected with 400 (Codex P2)
        r_bad_cl = client.post(
            "/api/prep/ligands",
            headers={**hdr_a, "Content-Length": "not-a-number"},
            content=b'{"smiles_text":"CCO"}',
        )
        assert r_bad_cl.status_code == 400

        # Codex P1-21: negative manual box rejected cleanly!
        r_neg_box = client.post(
            "/api/pocket/define",
            headers=hdr_a,
            json={"mode": "manual", "center": [0, 0, 0], "size": [-1, 20, 20]},
        )
        assert r_neg_box.status_code == 422

        # Codex P1-15: 64-char identical prefix session IDs MUST NOT collide!
        prefix64 = "s" * 64
        hdr_p1 = {"X-FigDock-Token": "test-secret-token-12345", "X-FigDock-Session": prefix64 + "_one"}
        hdr_p2 = {"X-FigDock-Token": "test-secret-token-12345", "X-FigDock-Session": prefix64 + "_two"}
        assert client.post("/api/prep/receptor", headers=hdr_p1, json={"benchmark_id": "3HTB", "ph": 7.4}).status_code == 200
        assert client.get("/api/preview/coords", headers=hdr_p1).json()["has_receptor"] is True
        assert client.get("/api/preview/coords", headers=hdr_p2).json()["has_receptor"] is False

        # Oversized Content-Length rejected with 413
        r_big = client.post(
            "/api/prep/ligands",
            headers={**hdr_a, "Content-Length": str(30 * 1024 * 1024)},
            json={"smiles_text": "CCO ethanol"},
        )
        assert r_big.status_code == 413

        # Per-tab session isolation: prep receptor in tab-alpha MUST NOT leak into tab-beta!
        r_prep_a = client.post("/api/prep/receptor", headers=hdr_a, json={"benchmark_id": "3HTB", "ph": 7.4})
        assert r_prep_a.status_code == 200
        assert client.get("/api/preview/coords", headers=hdr_a).json()["has_receptor"] is True
        assert client.get("/api/preview/coords", headers=hdr_b).json()["has_receptor"] is False

        # P1-14 regression: API output_dir escaping session workspace MUST be rejected with strict 403!
        r_esc = client.post(
            "/api/handoff/figmol",
            headers=hdr_a,
            json={"output_dir": str(tmp_path.parent / "outside_escape_dir")},
        )
        assert r_esc.status_code == 403

        # Index HTML injects meta token cleanly
        idx = client.get("/")
        assert idx.status_code in (200, 503)
        if idx.status_code == 200:
            assert 'name="figdock-token"' in idx.text

        # Claude Slice B P1-3 & P2-20 regressions: hard session-pool ceiling (503 when all busy) + forward-slash Windows path sanitization
        from fastapi import HTTPException

        from figdock.server.app import _sanitize_error_detail, _SessionEnginePool

        assert "C:/work" not in _sanitize_error_detail(ValueError("bad file C:/work/secret/lig.sdf"))
        small_pool = _SessionEnginePool(max_sessions=1)
        try:
            for si in range(3):
                e_busy = small_pool.get(f"busy-session-{si}")
                e_busy.job_store.create_job(job_type="dock_vina", engine_name="vina", status="running")
            with pytest.raises(HTTPException) as exc_info:
                small_pool.get("busy-session-overflow")
            assert exc_info.value.status_code == 503
        finally:
            for e_clean in list(small_pool._pool.values()):
                e_clean.close()
    finally:
        eng.close()


def test_cli_and_mcp_14_tools_contract(tmp_path: Path) -> None:
    runner = CliRunner()
    res_ver = runner.invoke(cli_app, ["version"])
    assert res_ver.exit_code == 0
    assert "figdock" in res_ver.stdout

    res_eng = runner.invoke(cli_app, ["engines", "--json"])
    assert res_eng.exit_code == 0
    parsed = json.loads(res_eng.stdout)
    assert set(parsed["engines"].keys()) == {"vina", "unidock", "boltz2", "chai1", "gnina_ext_cli"}

    # Verify MCP server registers all 16 tools and executes cleanly with path protection
    tool_names = {t.name for t in mcp_srv.mcp._tool_manager.list_tools()}
    expected = {
        "check_engines",
        "prepare_receptor",
        "prepare_ligands",
        "define_pocket_box",
        "detect_pockets",
        "submit_docking_job",
        "get_job_status",
        "list_jobs",
        "cancel_job",
        "validate_poses",
        "rank_consensus",
        "export_openfe_network",
        "calibrate_sar",
        "collect_remote_bundle",
        "export_figmol_bundle",
        "export_report",
    }
    assert len(expected) == 16
    assert tool_names == expected

    # Test live MCP tool calls on isolated workspace
    mcp_srv._ENGINE = FigDockEngine(work_dir=tmp_path / "mcp_ws")
    try:
        eng_json = json.loads(mcp_srv.check_engines())
        assert "vina" in eng_json["engines"]

        # Dotfile output path MUST be blocked by MCP tool
        with pytest.raises(PermissionError):
            mcp_srv.prepare_receptor(benchmark_id="3HTB", output_dir=str(tmp_path / ".hidden_out"))

        # Codex P1-20: MCP enforces parameter caps matching HTTP API!
        with pytest.raises(ValueError, match="exhaustiveness"):
            mcp_srv.submit_docking_job(exhaustiveness=999)
        with pytest.raises(ValueError, match="Box sizes"):
            mcp_srv.define_pocket_box(mode="manual", center_x=0.0, center_y=0.0, center_z=0.0, size_x=-5.0)

        prep_r = json.loads(mcp_srv.prepare_receptor(benchmark_id="3HTB", ph=7.4))
        assert prep_r["meeko_valid_monomers"] >= 150
        prep_l = json.loads(mcp_srv.prepare_ligands(smiles_text="CCCc1ccccc1O JZ4\nCCCc1ccc(F)cc1O JZ4_F"))
        assert prep_l["prepared_variants_count"] >= 2
        ofe = json.loads(mcp_srv.export_openfe_network(topology="mst_cycle_closure"))
        assert len(ofe["nodes"]) >= 2
        sar = json.loads(
            mcp_srv.calibrate_sar(
                assay_text="ligand_id,kd_nm,vina_kcal_mol\nA,50,-9.5\nB,200,-8.3\nC,1500,-6.7\nD,8000,-5.4\n",
                allow_embedded_fallback=True,
            )
        )
        assert sar["matched_count"] == 4
        assert sar["statistics"]["spearman_rho"] == pytest.approx(1.0)
    finally:
        mcp_srv._ENGINE.close()
        mcp_srv._ENGINE = None
