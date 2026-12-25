"""Local-only FastAPI server hosting FigDock static UI & per-session isolated FigDockEngine pool.

Hardened security & concurrency standard (consistent with FigMOL Studio & SeqClone):
  - Strictly binds to `127.0.0.1` + `TrustedHostMiddleware` + strict same-origin CORS.
  - Constant-time header-only `X-FigDock-Token` verification (zero query-string token leakage).
  - Per-tab `X-FigDock-Session` LRU engine pool with `RLock` (zero cross-tab state bleed).
  - 25 MB JSON body cap & 50 MB structure upload cap + HTML-escaped `<meta name="figdock-token">` injection.
"""

from __future__ import annotations

import html
import secrets
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from figdock._version import __version__
from figdock.engine import BENCHMARK_CATALOG, FigDockEngine

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_JSON_BODY_BYTES = 25 * 1024 * 1024
STATIC_UI_DIR = Path(__file__).resolve().parent.parent / "static_ui"


class _SessionEnginePool:
    """Thread-safe LRU session pool isolating receptor/ligand/docking state across concurrent tabs."""

    def __init__(self, default_engine: FigDockEngine | None = None, max_sessions: int = 24) -> None:
        self._lock = threading.RLock()
        self._max_sessions = max_sessions
        self._pool: OrderedDict[str, FigDockEngine] = OrderedDict()
        if default_engine is not None:
            self._pool["default"] = default_engine

    def get(self, session_id: str | None) -> FigDockEngine:
        key = (session_id or "default").strip()[:64] or "default"
        with self._lock:
            if key in self._pool:
                self._pool.move_to_end(key)
                return self._pool[key]
            eng = FigDockEngine()
            self._pool[key] = eng
            while len(self._pool) > self._max_sessions:
                _, evicted = self._pool.popitem(last=False)
                evicted.close()
            return eng


class ReceptorPrepRequest(BaseModel):
    benchmark_id: str | None = None
    receptor_input: str | None = None
    ph: float = Field(default=7.4, ge=1.0, le=13.0)
    keep_chains: list[str] | None = None
    keep_metals: bool = True
    keep_cofactors: bool = True
    keep_bridge_waters: bool = False
    protonation_method: Literal["auto", "pdb2pqr", "hydride", "reduce"] = "auto"
    protonation_overrides: dict[str, str] | None = None
    flex_residues: list[str] | None = None


class LigandPrepRequest(BaseModel):
    smiles_text: str | None = Field(default=None, max_length=5_000_000)
    ligands: list[dict[str, str]] | None = Field(default=None, max_length=5000)
    ph: float = Field(default=7.4, ge=1.0, le=13.0)
    ph_window: float = Field(default=0.5, ge=0.0, le=3.0)
    enumerate_protonation: bool = True
    enumerate_tautomers: bool = True
    max_tautomers: int = Field(default=4, ge=1, le=16)
    enumerate_stereoisomers: bool = True
    max_stereoisomers: int = Field(default=8, ge=1, le=32)
    flexible_macrocycles: bool = True
    seed: int = 2026


class PocketRequest(BaseModel):
    mode: Literal["reference_ligand", "residue_selection", "manual", "blind"] = "reference_ligand"
    residue_selectors: str | None = None
    center: list[float] | None = None
    size: list[float] | None = None
    padding_a: float = Field(default=4.0, ge=0.5, le=20.0)
    min_size_a: float = Field(default=18.0, ge=8.0, le=40.0)
    top_k: int = Field(default=5, ge=1, le=12)


class DockSubmitRequest(BaseModel):
    engine: Literal["auto", "vina", "unidock", "boltz2", "chai1", "gnina_ext_cli"] = "vina"
    backend_mode: Literal["auto", "local", "remote_bundle"] = "auto"
    scoring: Literal["vina", "vinardo"] = "vina"
    exhaustiveness: int = Field(default=8, ge=1, le=64)
    num_modes: int = Field(default=9, ge=1, le=20)
    seed: int = 2026
    slurm_partition: str = "gpu"
    run_sync: bool = False


class ValidateRequest(BaseModel):
    hard_pb_gate: bool = True
    max_poses_to_bust: int = Field(default=20, ge=1, le=100)


class OpenFERequest(BaseModel):
    topology: Literal["mst", "star", "lomap"] = "mst"
    hub_ligand_id: str | None = None
    ligands: list[dict[str, str]] | None = Field(default=None, max_length=200)
    slurm_partition: str = "gpu"


class HandoffRequest(BaseModel):
    output_dir: str | None = None
    top_n: int = Field(default=20, ge=1, le=100)


def create_app(engine: FigDockEngine | None = None, session_token: str | None = None) -> FastAPI:
    pool = _SessionEnginePool(default_engine=engine)
    token = session_token or secrets.token_urlsafe(24)

    app = FastAPI(title="FigDock Local Server", version=__version__, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.pool = pool
    app.state.session_token = token

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-FigDock-Token", "X-FigDock-Session"],
    )

    def _token_matches(supplied: str) -> bool:
        return secrets.compare_digest(supplied.encode("utf-8"), token.encode("utf-8"))

    @app.middleware("http")
    async def enforce_local_token_and_size(request: Request, call_next):
        path = request.url.path
        if request.method != "OPTIONS" and path.startswith("/api/") and path != "/api/health":
            supplied = request.headers.get("x-figdock-token") or ""
            if not _token_matches(supplied):
                return JSONResponse(status_code=403, content={"detail": "Invalid or missing local session token."})
            cl = request.headers.get("content-length")
            limit = MAX_UPLOAD_BYTES if path == "/api/prep/receptor-upload" else MAX_JSON_BODY_BYTES
            if cl and cl.isdigit() and int(cl) > limit:
                return JSONResponse(status_code=413, content={"detail": "Request body exceeds local size limit."})
            # Also cap chunked / no-Content-Length bodies on JSON POSTs
            if request.method == "POST" and path != "/api/prep/receptor-upload" and not cl:
                body = await request.body()
                if len(body) > limit:
                    return JSONResponse(status_code=413, content={"detail": "Request body exceeds local size limit."})
        return await call_next(request)

    def _verify(x_figdock_token: str | None) -> None:
        if not _token_matches(x_figdock_token or ""):
            raise HTTPException(status_code=403, detail="Invalid or missing local session token.")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "version": __version__}

    @app.get("/api/engines")
    def engines(
        x_figdock_token: str | None = Header(default=None),
        x_figdock_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify(x_figdock_token)
        return pool.get(x_figdock_session).check_engines()

    @app.get("/api/benchmark/{benchmark_id}")
    def benchmark_info(
        benchmark_id: str,
        x_figdock_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify(x_figdock_token)
        key = benchmark_id.strip().upper()
        if key not in BENCHMARK_CATALOG:
            raise HTTPException(status_code=404, detail=f"Unknown benchmark {benchmark_id}")
        return {"id": key, **BENCHMARK_CATALOG[key]}

    @app.post("/api/prep/receptor")
    def prep_receptor_api(
        req: ReceptorPrepRequest,
        x_figdock_token: str | None = Header(default=None),
        x_figdock_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify(x_figdock_token)
        try:
            return pool.get(x_figdock_session).run_prepare_receptor(
                benchmark_id=req.benchmark_id,
                receptor_input=req.receptor_input,
                ph=req.ph,
                keep_chains=req.keep_chains,
                keep_metals=req.keep_metals,
                keep_cofactors=req.keep_cofactors,
                keep_bridge_waters=req.keep_bridge_waters,
                protonation_method=req.protonation_method,
                protonation_overrides=req.protonation_overrides,
                flex_residues=req.flex_residues,
                enforce_jail=True,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/prep/receptor-upload")
    async def prep_receptor_upload(
        file: UploadFile = File(...),
        ph: float = Form(default=7.4),
        keep_metals: bool = Form(default=True),
        keep_cofactors: bool = Form(default=True),
        x_figdock_token: str | None = Header(default=None),
        x_figdock_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify(x_figdock_token)
        raw = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded structure exceeds 50 MB cap.")
        try:
            return pool.get(x_figdock_session).run_prepare_receptor(
                uploaded_bytes=raw,
                uploaded_filename=file.filename or "receptor.cif",
                ph=ph,
                keep_metals=keep_metals,
                keep_cofactors=keep_cofactors,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/prep/ligands")
    def prep_ligands_api(
        req: LigandPrepRequest,
        x_figdock_token: str | None = Header(default=None),
        x_figdock_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify(x_figdock_token)
        try:
            return pool.get(x_figdock_session).run_prepare_ligands(
                smiles_text=req.smiles_text,
                ligands=req.ligands,
                ph=req.ph,
                ph_window=req.ph_window,
                enumerate_protonation=req.enumerate_protonation,
                enumerate_tautomers=req.enumerate_tautomers,
                max_tautomers=req.max_tautomers,
                enumerate_stereoisomers=req.enumerate_stereoisomers,
                max_stereoisomers=req.max_stereoisomers,
                flexible_macrocycles=req.flexible_macrocycles,
                seed=req.seed,
                enforce_jail=True,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/pocket/define")
    def define_pocket_api(
        req: PocketRequest,
        x_figdock_token: str | None = Header(default=None),
        x_figdock_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify(x_figdock_token)
        try:
            return pool.get(x_figdock_session).define_pocket(
                mode=req.mode,
                residue_selectors=req.residue_selectors,
                center=req.center,
                size=req.size,
                padding_a=req.padding_a,
                min_size_a=req.min_size_a,
                top_k=req.top_k,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/preview/coords")
    def preview_coords_api(
        x_figdock_token: str | None = Header(default=None),
        x_figdock_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify(x_figdock_token)
        return pool.get(x_figdock_session).get_preview_coordinates()

    @app.post("/api/jobs/dock")
    def submit_dock_api(
        req: DockSubmitRequest,
        x_figdock_token: str | None = Header(default=None),
        x_figdock_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify(x_figdock_token)
        try:
            return pool.get(x_figdock_session).submit_docking_job(
                engine=req.engine,
                backend_mode=req.backend_mode,
                scoring=req.scoring,
                exhaustiveness=req.exhaustiveness,
                num_modes=req.num_modes,
                seed=req.seed,
                slurm_partition=req.slurm_partition,
                run_sync=req.run_sync,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/jobs")
    def list_jobs_api(
        x_figdock_token: str | None = Header(default=None),
        x_figdock_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify(x_figdock_token)
        recs = pool.get(x_figdock_session).job_store.list_jobs(limit=50)
        return {"jobs": [r.to_dict() for r in recs]}

    @app.get("/api/jobs/{job_id}")
    def get_job_api(
        job_id: str,
        x_figdock_token: str | None = Header(default=None),
        x_figdock_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify(x_figdock_token)
        rec = pool.get(x_figdock_session).job_store.get_job(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Job `{job_id}` not found.")
        return rec.to_dict()

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job_api(
        job_id: str,
        x_figdock_token: str | None = Header(default=None),
        x_figdock_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify(x_figdock_token)
        rec = pool.get(x_figdock_session).job_store.cancel_job(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Job `{job_id}` not found.")
        return rec.to_dict()

    @app.post("/api/validate/rank")
    def validate_rank_api(
        req: ValidateRequest,
        x_figdock_token: str | None = Header(default=None),
        x_figdock_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify(x_figdock_token)
        try:
            return pool.get(x_figdock_session).run_validate_and_rank(
                hard_pb_gate=req.hard_pb_gate,
                max_poses_to_bust=req.max_poses_to_bust,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/openfe/export")
    def openfe_export_api(
        req: OpenFERequest,
        x_figdock_token: str | None = Header(default=None),
        x_figdock_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify(x_figdock_token)
        try:
            return pool.get(x_figdock_session).run_openfe_export(
                topology=req.topology,
                hub_ligand_id=req.hub_ligand_id,
                ligands=req.ligands,
                slurm_partition=req.slurm_partition,
                enforce_jail=True,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/handoff/figmol")
    def handoff_figmol_api(
        req: HandoffRequest,
        x_figdock_token: str | None = Header(default=None),
        x_figdock_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _verify(x_figdock_token)
        try:
            return pool.get(x_figdock_session).run_export_figmol_bundle(
                output_dir=req.output_dir,
                top_n=req.top_n,
                enforce_jail=True,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    assets_dir = STATIC_UI_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        index_file = STATIC_UI_DIR / "index.html"
        if not index_file.exists():
            return HTMLResponse(
                "<html><body><h2>FigDock frontend not built yet.</h2><p>Run <code>npm run build</code> inside <code>web/</code>.</p></body></html>",
                status_code=503,
            )
        raw_html = index_file.read_text(encoding="utf-8")
        safe_tok = html.escape(token, quote=True)
        meta = f'<meta name="figdock-token" content="{safe_tok}" />'
        return HTMLResponse(raw_html.replace("</head>", f"  {meta}\n  </head>", 1))

    return app
