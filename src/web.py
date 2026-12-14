"""Starlette web API and HTML frontend server for the Academic Citation & Link Audit Agent."""

from __future__ import annotations

import os
import tempfile
import time
from collections import defaultdict, deque
from pathlib import Path

from starlette.applications import Starlette
from starlette.datastructures import UploadFile
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

from src.agent import CitationAuditAgent, build_llm_model
from src.parser import parse_document
from src.reporter import render_markdown_report

STATIC_DIR = Path(__file__).parent / "static"
ALLOWED_EXTENSIONS = {".pdf", ".tex", ".md", ".markdown", ".txt"}

DEFAULT_CORS_ORIGINS = [
    "https://nathan00yiu.github.io",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "null",  # allows local file:// testing
]

# Simple in-memory sliding-window rate limiter per client IP
_REQUEST_LOG: dict[str, deque[float]] = defaultdict(deque)


def _get_cors_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "").strip()
    if not raw:
        return DEFAULT_CORS_ORIGINS
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def _max_upload_bytes() -> int:
    mb = float(os.getenv("MAX_UPLOAD_MB", "15"))
    return int(mb * 1024 * 1024)


def _rate_limit_per_minute() -> int:
    return int(os.getenv("RATE_LIMIT_PER_MINUTE", "10"))


def _allow_server_llm() -> bool:
    return os.getenv("ALLOW_SERVER_LLM", "true").strip().lower() in {"1", "true", "yes", "on"}


def _check_rate_limit(client_ip: str) -> bool:
    limit = _rate_limit_per_minute()
    if limit <= 0:
        return True
    now = time.monotonic()
    window = _REQUEST_LOG[client_ip]
    while window and (now - window[0]) > 60.0:
        window.popleft()
    if len(window) >= limit:
        return False
    window.append(now)
    return True


async def index_page(request: Request) -> HTMLResponse:
    """Serve the drag-and-drop HTML audit platform."""
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


async def health_check(request: Request) -> JSONResponse:
    """Health check endpoint reporting server readiness and LLM availability."""
    server_llm = _allow_server_llm() and (build_llm_model() is not None)
    return JSONResponse(
        {
            "status": "ok",
            "server_llm_enabled": server_llm,
            "max_upload_mb": float(os.getenv("MAX_UPLOAD_MB", "15")),
        }
    )


async def audit_upload(request: Request) -> JSONResponse:
    """Accept an uploaded paper (.pdf, .tex, .md, .txt) and optional .bib, then return audit JSON."""
    client_ip = request.headers.get("x-forwarded-for", "").split(",")[0].strip() or (
        request.client.host if request.client else "unknown"
    )
    if not _check_rate_limit(client_ip):
        return JSONResponse(
            {"error": "Rate limit exceeded. Please wait a minute before trying again."},
            status_code=429,
        )

    form = await request.form()
    uploaded = form.get("file")
    if not isinstance(uploaded, UploadFile) or not uploaded.filename:
        return JSONResponse({"error": "No paper file uploaded."}, status_code=400)

    suffix = Path(uploaded.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        return JSONResponse(
            {
                "error": (
                    f"Unsupported file type '{suffix}'. "
                    "Please upload a .pdf, .tex, .md, or .txt file."
                )
            },
            status_code=400,
        )

    paper_bytes = await uploaded.read()
    max_bytes = _max_upload_bytes()
    if len(paper_bytes) > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        return JSONResponse(
            {"error": f"File exceeds the {max_mb:.1f} MB upload limit."},
            status_code=413,
        )

    use_llm = str(form.get("use_llm", "false")).strip().lower() in {"1", "true", "yes", "on"}
    refs_only = str(form.get("refs_only", "false")).strip().lower() in {"1", "true", "yes", "on"}

    user_api_key = str(form.get("llm_api_key", "")).strip() or None
    user_base_url = str(form.get("llm_base_url", "")).strip() or None
    user_model_name = str(form.get("llm_model", "")).strip() or None

    llm_model = None
    if use_llm:
        if user_api_key:
            llm_model = build_llm_model(
                base_url=user_base_url,
                api_key=user_api_key,
                model_name=user_model_name,
            )
        elif _allow_server_llm():
            llm_model = build_llm_model(
                base_url=user_base_url,
                model_name=user_model_name,
            )

    bib_upload = form.get("bib_file")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        paper_path = tmp_path / Path(uploaded.filename).name
        paper_path.write_bytes(paper_bytes)

        bib_path: Path | None = None
        if isinstance(bib_upload, UploadFile) and bib_upload.filename:
            bib_bytes = await bib_upload.read()
            if len(bib_bytes) > max_bytes:
                return JSONResponse({"error": "BibTeX file exceeds upload limit."}, status_code=413)
            bib_path = tmp_path / Path(bib_upload.filename).name
            bib_path.write_bytes(bib_bytes)

        try:
            doc = parse_document(paper_path, bib_path=bib_path, refs_only=refs_only)
            agent = CitationAuditAgent(model=llm_model, enable_llm=(llm_model is not None))
            report = await agent.audit_document(doc, refs_only=refs_only)
        except Exception as exc:
            return JSONResponse({"error": f"Audit failed: {exc}"}, status_code=500)

    payload = report.model_dump(mode="json")
    payload["markdown_report"] = render_markdown_report(report)
    return JSONResponse(payload)


def create_app() -> Starlette:
    """Create and configure the Starlette ASGI application."""
    routes = [
        Route("/", index_page, methods=["GET"]),
        Route("/api/health", health_check, methods=["GET"]),
        Route("/api/audit", audit_upload, methods=["POST"]),
    ]
    middleware = [
        Middleware(
            CORSMiddleware,
            allow_origins=_get_cors_origins(),
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
        )
    ]
    return Starlette(routes=routes, middleware=middleware)


app = create_app()
