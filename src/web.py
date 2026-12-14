"""Starlette web API and HTML frontend server for the Academic Citation & Link Audit Agent."""

from __future__ import annotations

import tempfile
from pathlib import Path

from starlette.applications import Starlette
from starlette.datastructures import UploadFile
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

from src.agent import CitationAuditAgent
from src.parser import parse_document
from src.reporter import render_markdown_report

STATIC_DIR = Path(__file__).parent / "static"
ALLOWED_EXTENSIONS = {".pdf", ".tex", ".md", ".markdown", ".txt"}


async def index_page(request: Request) -> HTMLResponse:
    """Serve the drag-and-drop HTML audit platform."""
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


async def health_check(request: Request) -> JSONResponse:
    """Simple health check endpoint."""
    return JSONResponse({"status": "ok"})


async def audit_upload(request: Request) -> JSONResponse:
    """Accept an uploaded paper (.pdf, .tex, .md, .txt) and optional .bib, then return audit JSON."""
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

    use_llm_raw = str(form.get("use_llm", "false")).strip().lower()
    use_llm = use_llm_raw in {"1", "true", "yes", "on"}
    refs_only_raw = str(form.get("refs_only", "false")).strip().lower()
    refs_only = refs_only_raw in {"1", "true", "yes", "on"}

    bib_upload = form.get("bib_file")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        paper_path = tmp_path / Path(uploaded.filename).name
        paper_path.write_bytes(await uploaded.read())

        bib_path: Path | None = None
        if isinstance(bib_upload, UploadFile) and bib_upload.filename:
            bib_path = tmp_path / Path(bib_upload.filename).name
            bib_path.write_bytes(await bib_upload.read())

        try:
            doc = parse_document(paper_path, bib_path=bib_path, refs_only=refs_only)
            agent = CitationAuditAgent(enable_llm=use_llm)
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
            allow_origins=["*"],
            allow_methods=["*"],
            allow_headers=["*"],
        )
    ]
    return Starlette(routes=routes, middleware=middleware)


app = create_app()
