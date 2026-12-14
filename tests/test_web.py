"""Unit tests for the Starlette HTML platform and /api/audit endpoint."""

from __future__ import annotations

import httpx
import respx
from starlette.testclient import TestClient

from src.web import app


def test_index_and_health() -> None:
    client = TestClient(app)
    res_health = client.get("/api/health")
    assert res_health.status_code == 200
    assert res_health.json() == {"status": "ok"}

    res_index = client.get("/")
    assert res_index.status_code == 200
    assert "Drag &amp; drop your paper here" in res_index.text


def test_audit_upload_rejects_unsupported_extension() -> None:
    client = TestClient(app)
    resp = client.post(
        "/api/audit",
        files={"file": ("bad.exe", b"binary", "application/octet-stream")},
    )
    assert resp.status_code == 400
    assert "Unsupported file type" in resp.json()["error"]


@respx.mock
def test_audit_upload_detects_broken_and_missing_links() -> None:
    respx.head("https://broken.example.org/404").mock(return_value=httpx.Response(404))
    respx.get("https://broken.example.org/404").mock(return_value=httpx.Response(404))

    def openalex_handler(request: httpx.Request) -> httpx.Response:
        search = request.url.params.get("search", "")
        if "Missing Link Study" in search:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "title": "Missing Link Study",
                            "publication_year": 2022,
                            "doi": "https://doi.org/10.1234/missing",
                            "authorships": [{"author": {"display_name": "Alice Smith"}}],
                            "open_access": {"oa_url": "https://example.org/oa.pdf"},
                        }
                    ]
                },
            )
        return httpx.Response(200, json={"results": []})

    respx.get(url__startswith="https://api.openalex.org/works").mock(side_effect=openalex_handler)
    respx.get(url__startswith="https://api.crossref.org/works").mock(
        return_value=httpx.Response(200, json={"message": {"items": []}})
    )

    md_bytes = (
        b"# Test Paper\n\n"
        b"## Intro\nWe cite [1] and [2].\n\n"
        b"## References\n"
        b"[1] Doe, J. (2020). Broken Link Study. ICML. https://broken.example.org/404\n"
        b"[2] Smith, A. (2022). Missing Link Study. ACL.\n"
    )

    client = TestClient(app)
    resp = client.post(
        "/api/audit",
        files={"file": ("paper.md", md_bytes, "text/markdown")},
        data={"use_llm": "false", "refs_only": "true"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["summary"]["total_inline_citations"] == 0
    categories = {f["category"] for f in data["findings"]}
    assert "broken_link" in categories
    assert "missing_link" in categories
    assert "missing_citation" not in categories
    assert "## Findings by Severity" in data["markdown_report"]
