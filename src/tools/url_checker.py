"""Async URL and DOI reachability checker with HEAD->GET fallback and soft-404 detection."""

from __future__ import annotations

import re

import httpx

from src.models import UrlCheckResult

SOFT_404_PATTERNS = (
    re.compile(r"\bpage\s+not\s+found\b", re.IGNORECASE),
    re.compile(r"\b404\s+(?:error|not\s+found)\b", re.IGNORECASE),
    re.compile(r"\bdoi\s+not\s+found\b", re.IGNORECASE),
    re.compile(r"\bthis\s+doi\s+cannot\s+be\s+found\b", re.IGNORECASE),
    re.compile(r"\barticle\s+(?:not|could\s+not\s+be)\s+found\b", re.IGNORECASE),
    re.compile(r"\bdocument\s+not\s+found\b", re.IGNORECASE),
    re.compile(r"\bresource\s+not\s+found\b", re.IGNORECASE),
)

DEFAULT_USER_AGENT = "CitationAuditAgent/0.1 (+https://github.com/citation-audit-agent)"


def normalize_url_or_doi(raw: str) -> tuple[str, bool]:
    """Normalize a raw URL or bare DOI into an HTTPS URL and return (url, is_doi)."""
    stripped = raw.strip()
    if stripped.startswith("10."):
        return f"https://doi.org/{stripped}", True
    is_doi = bool(re.match(r"^https?://(?:dx\.)?doi\.org/", stripped, re.IGNORECASE))
    return stripped, is_doi


def _detect_soft_404(text: str) -> bool:
    sample = text[:8192]
    return any(pattern.search(sample) for pattern in SOFT_404_PATTERNS)


async def check_url(
    url: str,
    *,
    client: httpx.AsyncClient | None = None,
    timeout: float = 10.0,
) -> UrlCheckResult:
    """Check reachability of a URL or DOI using async httpx.

    Performs a HEAD request first and falls back to GET when HEAD is rejected
    or when HTML content must be inspected for soft-404s.
    """
    target_url, is_doi = normalize_url_or_doi(url)
    headers = {"User-Agent": DEFAULT_USER_AGENT, "Accept": "text/html,application/json,*/*"}

    owns_client = client is None
    if owns_client:
        client = httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=True,
            headers=headers,
        )

    try:
        response: httpx.Response | None = None
        try:
            response = await client.head(target_url, follow_redirects=True, timeout=timeout)
        except httpx.HTTPError:
            response = None

        # Fall back to GET if HEAD failed, returned non-2xx/3xx, or is an HTML/DOI page
        # that needs soft-404 inspection.
        need_get = (
            response is None
            or response.status_code in {400, 403, 404, 405, 501}
            or (200 <= response.status_code < 300 and is_doi)
            or (
                200 <= response.status_code < 300
                and "text/html" in response.headers.get("content-type", "").lower()
            )
        )

        if need_get:
            response = await client.get(target_url, follow_redirects=True, timeout=timeout)

        assert response is not None
        redirect_chain = [str(r.url) for r in response.history]
        final_url = str(response.url)
        status = response.status_code

        soft_404 = False
        if 200 <= status < 400 and response.request.method == "GET":
            ctype = response.headers.get("content-type", "").lower()
            if "text" in ctype or "html" in ctype or not ctype:
                soft_404 = _detect_soft_404(response.text)

        reachable = (200 <= status < 400) and not soft_404
        error = None
        if soft_404:
            error = "Soft-404 detected in response body"
        elif status == 403 and is_doi:
            # Publishers (e.g. MDPI, Taylor & Francis, Elsevier) often block automated
            # clients with HTTP 403 after doi.org redirects. Verify via DOI Handle API.
            doi_suffix = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", target_url, flags=re.IGNORECASE)
            try:
                handle_resp = await client.get(
                    f"https://doi.org/api/handles/{doi_suffix}",
                    timeout=timeout,
                )
                if handle_resp.status_code == 200 and handle_resp.json().get("responseCode") == 1:
                    reachable = True
                    error = None
                else:
                    error = f"HTTP {status} (DOI handle unverified)"
            except Exception:
                error = f"HTTP {status}"
        elif status >= 400:
            error = f"HTTP {status}"

        return UrlCheckResult(
            url=target_url,
            final_url=final_url,
            reachable=reachable,
            status_code=status,
            is_doi=is_doi,
            soft_404=soft_404,
            error=error,
            redirect_chain=redirect_chain,
        )
    except httpx.TimeoutException:
        return UrlCheckResult(
            url=target_url,
            reachable=False,
            is_doi=is_doi,
            error=f"Request timed out after {timeout}s",
        )
    except httpx.HTTPError as exc:
        return UrlCheckResult(
            url=target_url,
            reachable=False,
            is_doi=is_doi,
            error=str(exc),
        )
    finally:
        if owns_client and client is not None:
            await client.aclose()
