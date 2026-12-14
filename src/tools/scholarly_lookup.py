"""OpenAlex and CrossRef scholarly metadata lookup with SQLite caching and rate-limit backoff."""

from __future__ import annotations

import asyncio
import difflib
import hashlib
import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any

import httpx

from src.models import ScholarlyLookupResult, ScholarlyWork

OPENALEX_API = "https://api.openalex.org/works"
CROSSREF_API = "https://api.crossref.org/works"
DEFAULT_CACHE_PATH = Path(".cache/scholarly_cache.db")


def _polite_headers() -> dict[str, str]:
    mailto = os.getenv("SCHOLARLY_MAILTO", "citation-audit@example.com")
    return {
        "User-Agent": f"CitationAuditAgent/0.1 (mailto:{mailto})",
        "Accept": "application/json",
    }


class ScholarlyCache:
    """Lightweight SQLite cache for OpenAlex and CrossRef lookup results."""

    def __init__(self, db_path: str | Path = DEFAULT_CACHE_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scholarly_cache (
                    cache_key TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.commit()

    @staticmethod
    def make_key(
        title: str | None,
        authors: list[str] | None,
        year: int | None,
        doi: str | None,
    ) -> str:
        raw = json.dumps(
            {
                "v": 4,
                "title": (title or "").strip().lower(),
                "authors": [a.strip().lower() for a in (authors or [])],
                "year": year,
                "doi": (doi or "").strip().lower(),
            },
            sort_keys=True,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> ScholarlyLookupResult | None:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT payload FROM scholarly_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
        if not row:
            return None
        result = ScholarlyLookupResult.model_validate_json(row[0])
        result.cached = True
        return result

    def set(self, key: str, result: ScholarlyLookupResult) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO scholarly_cache (cache_key, payload)
                VALUES (?, ?)
                """,
                (key, result.model_dump_json()),
            )
            conn.commit()


async def _get_with_backoff(
    client: httpx.AsyncClient,
    url: str,
    params: dict[str, Any] | None = None,
    max_retries: int = 3,
) -> httpx.Response | None:
    """Perform GET with exponential backoff on 429/503 responses."""
    delay = 1.0
    for attempt in range(max_retries):
        try:
            resp = await client.get(url, params=params, headers=_polite_headers(), timeout=12.0)
            if resp.status_code in {429, 503} and attempt < max_retries - 1:
                retry_after = resp.headers.get("Retry-After")
                wait = float(retry_after) if retry_after and retry_after.isdigit() else delay
                await asyncio.sleep(min(wait, 10.0))
                delay *= 2
                continue
            return resp
        except httpx.HTTPError:
            if attempt < max_retries - 1:
                await asyncio.sleep(delay)
                delay *= 2
                continue
            return None
    return None


def _reconstruct_openalex_abstract(inverted_index: dict[str, list[int]] | None) -> str | None:
    if not inverted_index:
        return None
    positions: dict[int, str] = {}
    for word, idxs in inverted_index.items():
        for idx in idxs:
            positions[idx] = word
    if not positions:
        return None
    return " ".join(positions[i] for i in sorted(positions))


def _strip_jats(text: str | None) -> str | None:
    if not text:
        return None
    cleaned = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", cleaned).strip() or None


def _normalize_doi(doi: str | None) -> str | None:
    if not doi:
        return None
    cleaned = doi.strip()
    cleaned = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", cleaned, flags=re.IGNORECASE)
    return cleaned.lower() or None


def _score_candidate(
    work: ScholarlyWork,
    query_title: str | None,
    query_authors: list[str] | None,
    query_year: int | None,
    query_doi: str | None,
) -> float:
    if query_doi and work.doi and _normalize_doi(query_doi) == _normalize_doi(work.doi):
        return 1.0

    score = 0.0
    weights = 0.0
    if query_title and work.canonical_title:
        t1 = re.sub(r"\W+", " ", query_title.lower()).strip()
        t2 = re.sub(r"\W+", " ", work.canonical_title.lower()).strip()
        seq_sim = difflib.SequenceMatcher(None, t1, t2).ratio()
        w1 = {w for w in t1.split() if len(w) > 2}
        w2 = {w for w in t2.split() if len(w) > 2}
        if w1 and w2 and min(len(w1), len(w2)) >= 3:
            containment = len(w1 & w2) / min(len(w1), len(w2))
            title_sim = max(seq_sim, 0.92 * containment)
        else:
            title_sim = seq_sim
        score += 0.65 * title_sim
        weights += 0.65

    zero_author_overlap = False
    if query_authors and work.authors:
        def _surname_tokens(authors_list: list[str]) -> set[str]:
            tokens: set[str] = set()
            for a in authors_list:
                if not a.strip():
                    continue
                norm = re.sub(r"[\u2010-\u2015\u2212\xad]", "-", a).strip().lower()
                surname = norm.split(",")[0].split()[-1]
                tokens.add(surname)
                for part in surname.split("-"):
                    if len(part) > 2:
                        tokens.add(part)
            return tokens

        q_surnames = _surname_tokens(query_authors)
        w_surnames = _surname_tokens(work.authors)
        if q_surnames and w_surnames:
            overlap = len(q_surnames & w_surnames) / max(1, len(query_authors))
            if overlap == 0.0:
                zero_author_overlap = True
            score += 0.2 * min(1.0, overlap)
            weights += 0.2

    if query_year is not None and work.year is not None:
        year_score = 1.0 if query_year == work.year else (0.5 if abs(query_year - work.year) == 1 else 0.0)
        score += 0.15 * year_score
        weights += 0.15

    final = round(score / weights, 4) if weights > 0 else 0.0
    if zero_author_overlap:
        # Prevent matching an unrelated paper by a completely different author
        final = round(final * 0.5, 4)
    return final


def _parse_openalex_item(item: dict[str, Any]) -> ScholarlyWork:
    authors = [
        a["author"]["display_name"]
        for a in item.get("authorships", [])
        if a.get("author", {}).get("display_name")
    ]
    primary_loc = item.get("primary_location") or {}
    source_obj = primary_loc.get("source") or {}
    venue = source_obj.get("display_name")
    oa_info = item.get("open_access") or {}
    oa_url = oa_info.get("oa_url") or primary_loc.get("landing_page_url")
    doi = _normalize_doi(item.get("doi"))
    abstract = _reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
    return ScholarlyWork(
        source="openalex",
        canonical_title=item.get("title") or item.get("display_name") or "",
        authors=authors,
        year=item.get("publication_year"),
        venue=venue,
        doi=doi,
        open_access_url=oa_url,
        abstract=abstract,
    )


def _parse_crossref_item(item: dict[str, Any]) -> ScholarlyWork:
    titles = item.get("title") or []
    title = titles[0] if titles else ""
    authors = []
    for a in item.get("author", []):
        given = a.get("given", "").strip()
        family = a.get("family", "").strip()
        full = f"{given} {family}".strip()
        if full:
            authors.append(full)

    year = None
    for date_key in ("published-print", "published-online", "issued"):
        parts = (item.get(date_key) or {}).get("date-parts")
        if parts and parts[0] and parts[0][0] is not None:
            try:
                year = int(parts[0][0])
                break
            except (TypeError, ValueError):
                continue

    containers = item.get("container-title") or []
    venue = containers[0] if containers else None
    doi = _normalize_doi(item.get("DOI"))
    url = item.get("URL")
    abstract = _strip_jats(item.get("abstract"))
    return ScholarlyWork(
        source="crossref",
        canonical_title=title,
        authors=authors,
        year=year,
        venue=venue,
        doi=doi,
        open_access_url=url,
        abstract=abstract,
    )


async def lookup_scholarly_work(
    title: str | None = None,
    authors: list[str] | None = None,
    year: int | None = None,
    doi: str | None = None,
    *,
    raw_text: str | None = None,
    client: httpx.AsyncClient | None = None,
    cache: ScholarlyCache | None = None,
    use_cache: bool = True,
) -> ScholarlyLookupResult:
    """Query OpenAlex and CrossRef to retrieve canonical metadata for a scholarly work."""
    clean_doi = _normalize_doi(doi)
    cache_obj = cache if cache is not None else (ScholarlyCache() if use_cache else None)
    cache_key = ScholarlyCache.make_key(title, authors, year, clean_doi)

    if cache_obj is not None:
        cached = cache_obj.get(cache_key)
        if cached is not None:
            return cached

    owns_client = client is None
    if owns_client:
        client = httpx.AsyncClient(timeout=12.0)

    candidates: list[ScholarlyWork] = []
    try:
        # 1. OpenAlex + CrossRef queries
        oa_task = _query_openalex(client, title=title, doi=clean_doi, raw_text=raw_text)
        cr_task = _query_crossref(client, title=title, authors=authors, doi=clean_doi, raw_text=raw_text)
        oa_works, cr_works = await asyncio.gather(oa_task, cr_task)
        candidates.extend(oa_works)
        candidates.extend(cr_works)
    finally:
        if owns_client and client is not None:
            await client.aclose()

    for cand in candidates:
        cand.match_score = _score_candidate(cand, title, authors, year, clean_doi)

    candidates.sort(key=lambda w: w.match_score, reverse=True)
    best_match = candidates[0] if candidates and candidates[0].match_score >= 0.55 else None

    result = ScholarlyLookupResult(
        query_title=title,
        query_doi=clean_doi,
        best_match=best_match,
        candidates=candidates[:5],
        cached=False,
    )
    if cache_obj is not None:
        cache_obj.set(cache_key, result)
    return result


async def _query_openalex(
    client: httpx.AsyncClient,
    *,
    title: str | None,
    doi: str | None,
    raw_text: str | None = None,
) -> list[ScholarlyWork]:
    if doi:
        resp = await _get_with_backoff(client, f"{OPENALEX_API}/https://doi.org/{doi}")
        if resp and resp.status_code == 200:
            return [_parse_openalex_item(resp.json())]

    query = title or (raw_text[:200] if raw_text else None)
    if not query:
        return []
    resp = await _get_with_backoff(client, OPENALEX_API, params={"search": query, "per-page": 3})
    if not resp or resp.status_code != 200:
        return []
    return [_parse_openalex_item(item) for item in resp.json().get("results", [])]


async def _query_crossref(
    client: httpx.AsyncClient,
    *,
    title: str | None,
    authors: list[str] | None,
    doi: str | None,
    raw_text: str | None = None,
) -> list[ScholarlyWork]:
    if doi:
        resp = await _get_with_backoff(client, f"{CROSSREF_API}/{doi}")
        if resp and resp.status_code == 200:
            msg = resp.json().get("message")
            if msg:
                return [_parse_crossref_item(msg)]

    if title:
        params: dict[str, Any] = {"query.title": title, "rows": 3}
        if authors:
            params["query.author"] = authors[0]
        resp = await _get_with_backoff(client, CROSSREF_API, params=params)
        if resp and resp.status_code == 200:
            items = resp.json().get("message", {}).get("items", [])
            if items:
                return [_parse_crossref_item(item) for item in items]

    if raw_text:
        resp = await _get_with_backoff(
            client,
            CROSSREF_API,
            params={"query.bibliographic": raw_text[:250], "rows": 3},
        )
        if resp and resp.status_code == 200:
            items = resp.json().get("message", {}).get("items", [])
            return [_parse_crossref_item(item) for item in items]

    return []
