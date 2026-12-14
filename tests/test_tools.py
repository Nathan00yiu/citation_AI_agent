"""Unit tests for deterministic verification tools in src/tools/."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import respx

from src.models import InlineCitation, ParsedReference, UnlinkedMention
from src.tools.cross_ref_audit import audit_cross_references
from src.tools.scholarly_lookup import ScholarlyCache, lookup_scholarly_work
from src.tools.url_checker import check_url


@pytest.mark.asyncio
@respx.mock
async def test_check_url_head_fallback_and_soft_404() -> None:
    # 1. HEAD 405 -> GET 200 valid
    respx.head("https://example.org/paper").mock(return_value=httpx.Response(405))
    respx.get("https://example.org/paper").mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/html"},
            text="<html><body><h1>Attention Is All You Need</h1></body></html>",
        )
    )
    res_ok = await check_url("https://example.org/paper")
    assert res_ok.reachable is True
    assert res_ok.status_code == 200
    assert res_ok.soft_404 is False

    # 2. DOI soft-404 (200 HTML saying "DOI Not Found")
    respx.head("https://doi.org/10.9999/fake").mock(return_value=httpx.Response(200))
    respx.get("https://doi.org/10.9999/fake").mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/html"},
            text="<html><body><h1>DOI Not Found</h1></body></html>",
        )
    )
    res_soft = await check_url("10.9999/fake")
    assert res_soft.is_doi is True
    assert res_soft.soft_404 is True
    assert res_soft.reachable is False

    # 3. Hard 404
    respx.head("https://example.org/missing").mock(return_value=httpx.Response(404))
    respx.get("https://example.org/missing").mock(return_value=httpx.Response(404))
    res_404 = await check_url("https://example.org/missing")
    assert res_404.reachable is False
    assert res_404.status_code == 404


@pytest.mark.asyncio
@respx.mock
async def test_lookup_scholarly_work_and_cache(tmp_path: Path) -> None:
    oa_route = respx.get("https://api.openalex.org/works").mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Attention Is All You Need",
                        "publication_year": 2017,
                        "doi": "https://doi.org/10.5555/3295222.3295349",
                        "authorships": [{"author": {"display_name": "Ashish Vaswani"}}],
                        "primary_location": {
                            "source": {"display_name": "NeurIPS"},
                            "landing_page_url": "https://papers.nips.cc/paper/7181",
                        },
                        "open_access": {"oa_url": "https://arxiv.org/abs/1706.03762"},
                        "abstract_inverted_index": {
                            "We": [0],
                            "propose": [1],
                            "the": [2],
                            "Transformer.": [3],
                        },
                    }
                ]
            },
        )
    )
    respx.get("https://api.crossref.org/works").mock(
        return_value=httpx.Response(200, json={"message": {"items": []}})
    )

    cache = ScholarlyCache(tmp_path / "cache.db")
    res1 = await lookup_scholarly_work(
        title="Attention Is All You Need",
        authors=["Ashish Vaswani"],
        year=2017,
        cache=cache,
    )
    assert res1.cached is False
    assert res1.best_match is not None
    assert res1.best_match.canonical_title == "Attention Is All You Need"
    assert res1.best_match.abstract == "We propose the Transformer."
    assert oa_route.call_count == 1

    # Second call hits SQLite cache without hitting network
    res2 = await lookup_scholarly_work(
        title="Attention Is All You Need",
        authors=["Ashish Vaswani"],
        year=2017,
        cache=cache,
    )
    assert res2.cached is True
    assert oa_route.call_count == 1


def test_audit_cross_references_detects_missing_and_orphans() -> None:
    refs = [
        ParsedReference(ref_id="1", raw_text="Ref 1", title="Paper One", year=2020),
        ParsedReference(ref_id="2", raw_text="Ref 2", title="Orphan Paper", year=2021),
    ]
    cites = [
        InlineCitation(marker="[1]", ref_ids=["1"], claim_sentence="See [1]."),
        InlineCitation(marker="[99]", ref_ids=["99"], claim_sentence="See [99]."),
    ]
    mentions = [
        UnlinkedMention(
            text="https://example.org/data",
            mention_type="bare_url",
            context_sentence="Data is at https://example.org/data.",
        )
    ]

    findings = audit_cross_references(cites, refs, unlinked_mentions=mentions)
    categories = {f.category.value for f in findings}
    assert "unfound_reference" in categories  # [99]
    assert "missing_citation" in categories  # [2] orphan + bare URL
