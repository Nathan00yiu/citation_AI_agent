"""Pydantic AI agent orchestration with strict anti-hallucination grounding."""

from __future__ import annotations

import asyncio
import difflib
import os
import re
from collections import Counter
from typing import Any

import httpx
from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from src.models import (
    AuditSummary,
    CitationAuditReport,
    ClaimEvaluation,
    FindingCategory,
    ParsedDocument,
    ParsedReference,
    ReferenceFinding,
    ScholarlyLookupResult,
    ScholarlyWork,
    Severity,
    SupportLevel,
)
from src.tools.cross_ref_audit import (
    audit_cross_references,
    format_suggested_bibtex,
    format_suggested_reference,
)
from src.tools.scholarly_lookup import ScholarlyCache, lookup_scholarly_work
from src.tools.url_checker import check_url

ANTI_HALLUCINATION_RULE = (
    "STRICT ANTI-HALLUCINATION RULE: Never invent, guess, or output any URL, DOI, "
    "author name, publication year, or venue unless it appears verbatim in the input "
    "document or in the provided tool/API metadata."
)


class _ParsedRefExtraction(BaseModel):
    title: str | None = None
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str | None = None
    doi: str | None = None
    url: str | None = None


class _DisambiguationChoice(BaseModel):
    selected_index: int | None = Field(
        default=None,
        description="0-based index of the matching candidate, or null if none match.",
    )
    rationale: str = ""


class _ClaimSupportJudgment(BaseModel):
    support_level: SupportLevel
    rationale: str


def build_llm_model(
    base_url: str | None = None,
    api_key: str | None = None,
    model_name: str | None = None,
) -> Model | None:
    """Build an OpenAI-compatible Pydantic AI model from arguments or env vars.

    Supports OpenAI, OpenRouter, and Ollama via LLM_BASE_URL, LLM_API_KEY, LLM_MODEL.
    Returns None if no API key is configured for a remote endpoint.
    """
    resolved_base_url = base_url or os.getenv("LLM_BASE_URL") or "https://api.openai.com/v1"
    resolved_api_key = api_key or os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    resolved_model = model_name or os.getenv("LLM_MODEL") or "gpt-4o-mini"

    is_local = any(host in resolved_base_url for host in ("localhost", "127.0.0.1", "0.0.0.0"))
    if not resolved_api_key:
        if is_local:
            resolved_api_key = "ollama"
        else:
            return None

    provider = OpenAIProvider(base_url=resolved_base_url, api_key=resolved_api_key)
    return OpenAIChatModel(resolved_model, provider=provider)


class CitationAuditAgent:
    """Orchestrates deterministic verification tools and scoped Pydantic AI sub-agents."""

    def __init__(
        self,
        model: Model | None = None,
        *,
        enable_llm: bool = True,
        http_client: httpx.AsyncClient | None = None,
        cache: ScholarlyCache | None = None,
    ) -> None:
        self.enable_llm = enable_llm
        self.model = model if model is not None else (build_llm_model() if enable_llm else None)
        self.http_client = http_client
        self.cache = cache

        self._ref_parser_agent: Agent[None, _ParsedRefExtraction] | None = None
        self._disambig_agent: Agent[None, _DisambiguationChoice] | None = None
        self._claim_agent: Agent[None, _ClaimSupportJudgment] | None = None

        if self.model is not None and self.enable_llm:
            self._ref_parser_agent = Agent(
                self.model,
                output_type=_ParsedRefExtraction,
                system_prompt=(
                    "You extract structured bibliography fields (title, authors, year, venue, doi, url) "
                    "from a single raw reference string. " + ANTI_HALLUCINATION_RULE
                ),
            )
            self._disambig_agent = Agent(
                self.model,
                output_type=_DisambiguationChoice,
                system_prompt=(
                    "You disambiguate a raw bibliography entry against candidate works returned by "
                    "OpenAlex/CrossRef (e.g., preprint vs. published conference/journal version). "
                    "Return the 0-based selected_index of the best matching candidate, or null if none match. "
                    + ANTI_HALLUCINATION_RULE
                ),
            )
            self._claim_agent = Agent(
                self.model,
                output_type=_ClaimSupportJudgment,
                system_prompt=(
                    "You evaluate whether a cited paper's title and abstract support an in-text claim. "
                    "Classify support_level as 'supported', 'weakly_supported', or 'unsupported' "
                    "with a concise rationale grounded strictly in the provided abstract/metadata. "
                    + ANTI_HALLUCINATION_RULE
                ),
            )

    async def audit_document(
        self,
        doc: ParsedDocument,
        *,
        refs_only: bool = False,
    ) -> CitationAuditReport:
        """Run the full citation, link, metadata, cross-reference, and claim audit."""
        findings: list[ReferenceFinding] = []
        finding_counter = 0

        def next_id(prefix: str) -> str:
            nonlocal finding_counter
            finding_counter += 1
            return f"{prefix}-{finding_counter:03d}"

        # 1. Refine low-confidence parsed references using LLM (only when confidence < 0.7)
        refined_refs: list[ParsedReference] = []
        for ref in doc.references:
            if ref.parse_confidence < 0.7 and self._ref_parser_agent is not None:
                refined_refs.append(await self._refine_reference_with_llm(ref))
            else:
                refined_refs.append(ref)

        url_sem = asyncio.Semaphore(8)
        lookup_sem = asyncio.Semaphore(5)

        async def _throttled_check(u: str) -> Any:
            async with url_sem:
                return await check_url(u, client=client)

        async def _throttled_lookup(ref: ParsedReference) -> ScholarlyLookupResult:
            async with lookup_sem:
                return await lookup_scholarly_work(
                    title=ref.title,
                    authors=ref.authors,
                    year=ref.year,
                    doi=ref.doi,
                    raw_text=ref.raw_text,
                    client=client,
                    cache=self.cache,
                )

        owns_client = self.http_client is None
        client = self.http_client or httpx.AsyncClient(timeout=10.0, follow_redirects=True)

        try:
            async def _check_all_urls() -> list[tuple[str | None, str, Any]]:
                coros = []
                meta: list[tuple[str | None, str]] = []
                for ref in refined_refs:
                    if ref.url:
                        meta.append((ref.ref_id, ref.url))
                        coros.append(_throttled_check(ref.url))
                    if ref.doi:
                        doi_url = f"https://doi.org/{ref.doi}"
                        if doi_url != ref.url:
                            meta.append((ref.ref_id, doi_url))
                            coros.append(_throttled_check(doi_url))
                for mention in doc.unlinked_mentions:
                    if mention.mention_type == "bare_url":
                        meta.append((None, mention.text))
                        coros.append(_throttled_check(mention.text))
                results = await asyncio.gather(*coros) if coros else []
                return [(rid, u, res) for (rid, u), res in zip(meta, results)]

            url_results = await _check_all_urls()
            for rid, checked_url, res in url_results:
                if not res.reachable:
                    findings.append(
                        ReferenceFinding(
                            finding_id=next_id("URL"),
                            category=FindingCategory.BROKEN_LINK,
                            severity=Severity.HIGH,
                            ref_id=rid,
                            url_checked=checked_url,
                            message=f"Link '{checked_url}' is unreachable ({res.error or 'HTTP error'}).",
                            evidence=f"status={res.status_code}, soft_404={res.soft_404}",
                        )
                    )

            # 3. Scholarly metadata lookup (OpenAlex & CrossRef)
            lookup_coros = [_throttled_lookup(ref) for ref in refined_refs]
            lookup_list = await asyncio.gather(*lookup_coros) if lookup_coros else []
            lookup_results: dict[str, ScholarlyLookupResult] = {}

            for ref, lookup in zip(refined_refs, lookup_list):
                if (
                    len(lookup.candidates) > 1
                    and self._disambig_agent is not None
                    and self._needs_disambiguation(lookup)
                ):
                    lookup = await self._disambiguate_with_llm(ref, lookup)
                lookup_results[ref.ref_id] = lookup

                if lookup.best_match is None:
                    findings.append(
                        ReferenceFinding(
                            finding_id=next_id("UNFOUND"),
                            category=FindingCategory.UNFOUND_REFERENCE,
                            severity=Severity.HIGH,
                            ref_id=ref.ref_id,
                            message=(
                                f"Reference [{ref.ref_id}] could not be verified in OpenAlex or CrossRef "
                                "(possible hallucinated, misspelled, or unindexed work)."
                            ),
                            evidence=ref.raw_text,
                        )
                    )
                else:
                    findings.extend(
                        self._check_metadata_mismatches(
                            ref, lookup.best_match, next_id, candidates=lookup.candidates
                        )
                    )
        finally:
            if owns_client:
                await client.aclose()

        # 4. Deterministic cross-reference audit
        xref_findings = audit_cross_references(
            body_citations=[] if refs_only else doc.inline_citations,
            references=refined_refs,
            unlinked_mentions=[] if refs_only else doc.unlinked_mentions,
            lookup_results=lookup_results,
            include_orphans=not refs_only,
        )
        findings.extend(xref_findings)

        # 5. Claim-to-source evaluation (LLM, only when abstract/metadata is available)
        claim_evaluations: list[ClaimEvaluation] = []
        if self._claim_agent is not None and not refs_only:
            for cite in doc.inline_citations:
                for rid in cite.ref_ids:
                    lookup = lookup_results.get(rid)
                    if not lookup or not lookup.best_match:
                        continue
                    best = lookup.best_match
                    if not (best.abstract or best.canonical_title):
                        continue
                    ev = await self._evaluate_claim_with_llm(cite.marker, rid, cite.claim_sentence, best)
                    claim_evaluations.append(ev)
                    if ev.support_level == SupportLevel.UNSUPPORTED:
                        findings.append(
                            ReferenceFinding(
                                finding_id=next_id("CLAIM"),
                                category=FindingCategory.CLAIM_MISMATCH,
                                severity=Severity.HIGH,
                                ref_id=rid,
                                marker=cite.marker,
                                message=f"Cited work [{rid}] does not appear to support the claim: {ev.rationale}",
                                evidence=cite.claim_sentence,
                            )
                        )
                    elif ev.support_level == SupportLevel.WEAKLY_SUPPORTED:
                        findings.append(
                            ReferenceFinding(
                                finding_id=next_id("CLAIM"),
                                category=FindingCategory.CLAIM_MISMATCH,
                                severity=Severity.LOW,
                                ref_id=rid,
                                marker=cite.marker,
                                message=f"Cited work [{rid}] only weakly supports the claim: {ev.rationale}",
                                evidence=cite.claim_sentence,
                            )
                        )

        # 6. Build verified references list & summary
        verified_refs = [
            ref
            for ref in refined_refs
            if lookup_results.get(ref.ref_id) and lookup_results[ref.ref_id].best_match is not None
        ]
        summary = AuditSummary(
            total_references=len(refined_refs),
            total_inline_citations=len(doc.inline_citations),
            total_unlinked_mentions=len(doc.unlinked_mentions),
            total_findings=len(findings),
            counts_by_category=dict(Counter(f.category.value for f in findings)),
            counts_by_severity=dict(Counter(f.severity.value for f in findings)),
        )

        return CitationAuditReport(
            document_path=doc.source_path,
            document_title=doc.title,
            summary=summary,
            findings=findings,
            verified_references=verified_refs,
            claim_evaluations=claim_evaluations,
        )

    async def _refine_reference_with_llm(self, ref: ParsedReference) -> ParsedReference:
        assert self._ref_parser_agent is not None
        try:
            res = await self._ref_parser_agent.run(
                f"Extract fields from this reference:\n{ref.raw_text}"
            )
            data = res.output
            # Anti-hallucination guard: only accept DOI/URL if present in raw_text
            raw_lower = ref.raw_text.lower()
            safe_doi = data.doi if (data.doi and data.doi.lower() in raw_lower) else ref.doi
            safe_url = data.url if (data.url and data.url.lower() in raw_lower) else ref.url
            return ref.model_copy(
                update={
                    "title": data.title or ref.title,
                    "authors": data.authors or ref.authors,
                    "year": data.year or ref.year,
                    "venue": data.venue or ref.venue,
                    "doi": safe_doi,
                    "url": safe_url,
                    "parse_confidence": 0.85,
                }
            )
        except Exception:
            return ref

    @staticmethod
    def _needs_disambiguation(lookup: ScholarlyLookupResult) -> bool:
        if len(lookup.candidates) < 2:
            return False
        top = lookup.candidates[0].match_score
        second = lookup.candidates[1].match_score
        return (top - second) < 0.12 and top >= 0.5

    async def _disambiguate_with_llm(
        self,
        ref: ParsedReference,
        lookup: ScholarlyLookupResult,
    ) -> ScholarlyLookupResult:
        assert self._disambig_agent is not None
        lines = [f"Raw reference: {ref.raw_text}", "Candidates:"]
        for idx, cand in enumerate(lookup.candidates):
            lines.append(
                f"[{idx}] title={cand.canonical_title!r}, authors={cand.authors[:3]}, "
                f"year={cand.year}, venue={cand.venue!r}, doi={cand.doi!r}, score={cand.match_score}"
            )
        try:
            res = await self._disambig_agent.run("\n".join(lines))
            idx = res.output.selected_index
            if idx is not None and 0 <= idx < len(lookup.candidates):
                lookup.best_match = lookup.candidates[idx]
        except Exception:
            pass
        return lookup

    async def _evaluate_claim_with_llm(
        self,
        marker: str,
        ref_id: str,
        claim_sentence: str,
        work: ScholarlyWork,
    ) -> ClaimEvaluation:
        assert self._claim_agent is not None
        prompt = (
            f"Claim sentence: {claim_sentence}\n"
            f"Cited work title: {work.canonical_title}\n"
            f"Cited work year: {work.year}\n"
            f"Cited work abstract: {work.abstract or '(No abstract available)'}"
        )
        try:
            res = await self._claim_agent.run(prompt)
            return ClaimEvaluation(
                marker=marker,
                ref_id=ref_id,
                claim_sentence=claim_sentence,
                support_level=res.output.support_level,
                rationale=res.output.rationale,
            )
        except Exception as exc:
            return ClaimEvaluation(
                marker=marker,
                ref_id=ref_id,
                claim_sentence=claim_sentence,
                support_level=SupportLevel.NOT_EVALUATED,
                rationale=f"LLM evaluation skipped: {exc}",
            )

    @staticmethod
    def _check_metadata_mismatches(
        ref: ParsedReference,
        best: ScholarlyWork,
        next_id: Any,
        candidates: list[ScholarlyWork] | None = None,
    ) -> list[ReferenceFinding]:
        mismatches: list[ReferenceFinding] = []
        verified_ref = ParsedReference(
            ref_id=ref.ref_id,
            raw_text=ref.raw_text,
            title=best.canonical_title,
            authors=best.authors,
            year=best.year,
            venue=best.venue,
            doi=best.doi,
            url=best.open_access_url,
            bibtex_key=ref.bibtex_key,
        )
        sug_ref = format_suggested_reference(verified_ref, best.doi, best.open_access_url)
        sug_bib = format_suggested_bibtex(verified_ref, best.doi, best.open_access_url)

        if ref.year is not None and best.year is not None and ref.year != best.year:
            # Allow +-1 year difference (common Online-First vs. Print-Issue lag)
            # and skip if another high-scoring candidate (e.g. CrossRef print year) matches ref.year.
            candidate_years = {
                c.year for c in (candidates or []) if c.year is not None and c.match_score >= 0.70
            }
            if ref.year not in candidate_years and abs(ref.year - best.year) > 1:
                mismatches.append(
                    ReferenceFinding(
                        finding_id=next_id("META"),
                        category=FindingCategory.METADATA_MISMATCH,
                        severity=Severity.MEDIUM,
                        ref_id=ref.ref_id,
                        message=f"Reference [{ref.ref_id}] lists year {ref.year}, but canonical record has {best.year}.",
                        expected_metadata={"year": best.year},
                        observed_metadata={"year": ref.year},
                        suggested_reference=sug_ref,
                        suggested_bibtex=sug_bib,
                    )
                )

        if ref.title and best.canonical_title:
            t1 = re.sub(r"\W+", " ", ref.title.lower()).strip()
            t2 = re.sub(r"\W+", " ", best.canonical_title.lower()).strip()
            sim = difflib.SequenceMatcher(None, t1, t2).ratio()
            w1 = {w for w in t1.split() if len(w) > 2}
            w2 = {w for w in t2.split() if len(w) > 2}
            containment = (
                len(w1 & w2) / min(len(w1), len(w2))
                if (w1 and w2 and min(len(w1), len(w2)) >= 3)
                else 0.0
            )
            is_subtitle_variant = (
                (len(t1) >= 12 and len(t2) >= 12 and (t1.startswith(t2) or t2.startswith(t1)))
                or containment >= 0.90
            )
            if sim < 0.80 and not is_subtitle_variant:
                mismatches.append(
                    ReferenceFinding(
                        finding_id=next_id("META"),
                        category=FindingCategory.METADATA_MISMATCH,
                        severity=Severity.MEDIUM,
                        ref_id=ref.ref_id,
                        message=(
                            f"Reference [{ref.ref_id}] title differs from canonical title "
                            f"('{ref.title}' vs '{best.canonical_title}')."
                        ),
                        expected_metadata={"title": best.canonical_title},
                        observed_metadata={"title": ref.title},
                        suggested_reference=sug_ref,
                        suggested_bibtex=sug_bib,
                    )
                )

        if ref.authors and best.authors:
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

            r_surnames = _surname_tokens(ref.authors)
            b_surnames = _surname_tokens(best.authors)
            if r_surnames and b_surnames and not (r_surnames & b_surnames):
                mismatches.append(
                    ReferenceFinding(
                        finding_id=next_id("META"),
                        category=FindingCategory.METADATA_MISMATCH,
                        severity=Severity.MEDIUM,
                        ref_id=ref.ref_id,
                        message=(
                            f"Reference [{ref.ref_id}] authors do not match canonical authors "
                            f"({ref.authors} vs {best.authors})."
                        ),
                        expected_metadata={"authors": best.authors},
                        observed_metadata={"authors": ref.authors},
                        suggested_reference=sug_ref,
                        suggested_bibtex=sug_bib,
                    )
                )

        return mismatches
