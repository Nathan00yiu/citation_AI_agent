"""Deterministic cross-reference auditing between body citations, bibliography, and scholarly lookups."""

from __future__ import annotations

from src.models import (
    FindingCategory,
    InlineCitation,
    ParsedReference,
    ReferenceFinding,
    ScholarlyLookupResult,
    Severity,
    UnlinkedMention,
)


def audit_cross_references(
    body_citations: list[InlineCitation],
    references: list[ParsedReference],
    unlinked_mentions: list[UnlinkedMention] | None = None,
    lookup_results: dict[str, ScholarlyLookupResult] | None = None,
    *,
    include_orphans: bool = True,
) -> list[ReferenceFinding]:
    """Deterministically detect cross-reference and missing-link issues.

    Checks:
    1. Inline citations pointing to non-existent reference IDs.
    2. Bibliography entries never cited in the body.
    3. References with a canonical DOI/open-access URL in OpenAlex/CrossRef
       that omit any DOI or URL in the paper (`missing_link`).
    4. In-text bare URLs or named datasets/tools mentioned without a formal citation.
    """
    findings: list[ReferenceFinding] = []
    ref_map = {ref.ref_id: ref for ref in references}
    cited_ids: set[str] = set()
    counter = 0

    def next_id(prefix: str) -> str:
        nonlocal counter
        counter += 1
        return f"{prefix}-{counter:03d}"

    # 1. Inline citations pointing to non-existent reference IDs
    for cite in body_citations:
        for rid in cite.ref_ids:
            if rid in ref_map:
                cited_ids.add(rid)
            else:
                findings.append(
                    ReferenceFinding(
                        finding_id=next_id("XREF"),
                        category=FindingCategory.UNFOUND_REFERENCE,
                        severity=Severity.HIGH,
                        ref_id=rid,
                        marker=cite.marker,
                        message=f"Inline citation {cite.marker} references '{rid}', which does not exist in the bibliography.",
                        evidence=cite.claim_sentence,
                    )
                )

    # 2. Bibliography entries never cited in the body
    if include_orphans:
        for ref in references:
            if ref.ref_id not in cited_ids:
                findings.append(
                    ReferenceFinding(
                        finding_id=next_id("ORPHAN"),
                        category=FindingCategory.MISSING_CITATION,
                        severity=Severity.LOW,
                        ref_id=ref.ref_id,
                        message=f"Reference [{ref.ref_id}] is listed in the bibliography but never cited in the paper body.",
                        evidence=ref.raw_text,
                    )
                )

    # 3. References missing a DOI/URL
    if lookup_results:
        for ref in references:
            if ref.doi or ref.url:
                continue
            lookup = lookup_results.get(ref.ref_id)
            best = lookup.best_match if lookup else None
            if best and (best.doi or best.open_access_url):
                canonical_link = f"https://doi.org/{best.doi}" if best.doi else best.open_access_url
                findings.append(
                    ReferenceFinding(
                        finding_id=next_id("LINK"),
                        category=FindingCategory.MISSING_LINK,
                        severity=Severity.MEDIUM,
                        ref_id=ref.ref_id,
                        message=(
                            f"Reference [{ref.ref_id}] omits a DOI/URL, but a canonical link exists: "
                            f"{canonical_link}"
                        ),
                        evidence=ref.raw_text,
                        observed_metadata={
                            "doi": best.doi,
                            "open_access_url": best.open_access_url,
                        },
                        suggested_reference=format_suggested_reference(ref, best.doi, best.open_access_url),
                        suggested_bibtex=format_suggested_bibtex(ref, best.doi, best.open_access_url),
                    )
                )
            elif best:
                findings.append(
                    ReferenceFinding(
                        finding_id=next_id("LINK"),
                        category=FindingCategory.MISSING_LINK,
                        severity=Severity.LOW,
                        ref_id=ref.ref_id,
                        message=(
                            f"Reference [{ref.ref_id}] has no DOI or URL in the paper "
                            "(matched in OpenAlex/CrossRef, but no canonical DOI/open-access URL was listed)."
                        ),
                        evidence=ref.raw_text,
                    )
                )
            else:
                findings.append(
                    ReferenceFinding(
                        finding_id=next_id("LINK"),
                        category=FindingCategory.MISSING_LINK,
                        severity=Severity.LOW,
                        ref_id=ref.ref_id,
                        message=(
                            f"Reference [{ref.ref_id}] has no DOI or URL in the paper "
                            "(and no canonical DOI/URL could be retrieved from OpenAlex/CrossRef)."
                        ),
                        evidence=ref.raw_text,
                    )
                )

    # 4. Bare URLs or dataset/tool mentions lacking a formal citation
    for mention in unlinked_mentions or []:
        if mention.mention_type == "bare_url":
            findings.append(
                ReferenceFinding(
                    finding_id=next_id("CITE"),
                    category=FindingCategory.MISSING_CITATION,
                    severity=Severity.MEDIUM,
                    url_checked=mention.text,
                    message=f"Bare URL '{mention.text}' appears in the body without a formal reference entry.",
                    evidence=mention.context_sentence,
                )
            )
        else:
            findings.append(
                ReferenceFinding(
                    finding_id=next_id("CITE"),
                    category=FindingCategory.MISSING_CITATION,
                    severity=Severity.LOW,
                    message=f"Dataset or tool '{mention.text}' is mentioned without an accompanying citation.",
                    evidence=mention.context_sentence,
                )
            )

    return findings


def format_suggested_reference(
    ref: ParsedReference,
    doi: str | None,
    url: str | None,
) -> str:
    """Format a clean suggested reference string using verified metadata."""
    authors = ", ".join(ref.authors) if ref.authors else "Unknown Authors"
    year = f"({ref.year})" if ref.year else "(n.d.)"
    title = ref.title or ref.raw_text
    venue = f" {ref.venue}." if ref.venue else ""
    link = f" https://doi.org/{doi}" if doi else (f" {url}" if url else "")
    return f"{authors} {year}. {title}.{venue}{link}".strip()


def format_suggested_bibtex(
    ref: ParsedReference,
    doi: str | None,
    url: str | None,
) -> str:
    """Format a ready-to-paste BibTeX entry using verified metadata."""
    key = ref.bibtex_key or f"ref_{ref.ref_id}"
    lines = [f"@article{{{key},"]
    if ref.title:
        lines.append(f"  title = {{{ref.title}}},")
    if ref.authors:
        lines.append(f"  author = {{{' and '.join(ref.authors)}}},")
    if ref.year:
        lines.append(f"  year = {{{ref.year}}},")
    if ref.venue:
        lines.append(f"  journal = {{{ref.venue}}},")
    if doi:
        lines.append(f"  doi = {{{doi}}},")
    if url:
        lines.append(f"  url = {{{url}}},")
    lines.append("}")
    return "\n".join(lines)
