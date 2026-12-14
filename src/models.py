"""Pydantic data models for the Academic Citation & Link Audit Agent."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class Severity(str, Enum):
    """Severity level of an audit finding."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


class FindingCategory(str, Enum):
    """Categorized issue types emitted by the citation audit."""

    BROKEN_LINK = "broken_link"
    METADATA_MISMATCH = "metadata_mismatch"
    UNFOUND_REFERENCE = "unfound_reference"
    MISSING_LINK = "missing_link"
    MISSING_CITATION = "missing_citation"
    CLAIM_MISMATCH = "claim_mismatch"


class SupportLevel(str, Enum):
    """Degree to which a cited work supports an in-text claim."""

    SUPPORTED = "supported"
    WEAKLY_SUPPORTED = "weakly_supported"
    UNSUPPORTED = "unsupported"
    NOT_EVALUATED = "not_evaluated"


class ParsedReference(BaseModel):
    """Structured representation of a single bibliography entry."""

    ref_id: str = Field(..., description="Citation key or numeric reference ID (e.g. '1', 'vaswani2017').")
    raw_text: str = Field(..., description="Original unparsed reference string.")
    title: str | None = None
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str | None = None
    doi: str | None = None
    url: str | None = None
    bibtex_key: str | None = None
    parse_confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Heuristic confidence in regex/BibTeX field extraction.",
    )


class InlineCitation(BaseModel):
    """An inline citation marker in the paper body paired with its surrounding claim sentence."""

    marker: str = Field(..., description="Exact marker string found in text (e.g. '[1]', '(Smith, 2020)').")
    ref_ids: list[str] = Field(
        default_factory=list,
        description="Normalized reference IDs extracted from the marker.",
    )
    claim_sentence: str = Field(..., description="Sentence containing the inline citation.")
    section: str | None = None
    line_number: int | None = None


class UnlinkedMention(BaseModel):
    """A bare URL or named dataset/tool in the body that lacks a formal reference entry."""

    text: str = Field(..., description="The bare URL or dataset/tool name.")
    mention_type: Literal["bare_url", "dataset_or_tool"]
    context_sentence: str
    section: str | None = None


class ParsedDocument(BaseModel):
    """Complete parsed representation of a research paper."""

    source_path: str
    file_type: Literal["pdf", "tex", "md", "txt"]
    title: str | None = None
    sections: dict[str, str] = Field(default_factory=dict)
    inline_citations: list[InlineCitation] = Field(default_factory=list)
    references: list[ParsedReference] = Field(default_factory=list)
    unlinked_mentions: list[UnlinkedMention] = Field(default_factory=list)


class UrlCheckResult(BaseModel):
    """Result of checking URL or DOI reachability."""

    url: str
    final_url: str | None = None
    reachable: bool
    status_code: int | None = None
    is_doi: bool = False
    soft_404: bool = False
    error: str | None = None
    redirect_chain: list[str] = Field(default_factory=list)


class ScholarlyWork(BaseModel):
    """Canonical scholarly work metadata retrieved from OpenAlex or CrossRef."""

    source: Literal["openalex", "crossref"]
    canonical_title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str | None = None
    doi: str | None = None
    open_access_url: str | None = None
    abstract: str | None = None
    match_score: float = Field(default=0.0, ge=0.0, le=1.0)


class ScholarlyLookupResult(BaseModel):
    """Aggregated lookup result from OpenAlex and CrossRef."""

    query_title: str | None = None
    query_doi: str | None = None
    best_match: ScholarlyWork | None = None
    candidates: list[ScholarlyWork] = Field(default_factory=list)
    cached: bool = False


class ClaimEvaluation(BaseModel):
    """Evaluation of whether a cited work's abstract/metadata supports an in-text claim."""

    marker: str
    ref_id: str
    claim_sentence: str
    support_level: SupportLevel
    rationale: str


class ReferenceFinding(BaseModel):
    """A single audit finding for a reference, link, or inline citation."""

    finding_id: str
    category: FindingCategory
    severity: Severity
    ref_id: str | None = None
    marker: str | None = None
    message: str
    evidence: str | None = None
    url_checked: str | None = None
    expected_metadata: dict[str, Any] | None = None
    observed_metadata: dict[str, Any] | None = None
    suggested_bibtex: str | None = None
    suggested_reference: str | None = None


class AuditSummary(BaseModel):
    """Aggregate counts for the audit report."""

    total_references: int = 0
    total_inline_citations: int = 0
    total_unlinked_mentions: int = 0
    total_findings: int = 0
    counts_by_category: dict[str, int] = Field(default_factory=dict)
    counts_by_severity: dict[str, int] = Field(default_factory=dict)


class CitationAuditReport(BaseModel):
    """Top-level structured output of the Academic Citation & Link Audit Agent."""

    document_path: str
    document_title: str | None = None
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    summary: AuditSummary = Field(default_factory=AuditSummary)
    findings: list[ReferenceFinding] = Field(default_factory=list)
    verified_references: list[ParsedReference] = Field(default_factory=list)
    claim_evaluations: list[ClaimEvaluation] = Field(default_factory=list)
