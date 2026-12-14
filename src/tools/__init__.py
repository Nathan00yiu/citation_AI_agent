"""Deterministic verification tools for URLs, scholarly metadata, and cross-references."""

from src.tools.cross_ref_audit import (
    audit_cross_references,
    format_suggested_bibtex,
    format_suggested_reference,
)
from src.tools.scholarly_lookup import ScholarlyCache, lookup_scholarly_work
from src.tools.url_checker import check_url

__all__ = [
    "ScholarlyCache",
    "audit_cross_references",
    "check_url",
    "format_suggested_bibtex",
    "format_suggested_reference",
    "lookup_scholarly_work",
]
