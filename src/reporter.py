"""Report generators for JSON (audit_report.json) and Markdown (audit_report.md)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from src.models import CitationAuditReport, ReferenceFinding, Severity

SEVERITY_ORDER = [
    Severity.CRITICAL,
    Severity.HIGH,
    Severity.MEDIUM,
    Severity.LOW,
    Severity.INFO,
]


def render_markdown_report(report: CitationAuditReport) -> str:
    """Render a CitationAuditReport as a clean Markdown summary grouped by severity."""
    lines: list[str] = [
        "# Academic Citation & Link Audit Report",
        "",
        f"- **Document:** `{report.document_path}`",
        f"- **Title:** {report.document_title or 'N/A'}",
        f"- **Generated At:** {report.generated_at.isoformat()}",
        "",
        "## Summary",
        "",
        "| Metric | Count |",
        "| --- | ---: |",
        f"| Total References | {report.summary.total_references} |",
        f"| Inline Citations | {report.summary.total_inline_citations} |",
        f"| Unlinked Mentions | {report.summary.total_unlinked_mentions} |",
        f"| Total Findings | {report.summary.total_findings} |",
        "",
    ]

    if report.summary.counts_by_category:
        lines.extend(
            [
                "### Findings by Category",
                "",
                "| Category | Count |",
                "| --- | ---: |",
            ]
        )
        for cat, count in sorted(report.summary.counts_by_category.items()):
            lines.append(f"| `{cat}` | {count} |")
        lines.append("")

    if not report.findings:
        lines.append("No citation, link, or metadata issues were detected.")
        return "\n".join(lines) + "\n"

    grouped: dict[Severity, list[ReferenceFinding]] = defaultdict(list)
    for finding in report.findings:
        grouped[finding.severity].append(finding)

    lines.append("## Findings by Severity")
    lines.append("")

    for sev in SEVERITY_ORDER:
        items = grouped.get(sev, [])
        if not items:
            continue
        lines.append(f"### {sev.value.upper()} ({len(items)})")
        lines.append("")
        for item in items:
            ref_tag = f" `[ref: {item.ref_id}]`" if item.ref_id else ""
            marker_tag = f" `{item.marker}`" if item.marker else ""
            lines.append(f"- **[{item.finding_id}] `{item.category.value}`**{ref_tag}{marker_tag}: {item.message}")
            if item.url_checked:
                lines.append(f"  - URL: `{item.url_checked}`")
            if item.evidence:
                lines.append(f"  - Evidence: `{item.evidence}`")
            if item.expected_metadata or item.observed_metadata:
                lines.append(
                    f"  - Expected: `{item.expected_metadata}` | Observed: `{item.observed_metadata}`"
                )
            if item.suggested_reference:
                lines.append(f"  - Suggested Reference: {item.suggested_reference}")
            if item.suggested_bibtex:
                lines.append("  - Suggested BibTeX:")
                lines.append("    ```bibtex")
                for bline in item.suggested_bibtex.splitlines():
                    lines.append(f"    {bline}")
                lines.append("    ```")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_reports(
    report: CitationAuditReport,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Write audit_report.json and audit_report.md to output_dir."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    json_path = out_path / "audit_report.json"
    md_path = out_path / "audit_report.md"

    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    return json_path, md_path
