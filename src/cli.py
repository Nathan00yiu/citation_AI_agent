"""Command-line interface for the Academic Citation & Link Audit Agent."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from src.agent import CitationAuditAgent, build_llm_model
from src.parser import parse_document
from src.reporter import write_reports

app = typer.Typer(
    name="cite-audit",
    help="Academic Citation & Link Audit Agent for .pdf, .tex, and .md papers.",
    add_completion=False,
)
console = Console()


@app.command()
def audit(
    input_file: Path = typer.Argument(..., exists=True, help="Path to .pdf, .tex, or .md paper."),
    bib_file: Optional[Path] = typer.Option(None, "--bib", help="Optional .bib file for LaTeX papers."),
    output_dir: Path = typer.Option(Path("."), "--out-dir", "-o", help="Directory for audit_report.{json,md}."),
    no_llm: bool = typer.Option(False, "--no-llm", help="Run deterministic checks only without LLM."),
    refs_only: bool = typer.Option(False, "--refs-only", help="Skip body citations and audit only the reference list."),
    base_url: Optional[str] = typer.Option(None, "--base-url", envvar="LLM_BASE_URL", help="OpenAI-compatible base URL."),
    api_key: Optional[str] = typer.Option(None, "--api-key", envvar="LLM_API_KEY", help="LLM API key."),
    model_name: Optional[str] = typer.Option(None, "--model", envvar="LLM_MODEL", help="LLM model name."),
) -> None:
    """Audit citations, links, and metadata in a research paper."""
    console.print(f"[bold cyan]Parsing[/bold cyan] {input_file}...")
    doc = parse_document(input_file, bib_path=bib_file, refs_only=refs_only)

    llm_model = None if no_llm else build_llm_model(base_url=base_url, api_key=api_key, model_name=model_name)
    agent = CitationAuditAgent(model=llm_model, enable_llm=not no_llm)

    console.print(
        f"[bold cyan]Auditing[/bold cyan] {len(doc.references)} references, "
        f"{len(doc.inline_citations)} inline citations..."
    )
    report = asyncio.run(agent.audit_document(doc, refs_only=refs_only))
    json_path, md_path = write_reports(report, output_dir)

    table = Table(title="Citation Audit Summary")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("References", str(report.summary.total_references))
    table.add_row("Inline Citations", str(report.summary.total_inline_citations))
    table.add_row("Unlinked Mentions", str(report.summary.total_unlinked_mentions))
    table.add_row("Total Findings", str(report.summary.total_findings))
    console.print(table)

    console.print(f"[green]Wrote[/green] {json_path}")
    console.print(f"[green]Wrote[/green] {md_path}")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Host interface to bind."),
    port: int = typer.Option(8000, "--port", "-p", help="Port for the web UI server."),
) -> None:
    """Launch the drag-and-drop HTML Citation & Link Audit web platform."""
    import uvicorn

    console.print(f"[bold cyan]Starting[/bold cyan] Citation Audit Web UI at http://{host}:{port}")
    uvicorn.run("src.web:app", host=host, port=port, reload=False)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
