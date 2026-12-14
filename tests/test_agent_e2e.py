"""End-to-end tests for CitationAuditAgent and Reporter covering all required scenarios."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import respx
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart

from src.agent import CitationAuditAgent
from src.models import (
    FindingCategory,
    InlineCitation,
    ParsedDocument,
    ParsedReference,
    SupportLevel,
)
from src.reporter import write_reports
from src.tools.scholarly_lookup import ScholarlyCache


def _mock_llm_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Deterministic FunctionModel that returns structured tool calls for Pydantic AI."""
    tool_name = info.output_tools[0].name
    prompt_text = str(messages[-1])

    if "Claim sentence:" in prompt_text:
        # Simulate unsupported claim when the claim mentions 'quantum teleportation'
        if "quantum teleportation" in prompt_text.lower():
            args = {
                "support_level": SupportLevel.UNSUPPORTED.value,
                "rationale": "The abstract discusses neural sequence transduction, not quantum teleportation.",
            }
        else:
            args = {
                "support_level": SupportLevel.SUPPORTED.value,
                "rationale": "The abstract directly supports the claim about Transformers.",
            }
        return ModelResponse(parts=[ToolCallPart(tool_name=tool_name, args=args)])

    if "Extract fields" in prompt_text:
        # Deliberately include a hallucinated URL to verify anti-hallucination guard strips it
        args = {
            "title": "Some Messy Paper",
            "authors": ["Doe, J."],
            "year": 2021,
            "venue": "ICLR",
            "doi": "10.9999/hallucinated",
            "url": "https://hallucinated.example.com/fake",
        }
        return ModelResponse(parts=[ToolCallPart(tool_name=tool_name, args=args)])

    return ModelResponse(parts=[ToolCallPart(tool_name=tool_name, args={"selected_index": 0, "rationale": "Best match"})])


@pytest.mark.asyncio
@respx.mock
async def test_e2e_all_six_scenarios_and_reporting(tmp_path: Path) -> None:
    # Mock URL checks
    respx.head("https://doi.org/10.5555/valid").mock(return_value=httpx.Response(200))
    respx.get("https://doi.org/10.5555/valid").mock(
        return_value=httpx.Response(200, headers={"content-type": "text/html"}, text="<html>OK</html>")
    )
    respx.head("https://broken.example.org/404").mock(return_value=httpx.Response(404))
    respx.get("https://broken.example.org/404").mock(return_value=httpx.Response(404))

    # Mock OpenAlex & CrossRef lookups
    def openalex_handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if "10.5555/valid" in url_str:
            return httpx.Response(
                200,
                json={
                    "title": "Attention Is All You Need",
                    "publication_year": 2017,
                    "doi": "https://doi.org/10.5555/valid",
                    "authorships": [{"author": {"display_name": "Ashish Vaswani"}}],
                    "primary_location": {"source": {"display_name": "NeurIPS"}},
                    "open_access": {"oa_url": "https://arxiv.org/abs/1706.03762"},
                    "abstract_inverted_index": {"Neural": [0], "sequence": [1], "transduction.": [2]},
                },
            )
        search = request.url.params.get("search", "")
        if "Wrong Year Paper" in search:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "title": "Wrong Year Paper",
                            "publication_year": 2021,
                            "doi": "https://doi.org/10.1234/wrongyear",
                            "authorships": [{"author": {"display_name": "Jane Doe"}}],
                            "primary_location": {"source": {"display_name": "ICML"}},
                            "open_access": {"oa_url": "https://broken.example.org/404"},
                        }
                    ]
                },
            )
        if "Missing Link Paper" in search:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "title": "Missing Link Paper",
                            "publication_year": 2022,
                            "doi": "https://doi.org/10.1234/missinglink",
                            "authorships": [{"author": {"display_name": "Alice Smith"}}],
                            "primary_location": {"source": {"display_name": "ACL"}},
                            "open_access": {"oa_url": "https://aclanthology.org/2022.acl-long.1"},
                        }
                    ]
                },
            )
        return httpx.Response(200, json={"results": []})

    respx.get(url__startswith="https://api.openalex.org/works").mock(side_effect=openalex_handler)
    respx.get(url__startswith="https://api.crossref.org/works").mock(
        return_value=httpx.Response(200, json={"message": {"items": []}})
    )

    doc = ParsedDocument(
        source_path="paper.md",
        file_type="md",
        title="Test Research Paper",
        inline_citations=[
            InlineCitation(
                marker="[1]",
                ref_ids=["1"],
                claim_sentence="Transformers use self-attention for sequence transduction [1].",
            ),
            InlineCitation(
                marker="[1]",
                ref_ids=["1"],
                claim_sentence="Transformers achieve quantum teleportation in hardware [1].",
            ),
            InlineCitation(
                marker="[2]",
                ref_ids=["2"],
                claim_sentence="Prior work studied optimization [2].",
            ),
            InlineCitation(
                marker="[3]",
                ref_ids=["3"],
                claim_sentence="Another paper lacked a DOI [3].",
            ),
            InlineCitation(
                marker="[5]",
                ref_ids=["5"],
                claim_sentence="A fabricated paper claimed 100% accuracy [5].",
            ),
        ],
        references=[
            # 1. Valid citation
            ParsedReference(
                ref_id="1",
                raw_text="Vaswani, A. (2017). Attention Is All You Need. NeurIPS.",
                title="Attention Is All You Need",
                authors=["Ashish Vaswani"],
                year=2017,
                doi="10.5555/valid",
            ),
            # 2. Broken URL + wrong publication year (2019 vs canonical 2021)
            ParsedReference(
                ref_id="2",
                raw_text="Doe, J. (2019). Wrong Year Paper. ICML. https://broken.example.org/404",
                title="Wrong Year Paper",
                authors=["Jane Doe"],
                year=2019,
                url="https://broken.example.org/404",
            ),
            # 3. Missing DOI/URL
            ParsedReference(
                ref_id="3",
                raw_text="Smith, A. (2022). Missing Link Paper. ACL.",
                title="Missing Link Paper",
                authors=["Alice Smith"],
                year=2022,
            ),
            # 4. Uncited orphan reference (also fabricated/unfound)
            ParsedReference(
                ref_id="4",
                raw_text="Ghost, X. (2024). Uncited Phantom Study. Nowhere.",
                title="Uncited Phantom Study",
                authors=["X. Ghost"],
                year=2024,
            ),
            # 5. Fabricated reference (cited in body, not found in OpenAlex/CrossRef)
            ParsedReference(
                ref_id="5",
                raw_text="Fake, B. (2025). Completely Fabricated Reference. FakeConf.",
                title="Completely Fabricated Reference",
                authors=["B. Fake"],
                year=2025,
            ),
        ],
    )

    agent = CitationAuditAgent(
        model=FunctionModel(_mock_llm_function),
        enable_llm=True,
        cache=ScholarlyCache(tmp_path / "cache.db"),
    )
    report = await agent.audit_document(doc)

    categories = {f.category for f in report.findings}
    assert FindingCategory.BROKEN_LINK in categories
    assert FindingCategory.METADATA_MISMATCH in categories
    assert FindingCategory.MISSING_LINK in categories
    assert FindingCategory.MISSING_CITATION in categories
    assert FindingCategory.UNFOUND_REFERENCE in categories
    assert FindingCategory.CLAIM_MISMATCH in categories

    # Verify suggested BibTeX/reference attached for wrong year & missing link
    meta_finding = next(f for f in report.findings if f.category == FindingCategory.METADATA_MISMATCH)
    assert meta_finding.suggested_bibtex is not None
    assert "2021" in meta_finding.suggested_bibtex

    # Write JSON + Markdown reports
    json_path, md_path = write_reports(report, tmp_path / "out")
    assert json_path.exists()
    assert md_path.exists()
    parsed_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed_json["summary"]["total_references"] == 5
    md_text = md_path.read_text(encoding="utf-8")
    assert "## Findings by Severity" in md_text
    assert "broken_link" in md_text


@pytest.mark.asyncio
async def test_anti_hallucination_guard_strips_invented_urls(tmp_path: Path) -> None:
    agent = CitationAuditAgent(
        model=FunctionModel(_mock_llm_function),
        enable_llm=True,
        cache=ScholarlyCache(tmp_path / "cache.db"),
    )
    messy_ref = ParsedReference(
        ref_id="1",
        raw_text="Doe, J. Some Messy Paper. ICLR 2021.",
        parse_confidence=0.4,
    )
    refined = await agent._refine_reference_with_llm(messy_ref)
    # The mocked LLM returned a hallucinated DOI and URL not present in raw_text;
    # the anti-hallucination guard must strip both.
    assert refined.doi is None
    assert refined.url is None
    assert refined.title == "Some Messy Paper"
