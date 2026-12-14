"""Unit tests for src/parser.py covering Markdown, LaTeX+BibTeX, and PDF inputs."""

from __future__ import annotations

from pathlib import Path

import fitz

from src.parser import parse_document


def test_parse_markdown_paper(tmp_path: Path) -> None:
    md_content = """# Scaling Laws for Neural Models

## Introduction
Transformers have transformed NLP [1]. We also evaluate on ImageNet without citing it.
See the project page at https://example.org/demo for code.
Prior work (Smith, 2020) explored smaller models.

## References
[1] Vaswani, A., Shazeer, N. (2017). Attention Is All You Need. NeurIPS. https://arxiv.org/abs/1706.03762
[2] Smith, J. (2020). Early Scaling Studies. ICML. doi: 10.1000/xyz123
"""
    md_file = tmp_path / "paper.md"
    md_file.write_text(md_content, encoding="utf-8")

    doc = parse_document(md_file)
    assert doc.file_type == "md"
    assert doc.title == "Scaling Laws for Neural Models"
    assert len(doc.references) == 2
    assert doc.references[0].year == 2017
    assert doc.references[0].url == "https://arxiv.org/abs/1706.03762"
    assert doc.references[1].doi == "10.1000/xyz123"

    # Inline citations
    markers = {c.marker for c in doc.inline_citations}
    assert "[1]" in markers
    assert "(Smith, 2020)" in markers
    smith_cite = next(c for c in doc.inline_citations if c.marker == "(Smith, 2020)")
    assert smith_cite.ref_ids == ["2"]

    # Unlinked mentions
    mention_texts = {m.text for m in doc.unlinked_mentions}
    assert "ImageNet" in mention_texts
    assert "https://example.org/demo" in mention_texts


def test_parse_latex_with_bibtex(tmp_path: Path) -> None:
    bib_content = """@inproceedings{vaswani2017attention,
  title = {Attention Is All You Need},
  author = {Vaswani, Ashish and Shazeer, Noam},
  booktitle = {Advances in Neural Information Processing Systems},
  year = {2017},
  doi = {10.5555/3295222.3295349}
}
"""
    tex_content = r"""\documentclass{article}
\title{My LaTeX Paper}
\begin{document}
\section{Introduction}
Self-attention is effective \cite{vaswani2017attention}.
\bibliography{refs}
\end{document}
"""
    (tmp_path / "refs.bib").write_text(bib_content, encoding="utf-8")
    tex_file = tmp_path / "paper.tex"
    tex_file.write_text(tex_content, encoding="utf-8")

    doc = parse_document(tex_file)
    assert doc.file_type == "tex"
    assert doc.title == "My LaTeX Paper"
    assert len(doc.references) == 1
    ref = doc.references[0]
    assert ref.ref_id == "vaswani2017attention"
    assert ref.title == "Attention Is All You Need"
    assert ref.year == 2017
    assert ref.doi == "10.5555/3295222.3295349"
    assert len(doc.inline_citations) == 1
    assert doc.inline_citations[0].ref_ids == ["vaswani2017attention"]


def test_parse_pdf_paper(tmp_path: Path) -> None:
    pdf_path = tmp_path / "paper.pdf"
    pdf_doc = fitz.open()
    page = pdf_doc.new_page()
    page.insert_text(
        (72, 72),
        "A Sample PDF Paper\n\n"
        "Introduction\n"
        "We build on prior transformer architectures [1].\n\n"
        "References\n"
        "[1] Vaswani, A. (2017). Attention Is All You Need. NeurIPS.\n",
    )
    pdf_doc.save(pdf_path)
    pdf_doc.close()

    doc = parse_document(pdf_path)
    assert doc.file_type == "pdf"
    assert len(doc.references) == 1
    assert doc.references[0].year == 2017
    assert any(c.ref_ids == ["1"] for c in doc.inline_citations)


def test_parse_multiline_wrapped_apa_pdf_references(tmp_path: Path) -> None:
    """Verify wrapped APA lines, split URLs, question-mark titles, and post-ref headings."""
    pdf_path = tmp_path / "apa_paper.pdf"
    pdf_doc = fitz.open()
    page = pdf_doc.new_page()
    page.insert_text(
        (72, 72),
        "Beyond the Host Nation\n\n"
        "References\n"
        "De Bosscher, V., Shibli, S., Westerbeek, H., & van Bottenburg, M. (2015).\n"
        "Successful elite sport policies: An international comparison.\n"
        "https://doi.org/\n"
        "10.1080/16184742.2015.1000000\n"
        "14\n"
        "Grix, J., & Carmichael, F. (2012). Why do governments invest in elite sport?\n"
        "International Journal of Sport Policy and Politics, 4(1), 73-90.\n"
        "Appendix\n"
        "Table 1. Extra data that should not be parsed as a reference.\n",
    )
    pdf_doc.save(pdf_path)
    pdf_doc.close()

    doc = parse_document(pdf_path, refs_only=True)
    assert len(doc.references) == 2
    assert doc.references[0].year == 2015
    assert doc.references[0].doi == "10.1080/16184742.2015.1000000"
    assert doc.references[1].year == 2012
    assert doc.references[1].title == "Why do governments invest in elite sport?"
    assert doc.references[1].url is None
    assert doc.references[1].doi is None
