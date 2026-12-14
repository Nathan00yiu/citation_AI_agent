"""Document parser for PDF, LaTeX (+ BibTeX), Markdown, and plain text papers."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import fitz  # PyMuPDF

from src.models import (
    InlineCitation,
    ParsedDocument,
    ParsedReference,
    UnlinkedMention,
)

# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------

DOI_RE = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)\b")
URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+")
YEAR_RE = re.compile(r"\b((?:19|20)\d{2}[a-z]?)\b")

# Numeric inline citations: [1], [1, 2], [1-3], [1, 3-5]
NUMERIC_CITE_RE = re.compile(r"\[(\d+(?:\s*[-–,]\s*\d+)*)\]")

# Author-year inline citations: (Smith, 2020), (Smith & Jones, 2020; Doe et al., 2021a)
AUTHOR_YEAR_CITE_RE = re.compile(
    r"\(([A-Z][A-Za-z\-']+(?:\s+(?:and|&)\s+[A-Z][A-Za-z\-']+|\s+et\s+al\.)?,\s*(?:19|20)\d{2}[a-z]?"
    r"(?:\s*;\s*[A-Z][A-Za-z\-']+(?:\s+(?:and|&)\s+[A-Z][A-Za-z\-']+|\s+et\s+al\.)?,\s*(?:19|20)\d{2}[a-z]?)*)\)"
)

# LaTeX \cite{...}, \citep{...}, \citet{...}, \citeauthor{...}
LATEX_CITE_RE = re.compile(r"\\cite(?:p|t|alp|author|year|num)?\*?(?:\[[^\]]*\])*\{([^}]+)\}")

# Known common datasets/benchmarks/tools or generic "<Name> dataset/benchmark" patterns
KNOWN_DATASETS_RE = re.compile(
    r"\b(ImageNet|CIFAR-10|CIFAR-100|MNIST|Fashion-MNIST|COCO|MS\s*COCO|SQuAD|GLUE|SuperGLUE|"
    r"MMLU|GSM8K|HumanEval|MBPP|Common\s*Crawl|The\s*Pile|WikiText|LAION-400M|LAION-5B|"
    r"HuggingFace|PyTorch|TensorFlow|JAX|scikit-learn)\b"
)
GENERIC_DATASET_RE = re.compile(r"\b([A-Z][A-Za-z0-9\-]{2,}(?:\s+[A-Z0-9][A-Za-z0-9\-]+)?)\s+(?:dataset|benchmark|corpus)\b")

REF_HEADING_RE = re.compile(
    r"^(?:#{1,3}\s*)?(?:\d+(?:\.\d+)*\.?\s+)?(?:References|Reference\s+List|Bibliography|Works\s+Cited|Literature\s+Cited)\s*:?\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def parse_document(
    path: str | Path,
    bib_path: str | Path | None = None,
    *,
    refs_only: bool = False,
) -> ParsedDocument:
    """Parse a research paper (.pdf, .tex, .md, or .txt) into structured sections,
    inline citations, bibliography references, and unlinked mentions."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Input file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        raw_text = _extract_pdf_text(file_path)
        file_type: Literal["pdf", "tex", "md", "txt"] = "pdf"
        return _parse_text_paper(raw_text, str(file_path), file_type, refs_only=refs_only)
    if suffix == ".tex":
        raw_text = file_path.read_text(encoding="utf-8", errors="replace")
        return _parse_latex_paper(raw_text, file_path, bib_path, refs_only=refs_only)
    if suffix in {".md", ".markdown"}:
        raw_text = file_path.read_text(encoding="utf-8", errors="replace")
        return _parse_text_paper(raw_text, str(file_path), "md", refs_only=refs_only)

    raw_text = file_path.read_text(encoding="utf-8", errors="replace")
    return _parse_text_paper(raw_text, str(file_path), "txt", refs_only=refs_only)


# ---------------------------------------------------------------------------
# PDF extraction
# ---------------------------------------------------------------------------

def _extract_pdf_text(pdf_path: Path) -> str:
    """Extract readable text from a PDF using PyMuPDF (fitz)."""
    pages: list[str] = []
    with fitz.open(pdf_path) as doc:
        for page in doc:
            pages.append(page.get_text("text"))
    return "\n".join(pages)


# ---------------------------------------------------------------------------
# LaTeX + BibTeX parsing
# ---------------------------------------------------------------------------

def _parse_latex_paper(
    tex_text: str,
    tex_path: Path,
    bib_path: str | Path | None = None,
    *,
    refs_only: bool = False,
) -> ParsedDocument:
    """Parse a LaTeX paper and its associated .bib file or thebibliography block."""
    title_match = re.search(r"\\title\{([^}]+)\}", tex_text)
    title = _clean_latex(title_match.group(1)) if title_match else None

    # Strip comments
    cleaned = re.sub(r"(?<!\\)%.*", "", tex_text)

    # Extract bibliography
    references: list[ParsedReference] = []
    bib_files: list[Path] = []
    if bib_path is not None:
        bib_files.append(Path(bib_path))
    else:
        for m in re.finditer(r"\\(?:bibliography|addbibresource)\{([^}]+)\}", cleaned):
            for name in m.group(1).split(","):
                name = name.strip()
                if not name.endswith(".bib"):
                    name = f"{name}.bib"
                candidate = tex_path.parent / name
                if candidate.exists():
                    bib_files.append(candidate)

    for bf in bib_files:
        references.extend(_parse_bibtex_file(bf))

    # Also check inline \begin{thebibliography}...\end{thebibliography}
    bib_env = re.search(
        r"\\begin\{thebibliography\}.*?\n(.*?)\\end\{thebibliography\}",
        cleaned,
        re.DOTALL,
    )
    body_text = cleaned
    if bib_env:
        body_text = cleaned[: bib_env.start()]
        references.extend(_parse_latex_thebibliography(bib_env.group(1)))

    # Split sections (skipped when refs_only=True)
    if refs_only:
        sections: dict[str, str] = {}
        inline_citations: list[InlineCitation] = []
        unlinked_mentions: list[UnlinkedMention] = []
    else:
        sections = _split_latex_sections(body_text)
        inline_citations = _extract_inline_citations(sections, references, is_latex=True)
        unlinked_mentions = _extract_unlinked_mentions(sections, inline_citations)

    return ParsedDocument(
        source_path=str(tex_path),
        file_type="tex",
        title=title,
        sections=sections,
        inline_citations=inline_citations,
        references=references,
        unlinked_mentions=unlinked_mentions,
    )


def _split_latex_sections(body_text: str) -> dict[str, str]:
    section_re = re.compile(r"\\(?:section|subsection)\*?\{([^}]+)\}")
    matches = list(section_re.finditer(body_text))
    if not matches:
        return {"Body": _clean_latex(body_text)}

    sections: dict[str, str] = {}
    preamble = body_text[: matches[0].start()].strip()
    doc_start = preamble.find(r"\begin{document}")
    if doc_start != -1:
        preamble = preamble[doc_start + len(r"\begin{document}") :].strip()
    if preamble:
        sections["Introduction/Preamble"] = preamble

    for idx, match in enumerate(matches):
        name = _clean_latex(match.group(1))
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body_text)
        content = body_text[start:end].strip()
        end_doc = content.find(r"\end{document}")
        if end_doc != -1:
            content = content[:end_doc].strip()
        sections[name] = content
    return sections


def _parse_bibtex_file(bib_path: Path) -> list[ParsedReference]:
    """Parse a .bib file into ParsedReference objects."""
    content = bib_path.read_text(encoding="utf-8", errors="replace")
    return parse_bibtex_string(content)


def parse_bibtex_string(content: str) -> list[ParsedReference]:
    """Parse BibTeX entries from a raw string."""
    refs: list[ParsedReference] = []
    entry_start_re = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", re.IGNORECASE)
    pos = 0
    while True:
        match = entry_start_re.search(content, pos)
        if not match:
            break
        entry_type = match.group(1).lower()
        key = match.group(2).strip()
        if entry_type in {"string", "preamble", "comment"}:
            pos = match.end()
            continue

        # Balance braces to find end of entry
        brace_depth = 1
        idx = match.end()
        while idx < len(content) and brace_depth > 0:
            if content[idx] == "{":
                brace_depth += 1
            elif content[idx] == "}":
                brace_depth -= 1
            idx += 1

        raw_entry = content[match.start() : idx]
        fields_body = content[match.end() : idx - 1]
        pos = idx

        fields = _parse_bibtex_fields(fields_body)
        title = _clean_latex(fields.get("title", "")) or None
        authors_raw = fields.get("author", "")
        authors = [
            _clean_latex(a.strip())
            for a in re.split(r"\s+and\s+", authors_raw, flags=re.IGNORECASE)
            if a.strip()
        ]
        year_val = None
        if "year" in fields:
            ym = re.search(r"\d{4}", fields["year"])
            if ym:
                year_val = int(ym.group(0))

        venue = _clean_latex(
            fields.get("booktitle")
            or fields.get("journal")
            or fields.get("publisher")
            or fields.get("howpublished")
            or ""
        ) or None
        doi = _clean_doi(fields.get("doi"))
        url = fields.get("url", "").strip() or None
        if not doi and url and "doi.org/" in url:
            dm = DOI_RE.search(url)
            if dm:
                doi = dm.group(1).rstrip(".,;)")

        confidence = 0.95 if (title and (authors or year_val)) else 0.6
        refs.append(
            ParsedReference(
                ref_id=key,
                raw_text=raw_entry.strip(),
                title=title,
                authors=authors,
                year=year_val,
                venue=venue,
                doi=doi,
                url=url,
                bibtex_key=key,
                parse_confidence=confidence,
            )
        )
    return refs


def _parse_bibtex_fields(body: str) -> dict[str, str]:
    """Extract key = {value} or key = "value" pairs from a BibTeX entry body."""
    fields: dict[str, str] = {}
    i = 0
    n = len(body)
    while i < n:
        # Skip whitespace and commas
        while i < n and body[i] in " \t\r\n,":
            i += 1
        if i >= n:
            break
        key_match = re.match(r"([A-Za-z0-9_\-]+)\s*=\s*", body[i:])
        if not key_match:
            i += 1
            continue
        key = key_match.group(1).lower()
        i += key_match.end()
        if i >= n:
            break

        if body[i] == "{":
            depth = 1
            i += 1
            start = i
            while i < n and depth > 0:
                if body[i] == "{":
                    depth += 1
                elif body[i] == "}":
                    depth -= 1
                i += 1
            val = body[start : i - 1]
        elif body[i] == '"':
            i += 1
            start = i
            while i < n and body[i] != '"':
                if body[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                i += 1
            val = body[start:i]
            i += 1
        else:
            start = i
            while i < n and body[i] not in ",\r\n}":
                i += 1
            val = body[start:i].strip()

        fields[key] = re.sub(r"\s+", " ", val).strip()
    return fields


def _parse_latex_thebibliography(block: str) -> list[ParsedReference]:
    items = re.split(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", block)
    refs: list[ParsedReference] = []
    for i in range(1, len(items), 2):
        key = items[i].strip()
        raw_text = _clean_latex(items[i + 1].strip()) if i + 1 < len(items) else ""
        ref = _parse_unstructured_reference(ref_id=key, raw_text=raw_text)
        ref.bibtex_key = key
        refs.append(ref)
    return refs


def _clean_latex(text: str) -> str:
    text = re.sub(r"\\textbf\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\\textit\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\\emph\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\\url\{([^}]*)\}", r"\1", text)
    text = text.replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# Markdown / Plain Text / PDF Text Parsing
# ---------------------------------------------------------------------------

def _parse_text_paper(
    raw_text: str,
    source_path: str,
    file_type: Literal["pdf", "tex", "md", "txt"],
    *,
    refs_only: bool = False,
) -> ParsedDocument:
    """Parse Markdown, plain text, or extracted PDF text."""
    lines = raw_text.splitlines()
    title: str | None = None
    for line in lines[:20]:
        stripped = line.strip()
        if stripped.startswith("# "):
            title = stripped.lstrip("# ").strip()
            break
        if stripped and not stripped.startswith(("Abstract", "ABSTRACT")) and title is None:
            title = stripped
            break

    # Split body vs references (use the last matching heading to skip ToC entries)
    ref_matches = list(REF_HEADING_RE.finditer(raw_text))
    ref_match = ref_matches[-1] if ref_matches else None
    if ref_match:
        body_text = raw_text[: ref_match.start()].strip()
        ref_text = raw_text[ref_match.end() :].strip()
    else:
        body_text = raw_text
        ref_text = ""

    references = _parse_reference_block(ref_text) if ref_text else []
    if refs_only:
        sections: dict[str, str] = {}
        inline_citations: list[InlineCitation] = []
        unlinked_mentions: list[UnlinkedMention] = []
    else:
        sections = _split_markdown_sections(body_text)
        inline_citations = _extract_inline_citations(sections, references, is_latex=False)
        unlinked_mentions = _extract_unlinked_mentions(sections, inline_citations)

    return ParsedDocument(
        source_path=source_path,
        file_type=file_type,
        title=title,
        sections=sections,
        inline_citations=inline_citations,
        references=references,
        unlinked_mentions=unlinked_mentions,
    )


def _split_markdown_sections(body_text: str) -> dict[str, str]:
    heading_re = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)
    matches = list(heading_re.finditer(body_text))
    if not matches:
        return {"Body": body_text.strip()}

    sections: dict[str, str] = {}
    preamble = body_text[: matches[0].start()].strip()
    if preamble:
        sections["Preamble"] = preamble

    for idx, match in enumerate(matches):
        name = match.group(2).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body_text)
        sections[name] = body_text[start:end].strip()
    return sections


def _preprocess_reference_text(ref_text: str) -> str:
    """Clean PDF line-wrap artifacts, page numbers, and split URLs in a reference block."""
    lines = ref_text.splitlines()
    cleaned_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        # Skip standalone page numbers (e.g. "12" or "Page 12")
        if re.match(r"^(?:page\s+)?\d{1,3}$", stripped, re.IGNORECASE):
            continue
        # Join URLs/DOIs wrapped across lines (e.g. line ending in '/' or 'doi:' followed by path)
        if (
            cleaned_lines
            and stripped
            and " " not in stripped
            and re.search(r"(?:https?://\S*/|doi:\s*10\.\d+/)$", cleaned_lines[-1], re.IGNORECASE)
        ):
            cleaned_lines[-1] = cleaned_lines[-1] + stripped
            continue
        cleaned_lines.append(line)

    joined = "\n".join(cleaned_lines)
    # Rejoin hyphenated word wraps (e.g. "inves-\ntigation" -> "investigation")
    joined = re.sub(r"([a-z]{2,})-\n([a-z]{2,})", r"\1\2", joined)
    return joined


def _looks_like_new_apa_reference(line: str) -> bool:
    """Return True if a line appears to start a new APA/Harvard reference entry."""
    s = line.strip()
    if not s:
        return False
    # Never start a new reference on a URL, DOI, or "Retrieved from" continuation
    if re.match(r"^(?:https?://|doi:|10\.\d{4,9}/|retrieved\s+from|available\s+at)", s, re.IGNORECASE):
        return False
    # Standard "Surname, A." or "Surname, A. B."
    if re.match(r"^[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'\-]{1,30},\s+[A-ZÀ-ÖØ-Þ]", s):
        return True
    # Organization / Group author followed by (Year), e.g. "Sport Canada. (2016)."
    if re.match(r"^[A-ZÀ-ÖØ-Þ][A-Za-z0-9\s,&'\-\.]{2,60}\((?:19|20)\d{2}[a-z]?\)", s):
        return True
    return False


def _parse_reference_block(ref_text: str) -> list[ParsedReference]:
    """Split a bibliography text block into individual ParsedReference objects."""
    cleaned_text = _preprocess_reference_text(ref_text).strip()
    if not cleaned_text:
        return []

    # Try [1] style first
    bracket_splits = re.split(r"(?m)^\[(\d{1,3})\]\s*", cleaned_text)
    if len(bracket_splits) > 2:
        refs: list[ParsedReference] = []
        for i in range(1, len(bracket_splits), 2):
            ref_id = bracket_splits[i].strip()
            raw = re.sub(r"\s+", " ", bracket_splits[i + 1]).strip()
            if raw:
                refs.append(_parse_unstructured_reference(ref_id, raw))
        return refs

    # Try "1. " numbered style (1-3 digits only, so wrapped years like "2012." don't split)
    numbered_splits = re.split(r"(?m)^(\d{1,3})\.\s+", cleaned_text)
    if len(numbered_splits) > 2:
        refs = []
        for i in range(1, len(numbered_splits), 2):
            ref_id = numbered_splits[i].strip()
            raw = re.sub(r"\s+", " ", numbered_splits[i + 1]).strip()
            if raw:
                refs.append(_parse_unstructured_reference(ref_id, raw))
        return refs

    # Blank-line separated chunks (e.g. Markdown or spaced bibliographies)
    chunks = [c.strip() for c in re.split(r"\n\s*\n", cleaned_text) if c.strip()]
    if len(chunks) == 1 and "\n" in chunks[0]:
        # Single block of wrapped PDF lines: group continuation lines into each reference
        grouped: list[str] = []
        for raw_line in chunks[0].splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if grouped and not _looks_like_new_apa_reference(line):
                grouped[-1] = f"{grouped[-1]} {line}"
            else:
                grouped.append(line)
        chunks = grouped

    refs = []
    for idx, chunk in enumerate(chunks, start=1):
        clean = re.sub(r"\s+", " ", chunk).strip()
        clean = re.sub(r"^[-*]\s+", "", clean)
        if clean:
            refs.append(_parse_unstructured_reference(str(idx), clean))
    return refs


def _parse_unstructured_reference(ref_id: str, raw_text: str) -> ParsedReference:
    """Heuristically extract DOI, URL, year, authors, title, and venue from a raw citation."""
    doi_match = DOI_RE.search(raw_text)
    doi = _clean_doi(doi_match.group(1)) if doi_match else None

    url_match = URL_RE.search(raw_text)
    url = url_match.group(0).rstrip(".,;)") if url_match else None

    year_match = YEAR_RE.search(raw_text)
    year = int(re.sub(r"[a-z]$", "", year_match.group(1))) if year_match else None

    # Attempt heuristic split: Authors (Year). Title. Venue.
    # Or Authors, "Title," Venue, Year.
    authors: list[str] = []
    title: str | None = None
    venue: str | None = None
    confidence = 0.45

    quoted_title = re.search(r'[“"]([^"”]{8,})["”]', raw_text)
    if quoted_title:
        title = quoted_title.group(1).strip().rstrip(".,")
        before = raw_text[: quoted_title.start()].strip().rstrip(",.")
        if before:
            authors = _split_authors(before)
        after = raw_text[quoted_title.end() :].strip().lstrip(",. ")
        if after:
            venue = _strip_trailing_links_and_year(after)
        confidence = 0.8 if (authors and title) else 0.6
    elif year_match:
        before_year = raw_text[: year_match.start()].strip().rstrip("(., ")
        after_year = raw_text[year_match.end() :].strip().lstrip(").,: ")
        if before_year:
            authors = _split_authors(before_year)
        # Split after_year by sentence period
        parts = [p.strip() for p in re.split(r"\.\s+", after_year, maxsplit=2) if p.strip()]
        if parts:
            title = parts[0].rstrip(".")
        if len(parts) > 1:
            venue = _strip_trailing_links_and_year(parts[1])
        confidence = 0.75 if (authors and title and len(title) > 10) else 0.5
    else:
        # Fallback: split by periods
        parts = [p.strip() for p in re.split(r"\.\s+", raw_text, maxsplit=2) if p.strip()]
        if len(parts) >= 2:
            authors = _split_authors(parts[0])
            title = parts[1].rstrip(".")
            if len(parts) > 2:
                venue = _strip_trailing_links_and_year(parts[2])
            confidence = 0.55

    return ParsedReference(
        ref_id=ref_id,
        raw_text=raw_text,
        title=title,
        authors=authors,
        year=year,
        venue=venue,
        doi=doi,
        url=url,
        parse_confidence=confidence,
    )


def _split_authors(raw_authors: str) -> list[str]:
    cleaned = re.sub(r"\band\b", ",", raw_authors)
    parts = [p.strip(" ,.") for p in cleaned.split(",") if p.strip(" ,.")]
    # Rejoin "Last, F." if initials are short
    merged: list[str] = []
    for part in parts:
        if merged and len(part) <= 4 and "." in part:
            merged[-1] = f"{merged[-1]}, {part}"
        else:
            merged.append(part)
    return merged


def _strip_trailing_links_and_year(text: str) -> str | None:
    text = URL_RE.sub("", text)
    text = DOI_RE.sub("", text)
    text = re.sub(r"\b(?:doi|url)\s*:?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip(" .,;:")
    return text or None


def _clean_doi(doi: str | None) -> str | None:
    if not doi:
        return None
    cleaned = doi.strip().rstrip(".,;)")
    cleaned = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", cleaned, flags=re.IGNORECASE)
    return cleaned or None


# ---------------------------------------------------------------------------
# Inline citation & unlinked mention extraction
# ---------------------------------------------------------------------------

def _split_sentences(text: str) -> list[str]:
    """Split text into sentences while preserving citation brackets/parens."""
    # Simple sentence splitter avoiding common abbreviations
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\\\[])", text.strip())
    return [re.sub(r"\s+", " ", s).strip() for s in sentences if s.strip()]


def _expand_numeric_ids(spec: str) -> list[str]:
    ids: list[str] = []
    for part in spec.split(","):
        part = part.strip()
        range_match = re.match(r"^(\d+)\s*[-–]\s*(\d+)$", part)
        if range_match:
            start, end = int(range_match.group(1)), int(range_match.group(2))
            if start <= end and (end - start) <= 50:
                ids.extend(str(n) for n in range(start, end + 1))
            else:
                ids.append(part)
        elif part:
            ids.append(part)
    return ids


def _resolve_author_year_ref_ids(
    cite_group: str,
    references: list[ParsedReference],
) -> list[str]:
    """Match an (Author, Year) citation to a ParsedReference ref_id if possible."""
    resolved: list[str] = []
    for item in cite_group.split(";"):
        item = item.strip()
        ym = YEAR_RE.search(item)
        year = int(re.sub(r"[a-z]$", "", ym.group(1))) if ym else None
        first_word = re.match(r"([A-Z][A-Za-z\-']+)", item)
        surname = first_word.group(1).lower() if first_word else ""

        matched_id: str | None = None
        for ref in references:
            if year is not None and ref.year != year:
                continue
            author_blob = " ".join(ref.authors).lower()
            if surname and (surname in author_blob or surname in ref.raw_text.lower()):
                matched_id = ref.ref_id
                break

        resolved.append(matched_id if matched_id else item)
    return resolved


def _extract_inline_citations(
    sections: dict[str, str],
    references: list[ParsedReference],
    is_latex: bool = False,
) -> list[InlineCitation]:
    citations: list[InlineCitation] = []
    for section_name, section_text in sections.items():
        for sentence in _split_sentences(section_text):
            if is_latex:
                for m in LATEX_CITE_RE.finditer(sentence):
                    keys = [k.strip() for k in m.group(1).split(",") if k.strip()]
                    citations.append(
                        InlineCitation(
                            marker=m.group(0),
                            ref_ids=keys,
                            claim_sentence=sentence,
                            section=section_name,
                        )
                    )
            else:
                for m in NUMERIC_CITE_RE.finditer(sentence):
                    citations.append(
                        InlineCitation(
                            marker=m.group(0),
                            ref_ids=_expand_numeric_ids(m.group(1)),
                            claim_sentence=sentence,
                            section=section_name,
                        )
                    )
                for m in AUTHOR_YEAR_CITE_RE.finditer(sentence):
                    citations.append(
                        InlineCitation(
                            marker=m.group(0),
                            ref_ids=_resolve_author_year_ref_ids(m.group(1), references),
                            claim_sentence=sentence,
                            section=section_name,
                        )
                    )
    return citations


def _extract_unlinked_mentions(
    sections: dict[str, str],
    inline_citations: list[InlineCitation],
) -> list[UnlinkedMention]:
    cited_sentences = {c.claim_sentence for c in inline_citations}
    mentions: list[UnlinkedMention] = []
    seen: set[tuple[str, str]] = set()

    for section_name, section_text in sections.items():
        for sentence in _split_sentences(section_text):
            # Bare URLs in body
            for m in URL_RE.finditer(sentence):
                url = m.group(0).rstrip(".,;)")
                if sentence not in cited_sentences and (url, sentence) not in seen:
                    seen.add((url, sentence))
                    mentions.append(
                        UnlinkedMention(
                            text=url,
                            mention_type="bare_url",
                            context_sentence=sentence,
                            section=section_name,
                        )
                    )

            # Dataset / tool mentions without a formal citation in that sentence
            if sentence not in cited_sentences:
                for pattern in (KNOWN_DATASETS_RE, GENERIC_DATASET_RE):
                    for m in pattern.finditer(sentence):
                        name = m.group(1).strip()
                        if (name, sentence) not in seen:
                            seen.add((name, sentence))
                            mentions.append(
                                UnlinkedMention(
                                    text=name,
                                    mention_type="dataset_or_tool",
                                    context_sentence=sentence,
                                    section=section_name,
                                )
                            )
    return mentions
