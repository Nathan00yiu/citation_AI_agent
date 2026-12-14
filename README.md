# Academic Citation & Link Audit Agent (`cite-audit`)

A modular Python CLI and library that reviews research papers (`.pdf`, `.tex` + `.bib`, `.md`, or `.txt`) to verify reference accuracy against **OpenAlex** and **CrossRef**, check **URL/DOI reachability** (including soft-404s), detect **missing links or citations**, and evaluate whether cited abstracts actually support in-text claims.

---

## Try the program: 

Local host:

``` 
cite-audit serve

```

OR


https://nathan00yiu.github.io/citation_AI_agent/

---

## Why This Tool?

Modern manuscripts—especially AI-assisted drafts—often suffer from subtle citation bugs:
- **Hallucinated or unindexed references** that look plausible but do not exist.
- **Broken links & soft-404 DOIs** that return HTTP `200` with `"DOI Not Found"` or `"Page not found"`.
- **Metadata drift** (wrong publication year, misspelled title, mismatched authors).
- **Omitted canonical links** (`missing_link`) when a verified DOI or open-access URL exists.
- **Orphan bibliography entries**, **dangling inline citations**, or **bare URLs / dataset mentions** without formal citations.
- **Claim mismatches** where the cited paper's abstract does not support the sentence citing it.

`cite-audit` combines **deterministic verification tools** with **scoped Pydantic AI agents** under a strict anti-hallucination rule: the LLM never invents or outputs a URL, DOI, author, or year unless it came directly from your document or an API response.

---

## Architecture

```text
citation_AI_agent/
├── pyproject.toml
├── src/
│   ├── models.py               # Pydantic schemas (ParsedDocument, CitationAuditReport, ReferenceFinding)
│   ├── parser.py               # PDF (PyMuPDF), LaTeX + BibTeX, and Markdown/text parser
│   ├── agent.py                # Scoped Pydantic AI orchestration + anti-hallucination guards
│   ├── reporter.py             # Generates audit_report.json and severity-grouped audit_report.md
│   ├── cli.py                  # Typer CLI entrypoint (cite-audit)
│   └── tools/
│       ├── url_checker.py      # Async httpx URL/DOI checker (HEAD -> GET fallback, soft-404 detection)
│       ├── scholarly_lookup.py # OpenAlex & CrossRef APIs with SQLite cache & rate-limit backoff
│       └── cross_ref_audit.py  # Deterministic cross-reference & missing-link auditor
└── tests/
    ├── test_parser.py
    ├── test_tools.py
    └── test_agent_e2e.py
```

---

## Installation

Requires **Python 3.11+**.

Using `uv` (recommended):

```bash
uv venv .venv --python 3.13
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

uv pip install -e ".[dev]"
```

Or using standard `pip`:

```bash
python -m venv .venv
pip install -e ".[dev]"
```

Verify the CLI is installed:

```bash
cite-audit --help
```

---

## Configuration (LLM & Polite API Headers)

You can run `cite-audit` in **deterministic-only mode** (`--no-llm`) with zero API keys, or connect any OpenAI-compatible provider (**OpenAI**, **OpenRouter**, or local **Ollama**) via environment variables:

| Variable | Description | Example |
| --- | --- | --- |
| `LLM_BASE_URL` | OpenAI-compatible API base URL | `https://api.openai.com/v1`, `https://openrouter.ai/api/v1`, `http://localhost:11434/v1` |
| `LLM_API_KEY` | API key for the provider (optional for local Ollama) | `sk-...` |
| `LLM_MODEL` | Model name to use | `gpt-4o-mini`, `anthropic/claude-3.5-sonnet`, `llama3.1` |
| `SCHOLARLY_MAILTO` | Contact email sent in OpenAlex/CrossRef `User-Agent` polite pool headers | `you@university.edu` |

**Example (PowerShell):**

```powershell
$env:LLM_BASE_URL = "https://openrouter.ai/api/v1"
$env:LLM_API_KEY  = "sk-or-..."
$env:LLM_MODEL    = "openai/gpt-4o-mini"
$env:SCHOLARLY_MAILTO = "researcher@example.edu"
```

**Example (Local Ollama):**

```bash
export LLM_BASE_URL="http://localhost:11434/v1"
export LLM_MODEL="llama3.1"
```

### What the LLM is (and isn't) used for
To keep audits fast, cheap, and grounded, the LLM is **only** invoked for:
1. **Low-confidence reference parsing** (`parse_confidence < 0.7`) on messy/unstructured bibliography strings.
2. **Candidate disambiguation** when OpenAlex/CrossRef return close near-matches (e.g., preprint vs. conference proceedings).
3. **Claim-to-abstract verification** (`supported`, `weakly_supported`, `unsupported`).

All URL checks, DOI resolutions, scholarly lookups, cross-reference checks, and metadata comparisons are **100% deterministic**.

---

## CLI & Web UI Tutorial

### 0. Launch the Drag-and-Drop HTML Web Platform

Start the local web server and open `http://127.0.0.1:8000` in your browser:

```bash
cite-audit serve --port 8000
```

Drag and drop any `.pdf`, `.tex` (+ optional `.bib`), `.md`, or `.txt` paper to view broken links, missing DOIs/URLs, metadata mismatches, and copyable BibTeX fixes—or export `audit_report.json` / `audit_report.md`.

### 1. Audit a Markdown or PDF Paper (CLI)

```bash
cite-audit path/to/paper.pdf --out-dir ./audit_results
```

This writes two files into `./audit_results`:
- `audit_report.json` — structured `CitationAuditReport` JSON.
- `audit_report.md` — human-readable summary grouped by severity (`critical`, `high`, `medium`, `low`, `info`), complete with ready-to-paste BibTeX and formatted reference fixes.

### 2. Audit a LaTeX Paper with a `.bib` File

`cite-audit` automatically detects `\bibliography{...}` or `\addbibresource{...}` in `.tex` files, or you can pass `--bib` explicitly:

```bash
cite-audit paper.tex --bib references.bib --out-dir ./audit_results
```

### 3. Run Deterministic Checks Only (Offline / No LLM)

Skip LLM calls and run URL reachability, OpenAlex/CrossRef verification, metadata diffing, and cross-reference auditing:

```bash
cite-audit paper.md --no-llm --out-dir ./audit_results
```

### 4. Override LLM Settings via Flags

```bash
cite-audit paper.md \
  --base-url https://openrouter.ai/api/v1 \
  --api-key "$LLM_API_KEY" \
  --model openai/gpt-4o-mini \
  -o ./out
```

---

## Python Library Tutorial

You can also use the modules directly in your own Python scripts or pipelines:

```python
import asyncio
from src.agent import CitationAuditAgent
from src.parser import parse_document
from src.reporter import write_reports

async def main() -> None:
    # 1. Parse .pdf, .tex, or .md
    doc = parse_document("paper.tex", bib_path="refs.bib")

    # 2. Run the audit (set enable_llm=False for deterministic-only mode)
    agent = CitationAuditAgent(enable_llm=True)
    report = await agent.audit_document(doc)

    # 3. Save JSON and Markdown reports
    json_path, md_path = write_reports(report, "./audit_results")
    print(f"Found {report.summary.total_findings} issues.")
    print(f"Reports written to {json_path} and {md_path}")

asyncio.run(main())
```

### Using Individual Tools

```python
import asyncio
from src.tools import check_url, lookup_scholarly_work

async def inspect_single_reference() -> None:
    url_status = await check_url("10.5555/3295222.3295349")
    print("Reachable:", url_status.reachable, "Final URL:", url_status.final_url)

    work = await lookup_scholarly_work(
        title="Attention Is All You Need",
        authors=["Ashish Vaswani"],
        year=2017,
    )
    if work.best_match:
        print("Canonical DOI:", work.best_match.doi)
        print("Open Access URL:", work.best_match.open_access_url)

asyncio.run(inspect_single_reference())
```

---

## Deploying: GitHub Pages Frontend + Cloud Python Backend

If you host the frontend on **GitHub Pages** (`https://nathan00yiu.github.io`) and run the Python API (`src.web:app`) separately on a cloud host (Render, Railway, Fly.io, or a VPS):

### Step 1: Deploy the Python Backend (Docker / Render / Railway / Fly.io)

This repository includes a [`Dockerfile`](Dockerfile) and [`render.yaml`](render.yaml) ready for deployment:

1. Push this repo to GitHub.
2. Create a new Web Service on **Render** (or Railway / Fly.io) pointing to this repository's `Dockerfile`.
3. Configure the following environment variables on the backend:

| Variable | Recommended Value | Purpose |
| --- | --- | --- |
| `CORS_ORIGINS` | `https://nathan00yiu.github.io` | Restricts browser API access to your GitHub Pages origin (comma-separated for multiple). |
| `MAX_UPLOAD_MB` | `15` | Caps uploaded paper size (`413 Payload Too Large` above this limit). |
| `RATE_LIMIT_PER_MINUTE` | `10` | Per-IP sliding-window rate limit (`429 Too Many Requests` when exceeded; `0` disables). |
| `ALLOW_SERVER_LLM` | `false` | Prevents public visitors from spending your server's `LLM_API_KEY` quota; users can still supply their own key in the UI. |
| `SCHOLARLY_MAILTO` | `you@example.com` | Polite contact email sent to OpenAlex & CrossRef APIs. |

Or run the container yourself on any VPS:

```bash
docker build -t citation-audit-api .
docker run -p 8000:8000 \
  -e CORS_ORIGINS="https://nathan00yiu.github.io" \
  -e MAX_UPLOAD_MB="15" \
  -e RATE_LIMIT_PER_MINUTE="10" \
  -e ALLOW_SERVER_LLM="false" \
  citation-audit-api
```

### Step 2: Enable GitHub Pages (`docs/index.html`)

1. Set `DEFAULT_DEPLOYED_BACKEND` in [`docs/index.html`](docs/index.html) (and [`src/static/index.html`](src/static/index.html)) to your deployed backend URL (e.g. `https://citation-audit-api.onrender.com`), **or** enter the URL directly in the **Backend URL** bar in the UI (saved in `localStorage`).
2. In your GitHub repository: **Settings → Pages → Build and deployment → Deploy from a branch → `main` / `/docs`**.
3. Open `https://nathan00yiu.github.io/<repo-name>/`:
   - The top status bar automatically pings `/api/health` and shows **Backend connected**, **Connecting / waking up...** (for free-tier cold starts), or **Backend sleeping or unreachable**.
   - Check **"Reference list only (skip body)"** to jump straight to the References section.

---

## Finding Categories

| Category | Typical Severity | Description |
| --- | --- | --- |
| `broken_link` | `high` | URL or DOI returned 4xx/5xx, timed out, or triggered soft-404 detection. |
| `unfound_reference` | `high` | Reference could not be matched in OpenAlex/CrossRef, or inline citation points to a non-existent ref ID. |
| `claim_mismatch` | `high` / `low` | Cited paper's abstract does not support (or only weakly supports) the in-text claim. |
| `metadata_mismatch` | `medium` | Year, title, or authors differ from canonical OpenAlex/CrossRef metadata (includes suggested BibTeX). |
| `missing_link` | `medium` | Reference omits a DOI/URL even though a canonical DOI or open-access URL was found. |
| `missing_citation` | `medium` / `low` | Bare URL or dataset/tool mentioned without a citation, or an orphan bibliography entry never cited in the body. |

---

## Running Tests

All unit and end-to-end tests use mocked HTTP/API responses (`respx`) and deterministic `FunctionModel` LLM mocks—no network access or API keys required:

```bash
python -m pytest -v
```

## Deploy

https://nathan00yiu.github.io/citation_AI_agent/