# Academic Citation & Link Audit Report

- **Document:** `samples\draft.md`
- **Title:** ﻿# Sample Draft
- **Generated At:** 2026-12-14T03:35:07.783231+00:00

## Summary

| Metric | Count |
| --- | ---: |
| Total References | 1 |
| Inline Citations | 1 |
| Unlinked Mentions | 2 |
| Total Findings | 4 |

### Findings by Category

| Category | Count |
| --- | ---: |
| `broken_link` | 1 |
| `missing_citation` | 2 |
| `missing_link` | 1 |

## Findings by Severity

### HIGH (1)

- **[URL-001] `broken_link`**: Link 'https://example.invalid/not-found-test' is unreachable ([Errno 11001] getaddrinfo failed).
  - URL: `https://example.invalid/not-found-test`
  - Evidence: `status=None, soft_404=False`

### MEDIUM (3)

- **[LINK-001] `missing_link`** `[ref: 1]`: Reference [1] omits a DOI/URL, but a canonical link exists: https://doi.org/10.48550/arxiv.1706.03762
  - Evidence: `Vaswani, A., et al. (2017). Attention Is All You Need. Advances in Neural Information Processing Systems, 30.`
  - Expected: `None` | Observed: `{'doi': '10.48550/arxiv.1706.03762', 'open_access_url': 'https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html'}`
  - Suggested Reference: Vaswani, A, et al (2017). Attention Is All You Need. Advances in Neural Information Processing Systems, 30. https://doi.org/10.48550/arxiv.1706.03762
  - Suggested BibTeX:
    ```bibtex
    @article{ref_1,
      title = {Attention Is All You Need},
      author = {Vaswani and A and et al},
      year = {2017},
      journal = {Advances in Neural Information Processing Systems, 30},
      doi = {10.48550/arxiv.1706.03762},
      url = {https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html},
    }
    ```
- **[CITE-002] `missing_citation`**: Bare URL 'https://api.openalex.org/works/W2741809807' appears in the body without a formal reference entry.
  - URL: `https://api.openalex.org/works/W2741809807`
  - Evidence: `For a real link check, see [OpenAlex](https://api.openalex.org/works/W2741809807).`
- **[CITE-003] `missing_citation`**: Bare URL 'https://example.invalid/not-found-test' appears in the body without a formal reference entry.
  - URL: `https://example.invalid/not-found-test`
  - Evidence: `A broken check is [Dead Link](https://example.invalid/not-found-test).`
