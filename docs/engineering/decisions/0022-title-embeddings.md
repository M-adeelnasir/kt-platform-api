# ADR 0022 — Embed the title or file path with each chunk

Date: 2026-12-26. Status: implemented, off by default (`EMBED_TITLES_ENABLED`).

A chunk from the middle of a file does not say which file it is from. With this option, the text sent to
the embedding model starts with `Title: <title or repository path>`. Stored, searched, and cited text does
not change, and neither does the time to answer a question.

Twenty scored development questions, nomic-embed-text, the path as title:

| Search | Recall@5 | nDCG@5 | Better / worse |
| --- | --- | --- | --- |
| Dense | 0.708 | 0.618 | |
| Dense with titles | 0.808 | 0.686 | 7 / 1 |
| Hybrid (default) | 0.875 | 0.810 | |
| Hybrid with titles | 0.900 | 0.829 | 3 / 1 |

At top 8, the number of passages an answer uses, hybrid recall goes from 0.900 to 0.925.
[Full results](../results/2026-12-26-title-embeddings.json).

```powershell
uv run python -m evals.title_embeddings --output report.json
```

It stays off because existing vectors were made without titles, and vectors of both kinds must not be
mixed. To use it, set the flag and import every source again. Repository sources record the choice in
their embedding profile, so a source created without titles must be replaced by a new one.

Only file paths in one Python codebase were measured, not document titles. The labels are not
independently reviewed, and four changed questions are weak evidence for the hybrid gain.
