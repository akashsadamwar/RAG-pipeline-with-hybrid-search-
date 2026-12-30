# RAG pipeline with hybrid search

Answers questions over a company's internal documents and cites the source of each claim.

Every question runs a vector search and a BM25 keyword search in one Postgres query. Reciprocal rank
fusion merges the two lists, a reranker keeps the best 20 chunks, and Claude answers from those.

| Part | Uses |
| --- | --- |
| Parsing and chunking | Unstructured, split at headings |
| Embeddings and reranking | Voyage `voyage-4` and `rerank-3` |
| Storage and search | Postgres 17 with pgvector and pg_textsearch |
| Answers | Claude Opus 5.6 with built-in citations |
| API and web page | FastAPI, streaming server-sent events, and Next.js |
| Evaluation | Recall and MRR in plain code, answer quality with Ragas |

## Run it

You need Docker, [uv](https://docs.astral.sh/uv/), a [Voyage key](https://dashboard.voyageai.com/)
and a [Claude API key](https://platform.claude.com/settings/keys).

```sh
cp .env.example .env              # then add your two keys
docker compose up -d --build --wait
uv sync
uv run rag init-db

./scripts/fetch_sample_docs.sh    # 518 pages of the public GitLab handbook
uv run rag ingest data/handbook/content/handbook --base-url https://handbook.gitlab.com/handbook

uv run rag ask "How many weeks of parental leave do US team members get?"
uv run rag serve                  # http://127.0.0.1:8000/docs
```

For the web page, leave `rag serve` running and, in a second terminal with Node 22.18 or later:

```sh
cd web
npm ci
npm run dev                       # http://127.0.0.1:3000
```

Set `RAG_API_URL` if the API runs somewhere else.

On Windows, use PowerShell, and run `fetch_sample_docs.sh` in Git Bash.

If port 5432 is taken, change it in `.env`, in both `DB_PORT` and `DATABASE_URL`, before
`docker compose up`. For the tests, also set `TEST_DATABASE_URL`.

Voyage limits accounts without a payment method much more tightly. If indexing stops with a rate
limit error, [add one](https://docs.voyageai.com/docs/rate-limits); the free tokens still apply. Files
already indexed are skipped when you run it again.

To look around without keys, set `PROVIDER=offline` in `.env`. Indexing, `rag search` and
`rag evaluate` then work, but the stand-in embeddings match words rather than meaning, so its
vector and hybrid scores say nothing about the real pipeline. `rag ask` always needs a Claude key.

## Use your own documents

```sh
uv run rag ingest path/to/folder --prune
```

It reads `.md`, `.html`, `.docx`, `.txt` and, after `uv sync --extra pdf`, `.pdf`. Running it again
only processes files that changed. `--prune` also removes indexed documents that are no longer in the
folder, including the sample pages.

Document text is sent to Voyage and Anthropic. Check their data terms before indexing anything
confidential.

## Measure it

```sh
uv run rag evaluate                             # the dev questions, while you tune
uv run rag evaluate --split test                # the numbers to report
uv run --extra evals rag evaluate --answers     # also answers and judges each question; costs money
```

The golden set, `evals/golden.jsonl`, holds 64 questions about the sample handbook.

| Type | Questions | Checks |
| --- | --- | --- |
| `exact`, `paraphrase` | 32 | Simple lookups, in the documents' words or in other words |
| `multi_hop` | 8 | Answers that need two facts, which both have to be found |
| `ambiguous` | 6 | Vague questions whose answer depends on something |
| `edge_case` | 8 | Typos, bare keywords, false assumptions, replaced rules, another language |
| `unanswerable` | 10 | Questions the documents do not answer, where the pipeline must say so |

**All 64 are drafts.** Claude wrote them from the pages, and none is a real user question. Someone who
knows the subject has to approve each one, and every score report says how many are approved:

```sh
uv run rag golden review --by "Your name"       # shows each question, answer and source passage
```

An approval covers the row as it was. Editing the question, answer or passages makes it a draft again.

**Keep `test` out of tuning.** `dev` is for trying things out. The two never share a passage, and
missed `test` questions are counted but not listed. Reports show the version of the golden set, which
changes with any question, answer, passage or split.

**Add production failures.** "Report a wrong answer" on the web page saves the question and answer.

```sh
uv run rag golden reports                       # what people reported
uv run rag golden add --report 3                # asks for the right answer and its passages
```

`golden add` without `--report` adds any other question. This repository is public, so remove names
and other private details from a question before you commit it.

**Compare every change.** `evals/baseline.json` holds the scores to beat, for each set of models.
`rag evaluate --check` fails when one drops by more than 0.03 for search or 0.05 for answers. After a
change you want to keep, or an edit to the golden set, run it with `--save-baseline` and commit the file.

- `ci.yml` runs on every push without keys. It uses the stand-in embeddings, so it catches broken
  chunking and search code but says nothing about real quality.
- `scores.yml` runs the real models on `main` whenever the code, models, prompt or golden set change.
  It needs `VOYAGE_API_KEY` and `ANTHROPIC_API_KEY` as repository secrets, and a baseline that you save
  once with `rag evaluate --answers --save-baseline`. Without the keys it only shows a warning.

`rag evaluate` stops first if a golden passage is not in the index, because then the documents or the
golden set changed, not the search. Once you index your own documents, write a new set from questions
people really ask.

## Test it

```sh
docker compose exec db createdb -U rag rag_test
uv run pytest
```

The tests need Postgres but no keys. The web page has its own: `cd web && npm test`.
GitHub runs both, and builds the database image, on every push.

## API

- `POST /api/search` with `{"question": "..."}` returns the ranked chunks.
- `POST /api/ask` with the same body streams events: one `sources`, then `text` and `citation`
  (each citation belongs to the text just before it), then `done` or `error`.
- `POST /api/reports` with `{"question": "...", "answer": "...", "comment": "..."}` saves a wrong answer.

There is no sign-in yet. Every request is served as `TENANT_ID` (default 1), and `rag serve` listens
on this machine only. Replace `get_tenant_id` in `src/hybrid_rag/api.py` before exposing it.

If a safety check makes Claude decline a question, the API retries it on a fallback Claude model.
