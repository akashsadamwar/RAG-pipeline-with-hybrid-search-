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
uv run rag evaluate                             # search only
uv run --extra evals rag evaluate --answers     # also answers and judges every question; costs money
```

The golden set, `evals/golden.jsonl`, holds 40 questions about the sample handbook: 16 paraphrased,
16 with exact names or codes, and 8 the documents cannot answer. Each answerable question carries its
correct answer and every known passage that supports it, so finding any one of them counts.

`rag evaluate` lists the questions search missed. It stops first if a golden passage is not in the
index, because that means the documents or the golden set changed, not that search got worse.

The questions and answers were written and checked against the pages by Claude, not by a person who
knows the subject. Once you index your own documents, write a new set from questions people really ask.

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

There is no sign-in yet. Every request is served as `TENANT_ID` (default 1), and `rag serve` listens
on this machine only. Replace `get_tenant_id` in `src/hybrid_rag/api.py` before exposing it.

If a safety check makes Claude decline a question, the API retries it on a fallback Claude model.
