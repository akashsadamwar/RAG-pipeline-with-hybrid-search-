# RAG pipeline with hybrid search

[![CI](https://github.com/akashsadamwar/RAG-pipeline-with-hybrid-search-/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/akashsadamwar/RAG-pipeline-with-hybrid-search-/actions/workflows/ci.yml)

Answers questions over a company's internal documents and cites the source of each claim.

**[Run it](#run-it)** · **[How it works](#how-it-works)** · **[Try the questions](#try-the-questions)** · **[Use your own documents](#use-your-own-documents)** · **[Measure it](#measure-it)** · **[API](#api)** · **[Status](#status)**

![The web page, with a question box and three example questions](docs/web-page.png)

## How it works

```mermaid
flowchart LR
    subgraph Indexing
        D[Documents] --> P[Parse and split<br>at headings] --> E[Embed<br>voyage-4]
    end
    E --> DB[(Postgres<br>pgvector + BM25)]
    Q([Question]) --> V[Vector search<br>by meaning]
    Q --> K[BM25 search<br>by keyword]
    DB --> V
    DB --> K
    V --> F[Merge both lists<br>best 50]
    K --> F
    F --> R[Rerank<br>best 20]
    R --> C[Claude Opus 5.6] --> A([Answer with<br>cited sources])
```

Keyword search finds exact names and codes, and vector search finds the same idea in other words.
Both run in one Postgres query. Open a step for the details and its code:

<details>
<summary><b>1. Parse and split</b></summary>

Unstructured reads each file and splits it at headings. Every chunk keeps the path of headings above it, which search uses too. Code: [`parse.py`](src/hybrid_rag/parse.py), [`ingest.py`](src/hybrid_rag/ingest.py)

</details>

<details>
<summary><b>2. Search two ways</b></summary>

pgvector compares Voyage `voyage-4` embeddings, and pg_textsearch ranks keywords with BM25. Each returns up to 50 chunks. Code: [`search.py`](src/hybrid_rag/search.py), [`schema.sql`](src/hybrid_rag/schema.sql)

</details>

<details>
<summary><b>3. Merge and rerank</b></summary>

Reciprocal rank fusion merges the two lists by position, so their different scores never have to be compared. Voyage `rerank-3` then keeps the best 20. Code: [`search.py`](src/hybrid_rag/search.py), [`providers.py`](src/hybrid_rag/providers.py)

</details>

<details>
<summary><b>4. Answer with citations</b></summary>

Claude answers from those chunks only, and its built-in citations point at the exact passage. If the answer is not there, it is told to say so. Code: [`answer.py`](src/hybrid_rag/answer.py)

</details>

<details>
<summary><b>5. Show it</b></summary>

FastAPI streams the answer to a Next.js page, where each citation number opens its source. Code: [`api.py`](src/hybrid_rag/api.py), [`web/app`](web/app)

</details>

## Run it

You need Docker and [uv](https://docs.astral.sh/uv/). On Windows, use PowerShell, and run
`fetch_sample_docs.sh` in Git Bash.

**1. Choose how to run it**

<details>
<summary><b>With real models</b></summary>

Get a [Voyage key](https://dashboard.voyageai.com/) and a [Claude API key](https://platform.claude.com/settings/keys), then add both to `.env`:

```sh
cp .env.example .env
```

Voyage limits accounts without a payment method much more tightly. If indexing stops with a rate limit
error, [add one](https://docs.voyageai.com/docs/rate-limits); the free tokens still apply. Files already
indexed are skipped when you run it again.

</details>

<details>
<summary><b>Without any keys, search only</b></summary>

Copy the settings, then set `PROVIDER=offline` in `.env`:

```sh
cp .env.example .env
```

Indexing, `rag search` and `rag evaluate` work, but the stand-in embeddings match words rather than
meaning, so vector and hybrid scores say nothing about the real pipeline. `rag ask` and answers on the
web page always need a Claude key.

</details>

**2. Start the database and index the sample documents**

```sh
docker compose up -d --build --wait
uv sync
uv run rag init-db

./scripts/fetch_sample_docs.sh    # 518 pages of the public GitLab handbook
uv run rag ingest data/handbook/content/handbook --base-url https://handbook.gitlab.com/handbook
```

**3. Ask something**

```sh
uv run rag search "parental leave"      # the best chunks; works without keys
uv run rag ask "How many weeks of parental leave do US team members get?"
uv run rag serve                        # http://127.0.0.1:8000/docs
```

**4. Open the web page.** Leave `rag serve` running and, in a second terminal with Node 22.18 or later:

```sh
cd web
npm ci
npm run dev                             # http://127.0.0.1:3000
```

<details>
<summary><b>Something went wrong?</b></summary>

| Problem | Fix |
| --- | --- |
| Port 5432 is taken | Change it in `.env`, in both `DB_PORT` and `DATABASE_URL`, before `docker compose up`. For the tests, also set `TEST_DATABASE_URL`. |
| "No Claude API key" on the web page | Set `ANTHROPIC_API_KEY` in `.env` and restart `rag serve`. |
| "Can't reach the RAG API" | Start `rag serve`, or set `RAG_API_URL` if the API runs somewhere else. |
| Indexing stops with a rate limit error | See "With real models" above, then run it again. |

</details>

## Try the questions

These come from the tuning half of the golden set. Guess first, then open one to see the expected
answer and its source. The answers are drafts written from the handbook, not output of this pipeline.

<details>
<summary><b>An exact code or name: “What is the RRSP employer match in Canada?”</b></summary>

Up to 3% of base salary, at most $2,500 CAD a year.

From: [canada-corp-benefits](https://handbook.gitlab.com/handbook/total-rewards/benefits/general-and-entity-benefits/canada-corp-benefits/)

</details>

<details>
<summary><b>Two facts from two pages: “What third-party risk assessment does Figma need, and how long is the approval good for?”</b></summary>

A full-scope assessment, good for 24 months, because Figma is Tier 3 Business Operational.

From: [critical-systems](https://handbook.gitlab.com/handbook/security/security-assurance/security-risk/storm-program/critical-systems/), [third-party-risk-management](https://handbook.gitlab.com/handbook/security/security-assurance/security-risk/third-party-risk-management/)

</details>

<details>
<summary><b>A vague question: “How do I get a bike?”</b></summary>

It depends on the country. The UK, Ireland and the Netherlands have bike-to-work schemes that save tax on a bicycle.

From: [ltd-benefits-uk](https://handbook.gitlab.com/handbook/total-rewards/benefits/general-and-entity-benefits/ltd-benefits-uk/), [gitlab-ireland-ltd](https://handbook.gitlab.com/handbook/total-rewards/benefits/general-and-entity-benefits/gitlab-ireland-ltd/), [bv-benefits-netherlands](https://handbook.gitlab.com/handbook/total-rewards/benefits/general-and-entity-benefits/bv-benefits-netherlands/)

</details>

<details>
<summary><b>A typo: “whats teh minimun pasword lenght”</b></summary>

12 characters.

From: [password-standard](https://handbook.gitlab.com/handbook/security/policies_and_standards/password-standard/)

</details>

<details>
<summary><b>Something the documents do not say: “What is the company car allowance in Norway?”</b></summary>

The right answer is "I couldn't find that in the documents." A confident guess counts as a failure.

</details>

See [all 64 questions](evals/golden.jsonl).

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

The golden set, [`evals/golden.jsonl`](evals/golden.jsonl), holds 64 questions about the sample handbook.

```mermaid
pie showData
    title Questions by type
    "Simple lookups" : 32
    "Unanswerable" : 10
    "Multi-hop" : 8
    "Edge cases" : 8
    "Ambiguous" : 6
```

**All 64 are drafts.** Claude wrote them from the pages, and none is a real user question. Someone who
knows the subject has to approve each one, and every score report says how many are approved:

```sh
uv run rag golden review --by "Your name"       # shows each question, answer and source passage
```

<details>
<summary><b>What each type checks</b></summary>

| Type | Questions | Checks |
| --- | --- | --- |
| `exact`, `paraphrase` | 32 | Simple lookups, in the documents' words or in other words |
| `multi_hop` | 8 | Answers that need two facts, which both have to be found |
| `ambiguous` | 6 | Vague questions whose answer depends on something |
| `edge_case` | 8 | Typos, bare keywords, false assumptions, replaced rules, another language |
| `unanswerable` | 10 | Questions the documents do not answer, where the pipeline must say so |

</details>

<details>
<summary><b>How approval works</b></summary>

An approval covers the row as it was. Editing the question, answer or passages makes it a draft again.

</details>

<details>
<summary><b>Keeping tuning and reporting apart</b></summary>

`dev` is for trying things out, and `test` is for the numbers you report. The two never share a passage, and
missed `test` questions are counted but not listed. Reports show the version of the golden set, which
changes with any question, answer, passage or split.

</details>

<details>
<summary><b>Adding production failures</b></summary>

"Report a wrong answer" on the web page saves the question and answer.

```sh
uv run rag golden reports                       # what people reported
uv run rag golden add --report 3                # asks for the right answer and its passages
```

`golden add` without `--report` adds any other question. This repository is public, so remove names
and other private details from a question before you commit it.

</details>

<details>
<summary><b>Comparing every change</b></summary>

`evals/baseline.json` holds the scores to beat, for each set of models.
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

</details>

## API

<details>
<summary><b>Endpoints</b></summary>

- `POST /api/search` with `{"question": "..."}` returns the ranked chunks.
- `POST /api/ask` with the same body streams events: one `sources`, then `text` and `citation`
  (each citation belongs to the text just before it), then `done` or `error`.
- `POST /api/reports` with `{"question": "...", "answer": "...", "comment": "..."}` saves a wrong answer.

If a safety check makes Claude decline a question, the API retries it on a fallback Claude model.

</details>

There is no sign-in yet. Every request is served as `TENANT_ID` (default 1), and `rag serve` listens
on this machine only. Replace `get_tenant_id` in `src/hybrid_rag/api.py` before exposing it.

## Test it

```sh
docker compose exec db createdb -U rag rag_test
uv run pytest
```

The tests need Postgres but no keys. The web page has its own: `cd web && npm test`.
GitHub runs both, and builds the database image, on every push.

## Status

- [x] Hybrid search, streaming answers with citations, and the web page
- [x] Tests and an offline score check on every push
- [ ] A run with real Voyage and Claude calls, and quality scores from it
- [ ] Golden questions approved by a person
- [ ] Sign-in
