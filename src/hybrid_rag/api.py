import json
import logging
from collections.abc import Iterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Annotated

import anthropic
from fastapi import Depends, FastAPI, Request
from fastapi.responses import StreamingResponse
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, Field

from . import reports
from .answer import Answerer
from .config import MissingKeyError, get_settings
from .db import open_pool
from .providers import make_providers
from .search import Hit, Searcher

log = logging.getLogger(__name__)


class Question(BaseModel):
    question: Annotated[str, Field(min_length=1, max_length=2000)]


class Report(Question):
    answer: Annotated[str, Field(max_length=20_000)]
    comment: Annotated[str, Field(max_length=2000)] = ""


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    embedder, reranker = make_providers(settings)
    pool = open_pool(settings.database_url)
    key = settings.anthropic_api_key
    client = anthropic.Anthropic(api_key=key.get_secret_value() if key else None)
    app.state.pool = pool
    app.state.tenant_id = settings.tenant_id
    app.state.searcher = Searcher(pool, embedder, reranker, settings)
    app.state.answerer = Answerer(client, settings)
    yield
    pool.close()


app = FastAPI(title="Hybrid RAG", lifespan=lifespan)


def get_pool(request: Request) -> ConnectionPool:
    return request.app.state.pool


def get_searcher(request: Request) -> Searcher:
    return request.app.state.searcher


def get_answerer(request: Request) -> Answerer:
    return request.app.state.answerer


def get_tenant_id(request: Request) -> int:
    """Replace this with the signed-in user's tenant once there is sign-in."""
    return request.app.state.tenant_id


PoolDep = Annotated[ConnectionPool, Depends(get_pool)]
SearcherDep = Annotated[Searcher, Depends(get_searcher)]
AnswererDep = Annotated[Answerer, Depends(get_answerer)]
TenantDep = Annotated[int, Depends(get_tenant_id)]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/search")
def search(body: Question, searcher: SearcherDep, tenant_id: TenantDep) -> list[Hit]:
    return searcher.search(body.question, tenant_id=tenant_id)


@app.post("/api/ask")
def ask(
    body: Question, searcher: SearcherDep, answerer: AnswererDep, tenant_id: TenantDep
) -> StreamingResponse:
    """Server-sent events: one `sources`, then `text` and `citation`, then `done` or `error`."""
    hits = searcher.search(body.question, tenant_id=tenant_id)

    def events() -> Iterator[str]:
        yield _sse({"type": "sources", "sources": [asdict(h) for h in hits]})
        try:
            for event in answerer.stream(body.question, hits):
                yield _sse(event)
        # Headers are already sent, so any failure has to travel in the stream.
        except MissingKeyError as error:
            log.error("answering failed: %s", error)
            yield _sse({"type": "error", "message": f"No Claude API key. {error} Then restart."})
        except Exception:
            log.exception("answering failed")
            yield _sse({"type": "error", "message": "The answer could not be completed."})

    return StreamingResponse(events(), media_type="text/event-stream")


@app.post("/api/reports", status_code=201)
def report(body: Report, pool: PoolDep, tenant_id: TenantDep) -> dict[str, int]:
    """Keep a wrong answer, so that it can become a golden question."""
    return {"id": reports.add(pool, tenant_id, body.question, body.answer, body.comment)}


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event)}\n\n"
