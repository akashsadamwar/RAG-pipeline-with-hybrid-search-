"""Score retrieval and answers separately, so a wrong answer points at the step to fix."""

import asyncio
import os
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from statistics import mean
from typing import Literal, Self

from psycopg_pool import ConnectionPool
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .answer import NOT_FOUND, Answerer
from .config import Settings
from .search import Hit, Searcher


class Passage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str = Field(min_length=1)
    text: str = Field(min_length=1)  # copied from the page, enough to recognise the passage


class Case(BaseModel):
    """One golden question. `passages` lists every place that answers it, so finding any counts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    question: str = Field(min_length=1)
    kind: Literal["paraphrase", "exact", "unanswerable"]
    answer: str = ""
    passages: tuple[Passage, ...] = ()

    @model_validator(mode="after")
    def _complete(self) -> Self:
        if (self.kind == "unanswerable") == bool(self.answer or self.passages):
            raise ValueError("only answerable questions have an answer and passages")
        if bool(self.answer) != bool(self.passages):
            raise ValueError("an answerable question needs both an answer and a passage")
        return self


def load(path: Path) -> list[Case]:
    lines = path.read_text(encoding="utf-8").splitlines()
    cases = [Case.model_validate_json(line) for line in lines if line.strip()]
    repeated = [q for q, n in Counter(_plain(c.question) for c in cases).items() if n > 1]
    if repeated:
        raise ValueError(f"repeated questions: {repeated}")
    return cases


def _plain(text: str) -> str:
    return " ".join(text.split()).lower()


def missing_passages(pool: ConnectionPool, tenant_id: int, cases: list[Case]) -> list[str]:
    """Golden passages that are not in the index.

    No search could find these, so they would count against it when the golden set or the index is
    what needs fixing.
    """
    missing = []
    with pool.connection() as conn:
        for case in cases:
            for passage in case.passages:
                rows = conn.execute(
                    """
                    SELECT c.content FROM chunks c JOIN documents d ON d.id = c.document_id
                    WHERE d.tenant_id = %s AND d.source_uri = %s
                    """,
                    [tenant_id, passage.source],
                ).fetchall()
                if not any(_plain(passage.text) in _plain(r["content"]) for r in rows):
                    missing.append(f"{case.question}\n    {passage.source}: {passage.text!r}")
    return missing


def first_match(case: Case, hits: list[Hit]) -> int | None:
    """1-based position of the first chunk that holds one of the golden passages."""
    for position, hit in enumerate(hits, start=1):
        content = _plain(hit.content)
        if any(p.source == hit.source_uri and _plain(p.text) in content for p in case.passages):
            return position
    return None


def recall(positions: Iterable[int | None], k: int) -> float:
    return mean(p is not None and p <= k for p in positions)


def reciprocal_rank(positions: Iterable[int | None]) -> float:
    return mean(1 / p if p else 0.0 for p in positions)


def retrieval_table(searcher: Searcher, cases: list[Case], settings: Settings) -> str:
    answerable = [c for c in cases if c.kind != "unanswerable"]
    tenant, wide, narrow = settings.tenant_id, settings.candidates, settings.top_k
    found: dict[str, list[int | None]] = {}
    for mode in ("vector", "keyword", "hybrid"):
        lists = [searcher.candidates(c.question, tenant_id=tenant, mode=mode) for c in answerable]
        found[mode] = [first_match(c, hits) for c, hits in zip(answerable, lists, strict=True)]
    if searcher.has_reranker:
        # `lists` still holds the hybrid candidates.
        found["hybrid + rerank"] = [
            first_match(c, searcher.rerank(c.question, hits))
            for c, hits in zip(answerable, lists, strict=True)
        ]

    header = (
        f"{'setup':<16}{'recall@5':>10}{f'recall@{narrow}':>11}{f'recall@{wide}':>11}{'MRR':>7}"
    )
    lines = [
        f"{len(answerable)} answerable questions, embeddings: {searcher.embedding_model}",
        header,
    ]
    for name, positions in found.items():
        # The reranker returns only the top `narrow`, so it has no wider recall.
        wide_recall = "-" if "rerank" in name else f"{recall(positions, wide):.2f}"
        lines.append(
            f"{name:<16}{recall(positions, 5):>10.2f}{recall(positions, narrow):>11.2f}"
            f"{wide_recall:>11}{reciprocal_rank(positions):>7.2f}"
        )
    for kind in ("paraphrase", "exact"):
        for name, positions in found.items():
            subset = [p for c, p in zip(answerable, positions, strict=True) if c.kind == kind]
            lines.append(f"  {kind:<11}{name:<16} recall@5 {recall(subset, 5):.2f}")
    final = "hybrid + rerank" if searcher.has_reranker else "hybrid"
    misses = [
        c.question for c, p in zip(answerable, found[final], strict=True) if p is None or p > narrow
    ]
    if misses:
        lines.append(f"Not in the top {narrow} with {final}:")
        lines += [f"  - {question}" for question in misses]
    return "\n".join(lines)


def answer_table(
    searcher: Searcher, answerer: Answerer, cases: list[Case], settings: Settings
) -> str:
    """Answer every question, then judge the answers with Ragas and Claude."""
    answered = []
    for case in cases:
        hits = searcher.search(case.question, tenant_id=settings.tenant_id)
        events = list(answerer.stream(case.question, hits))
        text = "".join(e["text"] for e in events if e["type"] == "text")
        cited = any(e["type"] == "citation" for e in events)
        answered.append((case, hits, text, cited))

    declined = {id(a): NOT_FOUND in a[2] for a in answered}
    known = [a for a in answered if a[0].kind != "unanswerable"]
    unknown = [a for a in answered if a[0].kind == "unanswerable"]
    # Declining is scored on its own; there are no claims in it for Ragas to judge.
    to_judge = [a for a in known if not declined[id(a)]]
    faithful, correct = asyncio.run(_judge(to_judge, settings))
    rows = [
        ("faithfulness", faithful),
        ("factual correctness", correct),
        ("has a citation", [a[3] for a in to_judge]),
        ("declined when unanswerable", [declined[id(a)] for a in unknown]),
        ("wrongly declined", [declined[id(a)] for a in known]),
    ]
    return "\n".join(
        f"{name:<28}{mean(values):.2f}  ({len(values)} questions)"
        for name, values in rows
        if values
    )


async def _judge(answered: list, settings: Settings) -> tuple[list[float], list[float]]:
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
    from anthropic import AsyncAnthropic
    from ragas.llms import llm_factory
    from ragas.metrics.collections import FactualCorrectness, Faithfulness

    key = settings.anthropic_api_key
    llm = llm_factory(
        settings.answer_model,
        provider="anthropic",
        client=AsyncAnthropic(api_key=key.get_secret_value() if key else None),
        max_tokens=16000,
    )
    faithfulness, correctness = Faithfulness(llm=llm), FactualCorrectness(llm=llm)
    limit = asyncio.Semaphore(4)

    async def score(metric, **inputs) -> float:
        async with limit:
            return (await metric.ascore(**inputs)).value

    faithful = await asyncio.gather(
        *(
            score(
                faithfulness,
                user_input=case.question,
                response=text,
                retrieved_contexts=[f"{h.heading_path}\n{h.content}" for h in hits],
            )
            for case, hits, text, _ in answered
        )
    )
    correct = await asyncio.gather(
        *(score(correctness, response=text, reference=case.answer) for case, _, text, _ in answered)
    )
    return faithful, correct
