"""Score retrieval and answers separately, so a wrong answer points at the step to fix."""

import asyncio
import json
import os
from collections.abc import Iterable
from pathlib import Path
from statistics import mean

from .answer import NOT_FOUND, Answerer
from .config import Settings
from .golden import Case, plain, version
from .search import Hit, Searcher

# How far a score may fall below the baseline. With 54 answerable questions, one is worth 0.019.
RETRIEVAL_TOLERANCE = 0.03
ANSWER_TOLERANCE = 0.05  # the judge does not give exactly the same score twice

Scores = dict[str, dict[str, float]]


def evidence_position(case: Case, hits: list[Hit]) -> int | None:
    """How many chunks it takes, from the top, to have a passage for every fact in the answer."""
    contents = [(hit.source_uri, plain(hit.content)) for hit in hits]
    positions = []
    for fact in case.evidence:
        found = (
            n
            for n, (source, content) in enumerate(contents, start=1)
            if any(p.source == source and plain(p.text) in content for p in fact)
        )
        positions.append(next(found, None))
    return None if None in positions else max(positions)


def recall(positions: Iterable[int | None], k: int) -> float:
    return mean(p is not None and p <= k for p in positions)


def reciprocal_rank(positions: Iterable[int | None]) -> float:
    return mean(1 / p if p else 0.0 for p in positions)


def score_retrieval(
    searcher: Searcher, cases: list[Case], settings: Settings
) -> dict[str, dict[str, int | None]]:
    """For each search setup, where each answerable question's evidence was complete."""
    found: dict[str, dict[str, int | None]] = {}
    for case in cases:
        if case.type == "unanswerable":
            continue
        for mode in ("vector", "keyword", "hybrid"):
            hits = searcher.candidates(case.question, tenant_id=settings.tenant_id, mode=mode)
            found.setdefault(mode, {})[case.id] = evidence_position(case, hits)
        if searcher.has_reranker:
            best = searcher.rerank(case.question, hits)  # `hits` are the hybrid candidates
            found.setdefault("hybrid + rerank", {})[case.id] = evidence_position(case, best)
    return found


def retrieval_scores(found: dict[str, dict[str, int | None]], settings: Settings) -> Scores:
    scores: Scores = {}
    for setup, by_id in found.items():
        positions = list(by_id.values())
        scores[setup] = {
            "recall@5": recall(positions, 5),
            f"recall@{settings.top_k}": recall(positions, settings.top_k),
            "MRR": reciprocal_rank(positions),
        }
        if "rerank" not in setup:  # the reranker keeps only the top_k
            scores[setup][f"recall@{settings.candidates}"] = recall(positions, settings.candidates)
    return scores


def retrieval_report(
    found: dict[str, dict[str, int | None]], cases: list[Case], settings: Settings
) -> str:
    final = list(found)[-1]
    scores = retrieval_scores(found, settings)
    columns = list(scores["hybrid"])
    lines = [f"{'search':<18}" + "".join(f"{c:>11}" for c in columns)]
    for setup, row in scores.items():
        cells = (f"{row[c]:.2f}" if c in row else "-" for c in columns)
        lines.append(f"{setup:<18}" + "".join(f"{cell:>11}" for cell in cells))

    lines.append(f"By type, recall@5 with {final}:")
    answerable = [c for c in cases if c.id in found[final]]
    for kind in dict.fromkeys(c.type for c in answerable):
        positions = [found[final][c.id] for c in answerable if c.type == kind]
        lines.append(f"  {kind:<16}{recall(positions, 5):.2f}  ({len(positions)} questions)")

    misses = [c for c in answerable if not recall([found[final][c.id]], settings.top_k)]
    if misses:
        lines.append(f"Evidence not all in the top {settings.top_k} with {final}:")
        # Reading the misses is tuning, so only dev questions are shown.
        lines += [f"  {c.id} {c.question}" for c in misses if c.split == "dev"]
        hidden = sum(c.split == "test" for c in misses)
        if hidden:
            lines.append(f"  {hidden} test questions, hidden to keep them out of tuning")
    return "\n".join(lines)


def score_answers(
    searcher: Searcher, answerer: Answerer, cases: list[Case], settings: Settings
) -> dict[str, float]:
    """Answer every question, then judge the answers with Ragas and Claude."""
    answered = []
    for case in cases:
        hits = searcher.search(case.question, tenant_id=settings.tenant_id)
        events = list(answerer.stream(case.question, hits))
        text = "".join(e["text"] for e in events if e["type"] == "text")
        cited = any(e["type"] == "citation" for e in events)
        answered.append((case, hits, text, cited))

    known = [a for a in answered if a[0].type != "unanswerable"]
    unknown = [a for a in answered if a[0].type == "unanswerable"]
    # Declining is scored on its own; there are no claims in it for Ragas to judge.
    to_judge = [a for a in known if NOT_FOUND not in a[2]]
    faithful, correct = asyncio.run(_judge(to_judge, settings))
    # Higher is better for all of them, which `regressions` relies on.
    values = {
        "faithfulness": faithful,
        "factual correctness": correct,
        "has a citation": [a[3] for a in to_judge],
        "answered when answerable": [NOT_FOUND not in a[2] for a in known],
        "declined when unanswerable": [NOT_FOUND in a[2] for a in unknown],
    }
    return {name: mean(v) for name, v in values.items() if v}


def setup_name(searcher: Searcher, settings: Settings) -> str:
    reranker = settings.rerank_model if searcher.has_reranker else "no reranker"
    return f"{searcher.embedding_model}, {reranker}"


def save_baseline(path: Path, setup: str, cases: list[Case], scores: Scores) -> None:
    saved = json.loads(path.read_text()) if path.exists() else {}
    rounded = {g: {n: round(v, 4) for n, v in row.items()} for g, row in scores.items()}
    saved[setup] = {"golden": version(cases), "scores": rounded}
    path.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n", newline="\n")


def regressions(path: Path, setup: str, cases: list[Case], scores: Scores) -> list[str]:
    """What got worse than the saved baseline, or why the two cannot be compared."""
    baseline = json.loads(path.read_text()).get(setup) if path.exists() else None
    if baseline is None:
        return [f"no baseline is saved for {setup}"]
    if baseline["golden"] != version(cases):
        return [f"the baseline is for golden set {baseline['golden']}, not {version(cases)}"]
    worse = []
    for group, row in scores.items():
        tolerance = ANSWER_TOLERANCE if group == "answers" else RETRIEVAL_TOLERANCE
        before = baseline["scores"].get(group)
        if before is None:
            worse.append(f"the baseline has no scores for {group}")
            continue
        for name, value in before.items():
            if name not in row:
                worse.append(f"{group} {name} was not measured")
            elif row[name] < value - tolerance:
                worse.append(f"{group} {name} fell from {value:.2f} to {row[name]:.2f}")
    return worse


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
