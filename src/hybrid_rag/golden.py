"""The golden set: questions with approved answers and the passages that support them."""

import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Literal, Self, get_args

from psycopg_pool import ConnectionPool
from pydantic import BaseModel, ConfigDict, Field, model_validator

# `exact` and `paraphrase` are simple lookups, with the documents' own words or with other words.
QuestionType = Literal["exact", "paraphrase", "multi_hop", "ambiguous", "edge_case", "unanswerable"]
Split = Literal["dev", "test"]
Origin = Literal["drafted_by_claude", "written_by_person", "user_query", "production_failure"]


class _Row(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Passage(_Row):
    source: str = Field(min_length=1)
    text: str = Field(min_length=1)  # copied from the page; chunk ids change on every re-index


class Approval(_Row):
    by: str = Field(min_length=1)
    on: date
    digest: str  # what was approved, so a later edit makes the row a draft again


class Case(_Row):
    id: str = Field(min_length=1)
    split: Split
    type: QuestionType
    question: str = Field(min_length=1)
    answer: str = ""
    # Every inner list is one fact the answer needs. Its passages are alternatives: any one will do.
    evidence: tuple[tuple[Passage, ...], ...] = ()
    origin: Origin
    approval: Approval | None = None

    @model_validator(mode="after")
    def _complete(self) -> Self:
        if self.type == "unanswerable":
            if self.answer or self.evidence:
                raise ValueError("an unanswerable question has no answer and no evidence")
        elif not self.answer or not self.evidence or not all(self.evidence):
            raise ValueError("an answerable question needs an answer and a passage for each fact")
        if self.type == "multi_hop" and len(self.evidence) < 2:
            raise ValueError("a multi-hop question needs at least two facts")
        return self

    @property
    def digest(self) -> str:
        content = self.model_dump_json(include={"type", "question", "answer", "evidence"})
        return hashlib.sha256(content.encode()).hexdigest()[:12]

    @property
    def approved(self) -> bool:
        return self.approval is not None and self.approval.digest == self.digest

    def approve(self, by: str) -> Self:
        approval = Approval(by=by, on=date.today(), digest=self.digest)
        return self.model_copy(update={"approval": approval})


def load(path: Path) -> list[Case]:
    lines = path.read_text(encoding="utf-8").splitlines()
    cases = [Case.model_validate_json(line) for line in lines if line.strip()]
    _check(cases)
    return cases


def save(path: Path, cases: list[Case]) -> None:
    _check(cases)
    rows = [json.dumps(c.model_dump(mode="json"), ensure_ascii=False) for c in cases]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")


def _check(cases: list[Case]) -> None:
    for name, values in (
        ("ids", [c.id for c in cases]),
        ("questions", [plain(c.question) for c in cases]),
    ):
        repeated = [v for v, n in Counter(values).items() if n > 1]
        if repeated:
            raise ValueError(f"repeated {name}: {repeated}")
    shared = passages(c for c in cases if c.split == "dev") & passages(
        c for c in cases if c.split == "test"
    )
    if shared:
        raise ValueError(f"passages in both dev and test: {sorted(p.text for p in shared)}")


def passages(cases: Iterable[Case]) -> set[Passage]:
    return {p for c in cases for fact in c.evidence for p in fact}


def add(cases: list[Case], **fields) -> Case:
    """Append a draft row. Rows that share a passage stay in one split; others go 40% to dev."""
    number = max((int(c.id[1:]) for c in cases if c.id[1:].isdigit()), default=0) + 1
    new = Case(id=f"q{number:03}", split="test", **fields)
    related = [c.split for c in cases if passages([c]) & passages([new])]
    split = related[0] if related else ("dev" if int(new.digest, 16) % 10 < 4 else "test")
    new = new.model_copy(update={"split": split})
    _check([*cases, new])
    cases.append(new)
    return new


def version(cases: list[Case]) -> str:
    """Changes with any question, answer, passage or split, but not when a row is approved."""
    rows = sorted(f"{c.id} {c.split} {c.digest}" for c in cases)
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()[:8]


def summary(cases: list[Case]) -> str:
    kinds = Counter((c.type, c.split) for c in cases)
    approved = sum(c.approved for c in cases)
    lines = [
        f"Golden set {version(cases)}: {len(cases)} questions, {approved} approved by a person, "
        f"{len(cases) - approved} drafts",
        f"{'type':<14}{'dev':>5}{'test':>6}",
    ]
    for kind in get_args(QuestionType):
        lines.append(f"{kind:<14}{kinds[kind, 'dev']:>5}{kinds[kind, 'test']:>6}")
    origins = Counter(c.origin for c in cases)
    lines.append("From: " + ", ".join(f"{n} {origin}" for origin, n in origins.most_common()))
    return "\n".join(lines)


def plain(text: str) -> str:
    return " ".join(text.split()).lower()


def missing_passages(pool: ConnectionPool, tenant_id: int, cases: list[Case]) -> list[str]:
    """Golden passages that are not in the index.

    No search could find these, so they would count against it when the golden set or the index is
    what needs fixing.
    """
    missing = []
    with pool.connection() as conn:
        for case in cases:
            for passage in (p for fact in case.evidence for p in fact):
                rows = conn.execute(
                    """
                    SELECT c.content FROM chunks c JOIN documents d ON d.id = c.document_id
                    WHERE d.tenant_id = %s AND d.source_uri = %s
                    """,
                    [tenant_id, passage.source],
                ).fetchall()
                if not any(plain(passage.text) in plain(r["content"]) for r in rows):
                    missing.append(f"{case.id}: {passage.source}: {passage.text!r}")
    return missing
