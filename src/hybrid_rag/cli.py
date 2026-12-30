from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal, NoReturn, get_args

import anthropic
import typer
import typer.core

from . import golden, reports
from .answer import Answerer
from .config import MissingKeyError, get_settings
from .db import init_schema, open_pool
from .ingest import ingest_folder
from .providers import make_providers
from .search import Searcher


class _Commands(typer.core.TyperGroup):
    def invoke(self, ctx: typer.Context) -> object:
        try:
            return super().invoke(ctx)
        except MissingKeyError as error:
            typer.echo(error, err=True)
            raise typer.Exit(1) from None


app = typer.Typer(
    cls=_Commands, no_args_is_help=True, add_completion=False, pretty_exceptions_enable=False
)
golden_app = typer.Typer(no_args_is_help=True, help="Review and extend the golden set.")
app.add_typer(golden_app, name="golden")

GOLDEN = Path("evals/golden.jsonl")


def _searcher() -> Searcher:
    settings = get_settings()
    embedder, reranker = make_providers(settings)
    return Searcher(open_pool(settings.database_url), embedder, reranker, settings)


def _answerer() -> Answerer:
    settings = get_settings()
    key = settings.anthropic_api_key
    client = anthropic.Anthropic(api_key=key.get_secret_value() if key else None)
    return Answerer(client, settings)


@app.command()
def init_db() -> None:
    """Create the tables and indexes. Safe to run again."""
    init_schema(get_settings().database_url)
    typer.echo("Database ready.")


@app.command()
def ingest(
    folder: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    base_url: Annotated[
        str | None, typer.Option(help="Web address the folder is published at, for source links.")
    ] = None,
    prune: Annotated[
        bool, typer.Option(help="Also remove indexed documents that are not in this folder.")
    ] = False,
) -> None:
    """Index new and changed files in FOLDER."""
    settings = get_settings()
    embedder, _ = make_providers(settings)
    with open_pool(settings.database_url) as pool:
        report = ingest_folder(
            pool,
            embedder,
            folder,
            tenant_id=settings.tenant_id,
            max_chars=settings.chunk_max_chars,
            base_url=base_url,
            prune=prune,
        )
    typer.echo(
        f"{report.indexed} indexed, {report.unchanged} unchanged, "
        f"{report.removed} removed, {len(report.failed)} failed"
    )
    for path, reason in report.failed:
        typer.echo(f"  {path}: {reason}", err=True)
    if report.failed:
        raise typer.Exit(1)


@app.command()
def search(question: str, limit: int = 5) -> None:
    """Show the best chunks and where each search ranked them."""
    for hit in _searcher().search(question, tenant_id=get_settings().tenant_id)[:limit]:
        ranks = f"vector {hit.vector_rank or '-'}, keyword {hit.keyword_rank or '-'}"
        typer.echo(f"\n{hit.heading_path}  ({ranks})\n{hit.source_uri}\n  {hit.content[:200]!r}")


@app.command()
def ask(question: str) -> None:
    """Answer a question, with numbered sources."""
    hits = _searcher().search(question, tenant_id=get_settings().tenant_id)
    numbers: dict[str, int] = {}
    for event in _answerer().stream(question, hits):
        if event["type"] == "text":
            typer.echo(event["text"], nl=False)
        elif event["type"] == "citation":
            number = numbers.setdefault(event["source_uri"], len(numbers) + 1)
            typer.echo(f"[{number}]", nl=False)
        elif event["stop_reason"] not in ("end_turn", "no_results"):
            typer.echo(f"\n(stopped early: {event['stop_reason']})", err=True)
    typer.echo()
    for uri, number in numbers.items():
        typer.echo(f"[{number}] {uri}")


@app.command()
def evaluate(
    split: Annotated[
        Literal["dev", "test", "all"],
        typer.Option(help="dev while tuning, test for the numbers you report."),
    ] = "dev",
    answers: Annotated[
        bool, typer.Option(help="Also answer every question and score it with Ragas. Costs money.")
    ] = False,
    check: Annotated[
        bool, typer.Option(help="Fail if any score fell below the baseline. Uses all questions.")
    ] = False,
    save_baseline: Annotated[
        bool, typer.Option(help="Save the scores as the new baseline. Uses all questions.")
    ] = False,
    questions: Path = GOLDEN,
    baseline: Path = Path("evals/baseline.json"),
) -> None:
    """Score each search setup, and optionally the answers."""
    from . import evaluation

    settings = get_settings()
    everything = golden.load(questions)
    with open_pool(settings.database_url) as pool:
        missing = golden.missing_passages(pool, settings.tenant_id, everything)
    if missing:
        _fail("Not in the index, so scores would be wrong:", missing)

    if check or save_baseline:
        split = "all"
    cases = [c for c in everything if split in ("all", c.split)]
    searcher = _searcher()
    setup = evaluation.setup_name(searcher, settings)
    typer.echo(golden.summary(everything))
    typer.echo(f"\nScoring {split}: {len(cases)} questions with {setup}")
    found = evaluation.score_retrieval(searcher, cases, settings)
    scores = evaluation.retrieval_scores(found, settings)
    typer.echo(evaluation.retrieval_report(found, cases, settings))
    if answers:
        scores["answers"] = evaluation.score_answers(searcher, _answerer(), cases, settings)
        for name, value in scores["answers"].items():
            typer.echo(f"{name:<28}{value:.2f}")

    if check:
        worse = evaluation.regressions(baseline, setup, everything, scores)
        if worse:
            _fail("Baseline check failed:", worse)
        typer.echo("No score fell below the baseline.")
    if save_baseline:
        evaluation.save_baseline(baseline, setup, everything, scores)
        typer.echo(f"Saved to {baseline}.")


def _fail(reason: str, details: list[str]) -> NoReturn:
    typer.echo(reason, err=True)
    for line in details:
        typer.echo(f"  - {line}", err=True)
    raise typer.Exit(1)


def _choose(prompt: str, options: Sequence[str]) -> str:
    while True:
        answer = typer.prompt(f"{prompt} ({'/'.join(options)})").strip().lower()
        if answer in options:
            return answer


@golden_app.command("review")
def golden_review(
    by: Annotated[str, typer.Option(help="Your name, saved with every row you approve.")],
    questions: Path = GOLDEN,
) -> None:
    """Approve draft rows one at a time. Approve only what you know to be right."""
    cases = golden.load(questions)
    drafts = [n for n, case in enumerate(cases) if not case.approved]
    for count, n in enumerate(drafts, start=1):
        case = cases[n]
        typer.echo(f"\n{case.id}, {count} of {len(drafts)} drafts ({case.type}, {case.origin})")
        typer.echo(f"Question: {case.question}")
        if case.type == "unanswerable":
            typer.echo("Expected: the documents do not say.")
        else:
            typer.echo(f"Answer:   {case.answer}")
        for fact in case.evidence:
            typer.echo("Supported by" + (" any of:" if len(fact) > 1 else ":"))
            for passage in fact:
                typer.echo(f"  {passage.source}\n    {passage.text!r}")
        choice = _choose("Approve, skip or quit", ("a", "s", "q"))
        if choice == "q":
            break
        if choice == "a":
            cases[n] = case.approve(by)
            golden.save(questions, cases)
    left = sum(not c.approved for c in cases)
    typer.echo(
        f"\n{len(cases) - left} approved, {left} drafts left. To fix a row, edit {questions}."
    )


@golden_app.command("reports")
def golden_reports() -> None:
    """List the wrong answers people reported that are not in the golden set yet."""
    settings = get_settings()
    with open_pool(settings.database_url) as pool:
        for report in reports.unused(pool, settings.tenant_id):
            typer.echo(f"\n{report['id']}  {report['created_at']:%Y-%m-%d}  {report['question']}")
            typer.echo(f"  Answered: {report['answer'][:300]!r}")
            if report["comment"]:
                typer.echo(f"  Comment: {report['comment']}")


@golden_app.command("add")
def golden_add(
    report: Annotated[
        int | None, typer.Option(help="Use the question from this reported wrong answer.")
    ] = None,
    origin: Annotated[
        Literal["written_by_person", "user_query"], typer.Option(help="Where the question is from.")
    ] = "written_by_person",
    questions: Path = GOLDEN,
) -> None:
    """Add a question as a draft, asking for its answer and the passages that support it."""
    cases = golden.load(questions)
    settings = get_settings()
    with open_pool(settings.database_url) as pool:
        if report is None:
            question = typer.prompt("Question")
        else:
            question = reports.question(pool, settings.tenant_id, report)
            if question is None:
                _fail("Cannot add it:", [f"there is no unused report {report}"])
            typer.echo(f"Question: {question}")
        kind = _choose("Type", get_args(golden.QuestionType))
        answer, evidence = "", []
        if kind != "unanswerable":
            answer = typer.prompt("Correct answer")
            while not evidence or typer.confirm("Does the answer need another fact?"):
                source = typer.prompt("Page address, as search shows it")
                evidence.append([{"source": source, "text": typer.prompt("Text copied from it")}])
        try:
            case = golden.add(
                cases,
                type=kind,
                question=question,
                answer=answer,
                evidence=evidence,
                origin=origin if report is None else "production_failure",
            )
        except ValueError as error:
            _fail("Cannot add it:", [str(error)])
        missing = golden.missing_passages(pool, settings.tenant_id, [case])
        if missing:
            _fail("Cannot add it, because this text is not in the index:", missing)
        golden.save(questions, cases)
        if report is not None:
            reports.mark_used(pool, settings.tenant_id, report)
    typer.echo(f"Added {case.id} to {case.split} as a draft.")
    typer.echo("Next: rag golden review, then rag evaluate --save-baseline.")


@app.command()
def serve(port: int = 8000) -> None:
    """Run the API on this machine only. It has no sign-in yet."""
    import uvicorn

    uvicorn.run("hybrid_rag.api:app", host="127.0.0.1", port=port)
