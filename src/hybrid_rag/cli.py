from pathlib import Path
from typing import Annotated

import anthropic
import typer

from .answer import Answerer
from .config import get_settings
from .db import init_schema, open_pool
from .ingest import ingest_folder
from .providers import make_providers
from .search import Searcher

app = typer.Typer(no_args_is_help=True, add_completion=False, pretty_exceptions_enable=False)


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
    questions: Path = Path("evals/golden.jsonl"),
    answers: Annotated[
        bool, typer.Option(help="Also answer every question and score it with Ragas. Costs money.")
    ] = False,
) -> None:
    """Score each search setup, and optionally the answers."""
    from . import evaluation

    settings = get_settings()
    cases = evaluation.load(questions)
    with open_pool(settings.database_url) as pool:
        missing = evaluation.missing_passages(pool, settings.tenant_id, cases)
    if missing:
        typer.echo("Not in the index, so scores would be wrong:", err=True)
        for line in missing:
            typer.echo(f"  - {line}", err=True)
        raise typer.Exit(1)
    searcher = _searcher()
    typer.echo(evaluation.retrieval_table(searcher, cases, settings))
    if answers:
        typer.echo(evaluation.answer_table(searcher, _answerer(), cases, settings))


@app.command()
def serve(port: int = 8000) -> None:
    """Run the API on this machine only. It has no sign-in yet."""
    import uvicorn

    uvicorn.run("hybrid_rag.api:app", host="127.0.0.1", port=port)
