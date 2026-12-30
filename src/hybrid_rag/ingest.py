import hashlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path

from pgvector import HalfVector
from psycopg_pool import ConnectionPool

from .parse import SUFFIXES, ParsedDocument, parse
from .providers import Embedder

# Raise this when parsing or chunking changes, so unchanged files are indexed again.
PIPELINE_VERSION = 1

# Small files share an embedding request, because one request per file is slow and hits rate limits.
EMBED_TOGETHER = 128


@dataclass
class IngestReport:
    indexed: int = 0
    unchanged: int = 0
    removed: int = 0
    failed: list[tuple[Path, str]] = field(default_factory=list)


def find_files(root: Path) -> Iterator[Path]:
    for path in sorted(root.rglob("*")):
        hidden = any(part.startswith(".") for part in path.relative_to(root).parts)
        if path.is_file() and path.suffix.lower() in SUFFIXES and not hidden:
            yield path


def source_uri(path: Path, root: Path, base_url: str | None) -> str:
    """The file's path, or its web address when the folder is a published Markdown site."""
    relative = path.relative_to(root)
    if base_url is None:
        return relative.as_posix()
    if relative.suffix.lower() == ".md":
        is_index = relative.stem in ("_index", "index")
        page = (relative.parent if is_index else relative.with_suffix("")).as_posix()
        return base_url.rstrip("/") + ("/" if page == "." else f"/{page}/")
    return f"{base_url.rstrip('/')}/{relative.as_posix()}"


def ingest_folder(
    pool: ConnectionPool,
    embedder: Embedder,
    root: Path,
    *,
    tenant_id: int,
    max_chars: int,
    base_url: str | None = None,
    prune: bool = False,
) -> IngestReport:
    report = IngestReport()
    with pool.connection() as conn:
        rows = conn.execute(
            "SELECT source_uri, content_hash FROM documents WHERE tenant_id = %s", [tenant_id]
        )
        known = {r["source_uri"]: r["content_hash"] for r in rows}

    pending: list[tuple[str, str, ParsedDocument]] = []

    def flush() -> None:
        vectors = iter(
            embedder.embed_documents([c.search_text for *_, doc in pending for c in doc.chunks])
        )
        for uri, digest, document in pending:
            own = list(islice(vectors, len(document.chunks)))
            _replace(pool, tenant_id, uri, digest, document, own, embedder.model)
            report.indexed += 1
        pending.clear()

    seen = set()
    for path in find_files(root):
        uri = source_uri(path, root, base_url)
        seen.add(uri)
        settings_key = f"{PIPELINE_VERSION}:{embedder.model}:{max_chars}:".encode()
        digest = hashlib.sha256(settings_key + path.read_bytes()).hexdigest()
        if known.get(uri) == digest:
            report.unchanged += 1
            continue
        try:
            document = parse(path, max_chars)
        except Exception as error:  # one unreadable file must not stop the rest
            report.failed.append((path, f"{type(error).__name__}: {error}"))
            continue
        pending.append((uri, digest, document))
        if sum(len(doc.chunks) for *_, doc in pending) >= EMBED_TOGETHER:
            flush()
    flush()

    if prune:
        with pool.connection() as conn:
            report.removed = conn.execute(
                "DELETE FROM documents WHERE tenant_id = %s AND source_uri <> ALL(%s)",
                [tenant_id, list(seen)],
            ).rowcount
    return report


def _replace(
    pool: ConnectionPool,
    tenant_id: int,
    uri: str,
    digest: str,
    document: ParsedDocument,
    vectors: list[list[float]],
    model: str,
) -> None:
    """Swap in the new version in one transaction, so a search never sees half a document."""
    with pool.connection() as conn:
        row = conn.execute(
            """
            INSERT INTO documents (tenant_id, source_uri, title, content_hash)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (tenant_id, source_uri) DO UPDATE
              SET title = EXCLUDED.title, content_hash = EXCLUDED.content_hash, updated_at = now()
            RETURNING id
            """,
            [tenant_id, uri, document.title, digest],
        ).fetchone()
        conn.execute("DELETE FROM chunks WHERE document_id = %s", [row["id"]])
        with conn.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO chunks
                  (document_id, tenant_id, ordinal, heading_path, content, embedding,
                   embedding_model)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                [
                    (row["id"], tenant_id, i, c.heading_path, c.content, HalfVector(v), model)
                    for i, (c, v) in enumerate(zip(document.chunks, vectors, strict=True))
                ],
            )
