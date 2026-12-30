from dataclasses import dataclass
from typing import Literal

from pgvector import HalfVector
from psycopg_pool import ConnectionPool

from .config import Settings
from .providers import Embedder, Reranker

Mode = Literal["vector", "keyword", "hybrid"]

# Each search filters by tenant itself, so another tenant's text never reaches the merge.
VECTOR_HITS = """
vector_hits AS (
  SELECT id, row_number() OVER (ORDER BY distance, id) AS rank
  FROM (
    SELECT id, embedding <=> %(embedding)s AS distance
    FROM chunks
    WHERE tenant_id = %(tenant_id)s AND embedding_model = %(embedding_model)s
    ORDER BY embedding <=> %(embedding)s
    LIMIT %(candidates)s
  ) v
)"""

# BM25 scores are negative, and 0 means no word matched.
KEYWORD_HITS = """
keyword_hits AS (
  SELECT id, row_number() OVER (ORDER BY score, id) AS rank
  FROM (
    SELECT id, search_text <@> to_bm25query(%(query)s, 'chunks_bm25') AS score
    FROM chunks
    WHERE tenant_id = %(tenant_id)s
    ORDER BY search_text <@> to_bm25query(%(query)s, 'chunks_bm25')
    LIMIT %(candidates)s
  ) k
  WHERE score < 0
)"""

NO_HITS = "{name} AS (SELECT NULL::bigint AS id, NULL::bigint AS rank WHERE false)"

FUSE = """
SELECT c.id, d.source_uri, d.title, c.heading_path, c.content,
       v.rank AS vector_rank, k.rank AS keyword_rank,
       (coalesce(1.0 / (%(rrf_k)s + v.rank), 0)
        + coalesce(1.0 / (%(rrf_k)s + k.rank), 0))::float8 AS score
FROM vector_hits v
FULL JOIN keyword_hits k USING (id)
JOIN chunks c USING (id)
JOIN documents d ON d.id = c.document_id
ORDER BY score DESC, c.id
LIMIT %(candidates)s
"""


@dataclass(frozen=True)
class Hit:
    id: int
    source_uri: str
    title: str
    heading_path: str
    content: str
    vector_rank: int | None
    keyword_rank: int | None
    score: float


class Searcher:
    def __init__(
        self,
        pool: ConnectionPool,
        embedder: Embedder,
        reranker: Reranker | None,
        settings: Settings,
    ) -> None:
        self._pool = pool
        self._embedder = embedder
        self._reranker = reranker
        self._settings = settings
        self.embedding_model = embedder.model
        self.has_reranker = reranker is not None

    def candidates(self, query: str, *, tenant_id: int, mode: Mode = "hybrid") -> list[Hit]:
        """The merged list, before reranking."""
        params = {
            "tenant_id": tenant_id,
            "query": query,
            "candidates": self._settings.candidates,
            "rrf_k": self._settings.rrf_k,
        }
        if mode != "keyword":
            params["embedding"] = HalfVector(self._embedder.embed_query(query))
            params["embedding_model"] = self._embedder.model
        vector = NO_HITS.format(name="vector_hits") if mode == "keyword" else VECTOR_HITS
        keyword = NO_HITS.format(name="keyword_hits") if mode == "vector" else KEYWORD_HITS
        with self._pool.connection() as conn:
            rows = conn.execute(f"WITH {vector}, {keyword} {FUSE}", params).fetchall()
        return [Hit(**row) for row in rows]

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        top_k = self._settings.top_k
        if self._reranker is None or not hits:
            return hits[:top_k]
        order = self._reranker.rerank(
            query, [f"{h.heading_path}\n{h.content}" for h in hits], top_k
        )
        return [hits[i] for i in order]

    def search(self, query: str, *, tenant_id: int) -> list[Hit]:
        return self.rerank(query, self.candidates(query, tenant_id=tenant_id))
