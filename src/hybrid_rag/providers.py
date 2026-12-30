"""Embedding and reranking services."""

import hashlib
import math
import re
from typing import Protocol

import voyageai

from .config import EMBEDDING_DIM, MissingKeyError, Settings

EMBED_BATCH = 128


class Embedder(Protocol):
    model: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    def rerank(self, query: str, documents: list[str], top_k: int) -> list[int]:
        """Return positions in `documents`, best first."""
        ...


class VoyageEmbedder:
    def __init__(self, client: voyageai.Client, model: str) -> None:
        self._client = client
        self.model = model

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        return self._client.embed(
            texts, model=self.model, input_type=input_type, output_dimension=EMBEDDING_DIM
        ).embeddings

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for start in range(0, len(texts), EMBED_BATCH):
            vectors += self._embed(texts[start : start + EMBED_BATCH], "document")
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query")[0]


class VoyageReranker:
    def __init__(self, client: voyageai.Client, model: str) -> None:
        self._client = client
        self._model = model

    def rerank(self, query: str, documents: list[str], top_k: int) -> list[int]:
        result = self._client.rerank(query, documents, model=self._model, top_k=top_k)
        return [r.index for r in result.results]


class OfflineEmbedder:
    """Hashes words into a vector. Lets everything run without keys, but knows no synonyms."""

    model = "offline-hash"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * EMBEDDING_DIM
        for word in re.findall(r"\w+", text.lower()):
            digest = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=8).digest())
            vector[digest % EMBEDDING_DIM] += 1.0 if digest >> 63 else -1.0
        norm = math.sqrt(sum(v * v for v in vector))
        # Cosine distance is undefined for a zero vector, so text with no words gets a fixed one.
        return [v / norm for v in vector] if norm else [1.0] + [0.0] * (EMBEDDING_DIM - 1)


def make_providers(settings: Settings) -> tuple[Embedder, Reranker | None]:
    if settings.provider == "offline":
        return OfflineEmbedder(), None
    if settings.voyage_api_key is None:
        raise MissingKeyError("Set VOYAGE_API_KEY, or PROVIDER=offline to try it without keys.")
    client = voyageai.Client(
        api_key=settings.voyage_api_key.get_secret_value(), max_retries=5, timeout=60
    )
    return (
        VoyageEmbedder(client, settings.embedding_model),
        VoyageReranker(client, settings.rerank_model),
    )
