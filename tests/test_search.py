import pytest

from hybrid_rag.ingest import ingest_folder
from hybrid_rag.search import Searcher


@pytest.fixture
def add(pool, embedder, tmp_path):
    def run(name, text, tenant_id=1):
        folder = tmp_path / f"{tenant_id}-{name}"
        folder.mkdir()
        (folder / f"{name}.md").write_text(f"# {name}\n\n{text}")
        ingest_folder(pool, embedder, folder, tenant_id=tenant_id, max_chars=2000)

    return run


def names(hits):
    return [h.source_uri.removesuffix(".md") for h in hits]


@pytest.mark.parametrize("mode", ["vector", "keyword", "hybrid"])
def test_a_tenant_never_sees_another_tenants_text(add, searcher, mode):
    add("ours", "The launch code word is pelican.", tenant_id=1)
    add("theirs", "The launch code word is flamingo.", tenant_id=2)
    query = "launch code word flamingo"
    assert names(searcher.candidates(query, tenant_id=1, mode=mode)) == ["ours"]
    assert names(searcher.candidates(query, tenant_id=2, mode=mode)) == ["theirs"]
    assert searcher.candidates(query, tenant_id=3, mode=mode) == []


def test_exact_code_is_found_by_keyword_search(add, searcher):
    add("errors", "ERR-4417 means the upload was too large.")
    add("other", "Uploads are stored for thirty days.")
    hits = searcher.candidates("what does ERR-4417 mean", tenant_id=1, mode="keyword")
    assert names(hits)[0] == "errors"


def test_a_chunk_in_both_lists_beats_one_that_tops_a_single_list(add, searcher):
    add("both", "Refunds are paid within five days.")
    add("neither", "The office closes on Sunday.")
    top = searcher.candidates("when are refunds paid", tenant_id=1)[0]
    assert names([top]) == ["both"]
    assert top.score == pytest.approx(1 / 61 + 1 / 61)


@pytest.mark.parametrize("query", ["", "???", "a & b | !c", "'; DROP TABLE chunks; --", "the of"])
def test_odd_queries_do_not_fail(add, searcher, query):
    add("page", "Some ordinary text lives here.")
    searcher.search(query, tenant_id=1)
    assert names(searcher.search("ordinary text", tenant_id=1)) == ["page"]


def test_vectors_from_another_model_are_ignored(add, searcher, embedder):
    add("page", "Some ordinary text lives here.")
    embedder.model = "newer-model"
    assert searcher.candidates("ordinary text", tenant_id=1, mode="vector") == []


def test_reranker_order_wins(add, pool, embedder, settings):
    class Reverse:
        def rerank(self, query, documents, top_k):
            return list(range(len(documents)))[::-1][:top_k]

    add("first", "Refund refund refund rules.")
    add("second", "One mention of a refund in other text.")
    searcher = Searcher(pool, embedder, Reverse(), settings.model_copy(update={"top_k": 1}))
    merged = searcher.candidates("refund", tenant_id=1)
    assert searcher.search("refund", tenant_id=1) == [merged[-1]]
