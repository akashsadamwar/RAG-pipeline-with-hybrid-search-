from pathlib import Path

import pytest

from hybrid_rag import ingest as ingest_module
from hybrid_rag.ingest import ingest_folder, source_uri


@pytest.fixture
def ingest(pool, embedder, tmp_path):
    def run(**options):
        return ingest_folder(pool, embedder, tmp_path, tenant_id=1, max_chars=2000, **options)

    return run


def contents(pool):
    with pool.connection() as conn:
        rows = conn.execute("SELECT content FROM chunks ORDER BY id").fetchall()
    return " ".join(r["content"] for r in rows)


def test_only_changed_files_are_indexed_again(ingest, pool, tmp_path):
    (tmp_path / "a.md").write_text("# A\n\nThe old rule is about apples.")
    (tmp_path / "b.md").write_text("# B\n\nThis page is about bananas.")
    assert ingest().indexed == 2

    (tmp_path / "a.md").write_text("# A\n\nThe new rule is about cherries.")
    report = ingest()
    assert (report.indexed, report.unchanged) == (1, 1)
    assert "cherries" in contents(pool) and "apples" not in contents(pool)


def test_removed_files_stay_until_prune(ingest, pool, tmp_path):
    (tmp_path / "a.md").write_text("# A\n\nThis page is about apples.")
    (tmp_path / "b.md").write_text("# B\n\nThis page is about bananas.")
    ingest()
    (tmp_path / "b.md").unlink()

    assert ingest().removed == 0
    assert "bananas" in contents(pool)
    assert ingest(prune=True).removed == 1
    assert "bananas" not in contents(pool)


def test_one_bad_file_does_not_stop_the_rest(ingest, pool, tmp_path):
    (tmp_path / "a.md").write_bytes(b"\xff\xfe\xff not utf-8")
    (tmp_path / "b.md").write_text("# B\n\nThis page is about bananas.")
    report = ingest(prune=True)
    assert report.indexed == 1
    assert [path.name for path, _ in report.failed] == ["a.md"]


def test_failed_write_keeps_the_old_version(ingest, pool, tmp_path, monkeypatch):
    (tmp_path / "a.md").write_text("# A\n\nThe old rule is about apples.")
    ingest()
    (tmp_path / "a.md").write_text("# A\n\nThe new rule is about cherries.")

    def broken(vector):
        raise RuntimeError("connection lost")

    monkeypatch.setattr(ingest_module, "HalfVector", broken)
    with pytest.raises(RuntimeError):
        ingest()
    assert "apples" in contents(pool)


@pytest.mark.parametrize(
    ("file", "expected"),
    [
        ("_index.md", "https://x.com/docs/"),
        ("hr/_index.md", "https://x.com/docs/hr/"),
        ("hr/leave.md", "https://x.com/docs/hr/leave/"),
        ("hr/form.pdf", "https://x.com/docs/hr/form.pdf"),
    ],
)
def test_source_links(file, expected):
    assert source_uri(Path("root") / file, Path("root"), "https://x.com/docs/") == expected
    assert source_uri(Path("root") / file, Path("root"), None) == file


def test_small_files_share_requests_and_keep_their_own_vectors(pool, embedder, tmp_path):
    for i in range(300):
        (tmp_path / f"{i}.md").write_text(f"# Page {i}\n\nThis page is about subject{i}.")
    requests = []
    embed = embedder.embed_documents
    embedder.embed_documents = lambda texts: requests.append(len(texts)) or embed(texts)
    ingest_folder(pool, embedder, tmp_path, tenant_id=1, max_chars=2000)

    assert requests == [128, 128, 44]
    with pool.connection() as conn:
        rows = conn.execute("SELECT heading_path, content, embedding FROM chunks").fetchall()
    assert len(rows) == 300
    for row in rows:
        expected = embedder.embed_query(f"{row['heading_path']}\n{row['content']}")
        assert row["embedding"].to_list() == pytest.approx(expected, abs=1e-3)
