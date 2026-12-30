from hybrid_rag.parse import parse

PAGE = """---
title: "Leave policy"
---

{{< alert >}}
<!-- hidden note -->

# Time off {#time-off .big}

## Parental leave

Every parent gets sixteen weeks of paid leave after a child arrives.

| Country | Weeks |
|---------|-------|
| Ireland | 26    |
"""


def test_headings_title_and_tables_survive(tmp_path):
    file = tmp_path / "leave.md"
    file.write_text(PAGE)
    document = parse(file, 2000)

    assert document.title == "Leave policy"
    text = "\n".join(c.search_text for c in document.chunks)
    assert "Leave policy > Time off > Parental leave" in text
    assert "Ireland | 26" in text
    for markup in ("alert", "hidden note", "#time-off", "title:"):
        assert markup not in text


def test_long_text_is_split_without_loss(tmp_path):
    file = tmp_path / "long.md"
    sentences = [f"Sentence number {i} is about topic {i}." for i in range(300)]
    file.write_text("# Long\n\n" + " ".join(sentences))
    chunks = parse(file, 1000).chunks

    assert len(chunks) > 5
    assert all(len(c.content) <= 1000 for c in chunks)
    joined = " ".join(" ".join(c.content.split()) for c in chunks)
    assert all(f"topic {i}." in joined for i in range(300))


def test_empty_file_has_no_chunks(tmp_path):
    file = tmp_path / "empty.md"
    file.write_text("---\ntitle: Empty\n---\n")
    assert parse(file, 1000).chunks == []
