import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from hybrid_rag import cli, golden, reports
from hybrid_rag.golden import Case, load, save
from hybrid_rag.ingest import ingest_folder

GOLDEN = Path(__file__).parents[1] / "evals" / "golden.jsonl"
A, B = {"source": "a.md", "text": "ten days"}, {"source": "b.md", "text": "Friday"}


def row(**changes):
    fields = {"id": "q001", "split": "dev", "type": "exact", "question": "Q?", "answer": "A."}
    return {**fields, "evidence": [[A]], "origin": "drafted_by_claude", **changes}


def write(path, *rows):
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return path


def test_the_golden_set_covers_every_type_in_both_splits():
    cases = load(GOLDEN)
    assert 50 <= len(cases) <= 100
    for split in ("dev", "test"):
        types = {c.type for c in cases if c.split == split}
        assert types == set(golden.get_args(golden.QuestionType))


@pytest.mark.parametrize(
    "broken",
    [
        row(evidence=[]),
        row(evidence=[[]]),
        row(answer=""),
        row(evidence=[[{"source": "a", "text": ""}]]),  # empty text would match every chunk
        row(type="unanswerable"),
        row(type="multi_hop"),  # only one fact
        row(origin="made_up"),
        row(refernce="typo"),
    ],
)
def test_incomplete_rows_are_rejected(tmp_path, broken):
    with pytest.raises(ValueError):
        load(write(tmp_path / "g.jsonl", broken))


@pytest.mark.parametrize(
    ("second", "problem"),
    [
        (row(question="Other?"), "repeated ids"),
        (row(id="q002", question="q? "), "repeated questions"),
        (row(id="q002", question="Other?", split="test"), "both dev and test"),
    ],
)
def test_rows_that_clash_are_rejected(tmp_path, second, problem):
    with pytest.raises(ValueError, match=problem):
        load(write(tmp_path / "g.jsonl", row(), second))


def test_editing_an_approved_row_makes_it_a_draft_again(tmp_path):
    path = tmp_path / "g.jsonl"
    approved = Case(**row()).approve("Dana")
    save(path, [approved])
    assert load(path) == [approved] and approved.approved
    assert not approved.model_copy(update={"answer": "Changed."}).approved


def test_version_ignores_approval_but_not_content():
    case = Case(**row())
    assert golden.version([case]) == golden.version([case.approve("Dana")])
    for change in ({"answer": "Changed."}, {"split": "test"}):
        assert golden.version([case]) != golden.version([case.model_copy(update=change)])


def test_a_new_row_joins_the_split_that_has_its_passage():
    cases = [Case(**row())]
    fields = {"type": "exact", "answer": "A.", "evidence": [[A]], "origin": "user_query"}
    for n in range(8):
        new = golden.add(cases, question=f"New {n}?", **fields)
        assert (new.id, new.split, new.approved) == (f"q{n + 2:03}", "dev", False)


def test_missing_passages_are_reported(pool, embedder, tmp_path):
    (tmp_path / "a.md").write_text("# A\n\nRefunds take ten days.")
    ingest_folder(pool, embedder, tmp_path, tenant_id=1, max_chars=2000)
    here, gone = Case(**row()), Case(**row(id="q002", evidence=[[A], [B]]))
    (missing,) = golden.missing_passages(pool, 1, [here, gone])
    assert missing.startswith("q002: b.md")
    assert len(golden.missing_passages(pool, 2, [here])) == 1


@pytest.fixture
def run(monkeypatch, settings):
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    return lambda *args, **kwargs: CliRunner().invoke(cli.app, ["golden", *args], **kwargs)


def test_review_saves_only_what_the_reviewer_approves(run, tmp_path):
    second = row(id="q002", question="Other?")
    path = write(tmp_path / "g.jsonl", row(), second, row(id="q003", question="Third?"))
    result = run("review", "--by", "Dana", "--questions", str(path), input="a\ns\nq\n")
    assert result.exit_code == 0, result.output
    assert "ten days" in result.output
    assert [c.approval.by if c.approval else None for c in load(path)] == ["Dana", None, None]


def test_a_reported_answer_becomes_a_draft_row(run, pool, embedder, tmp_path):
    (tmp_path / "a.md").write_text("# A\n\nRefunds take ten days.")
    ingest_folder(pool, embedder, tmp_path, tenant_id=1, max_chars=2000)
    number = reports.add(pool, 1, "How long do refunds take?", "Five days.", "")
    path = write(tmp_path / "g.jsonl", row(question="Q?"))
    add = ["add", "--report", str(number), "--questions", str(path)]

    wrong = run(*add, input="exact\nTen days.\na.md\nfive days\nn\n")
    assert wrong.exit_code == 1 and "not in the index" in wrong.output
    assert len(load(path)) == 1 and len(reports.unused(pool, 1)) == 1

    result = run(*add, input="exact\nTen days.\na.md\nten days\nn\n")
    assert result.exit_code == 0, result.output
    new = load(path)[1]
    assert (new.question, new.origin) == ("How long do refunds take?", "production_failure")
    assert not new.approved and reports.unused(pool, 1) == []


def test_a_missing_key_is_one_line_not_a_traceback(monkeypatch, settings):
    voyage = settings.model_copy(update={"provider": "voyage", "voyage_api_key": None})
    monkeypatch.setattr(cli, "get_settings", lambda: voyage)
    result = CliRunner().invoke(cli.app, ["search", "leave"])
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit)
    assert result.stderr.startswith("Set VOYAGE_API_KEY") and result.stderr.count("\n") == 1
