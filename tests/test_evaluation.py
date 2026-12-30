import json
from collections import Counter
from pathlib import Path

import pytest

from hybrid_rag.evaluation import Case, first_match, load, missing_passages, recall, reciprocal_rank
from hybrid_rag.ingest import ingest_folder
from hybrid_rag.search import Hit

GOLDEN = Path(__file__).parents[1] / "evals" / "golden.jsonl"


def case(*passages, **changes):
    fields = {"question": "Q?", "kind": "exact", "answer": "A.", "passages": passages}
    return {**fields, **changes}


def hit(source, content):
    return Hit(1, source, "T", "T", content, 1, 1, 0.1)


def test_the_golden_set_is_valid():
    assert Counter(c.kind for c in load(GOLDEN)) == {
        "paraphrase": 16,
        "exact": 16,
        "unanswerable": 8,
    }


@pytest.mark.parametrize(
    "broken",
    [
        case(),  # nowhere to find the answer
        case({"source": "a", "text": "x"}, answer=""),
        case({"source": "a", "text": ""}),  # empty text would match every chunk
        case({"source": "a", "text": "x"}, kind="unanswerable"),
        case({"source": "a", "text": "x"}, refernce="typo"),
    ],
)
def test_incomplete_golden_questions_are_rejected(tmp_path, broken):
    file = tmp_path / "golden.jsonl"
    file.write_text(json.dumps(broken))
    with pytest.raises(ValueError):
        load(file)


def test_repeated_questions_are_rejected(tmp_path):
    line = json.dumps(case({"source": "a", "text": "x"}))
    file = tmp_path / "golden.jsonl"
    file.write_text(f"{line}\n{line.replace('Q?', 'q? ')}")
    with pytest.raises(ValueError, match="repeated"):
        load(file)


def test_any_golden_passage_counts_but_only_on_its_own_page():
    golden = Case(**case({"source": "a", "text": "Ten days"}, {"source": "b", "text": "10 days"}))
    hits = [hit("c", "ten days"), hit("a", "10 days"), hit("b", "It takes\n10  DAYS.")]
    assert first_match(golden, hits) == 3
    assert first_match(golden, hits[:2]) is None


def test_scores():
    positions = [1, 4, None, 30]
    assert recall(positions, 5) == 0.5
    assert reciprocal_rank(positions) == pytest.approx((1 + 1 / 4 + 1 / 30) / 4)


def test_passages_missing_from_the_index_are_reported(pool, embedder, tmp_path):
    (tmp_path / "a.md").write_text("# A\n\nRefunds take ten days.")
    ingest_folder(pool, embedder, tmp_path, tenant_id=1, max_chars=2000)
    here = Case(**case({"source": "a.md", "text": "take ten days"}))
    gone = Case(**case({"source": "a.md", "text": "take five days"}, question="Gone?"))

    (missing,) = missing_passages(pool, 1, [here, gone])
    assert missing.startswith("Gone?")
    assert len(missing_passages(pool, 2, [here])) == 1
