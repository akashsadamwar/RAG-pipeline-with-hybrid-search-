import json

import pytest

from hybrid_rag import evaluation
from hybrid_rag.answer import NOT_FOUND
from hybrid_rag.evaluation import evidence_position, recall, reciprocal_rank, regressions
from hybrid_rag.golden import Case
from hybrid_rag.search import Hit


def case(*evidence, **changes):
    fields = {"id": "q1", "split": "dev", "type": "exact", "question": "Q?", "answer": "A."}
    facts = [[{"source": s, "text": t} for s, t in fact] for fact in evidence]
    return Case(**{**fields, "origin": "drafted_by_claude", "evidence": facts, **changes})


def hit(source, content):
    return Hit(1, source, "T", "T", content, 1, 1, 0.1)


def test_any_passage_for_a_fact_counts_but_only_on_its_own_page():
    golden = case([("a", "Ten days"), ("b", "10 days")])
    hits = [hit("c", "ten days"), hit("a", "10 days"), hit("b", "It takes\n10  DAYS.")]
    assert evidence_position(golden, hits) == 3
    assert evidence_position(golden, hits[:2]) is None


def test_every_fact_of_a_multi_hop_question_is_needed():
    golden = case([("a", "tier 2")], [("b", "12 months")], type="multi_hop")
    hits = [hit("b", "12 months"), hit("c", "other"), hit("a", "tier 2")]
    assert evidence_position(golden, hits) == 3
    assert evidence_position(golden, hits[:2]) is None


def test_scores():
    positions = [1, 4, None, 30]
    assert recall(positions, 5) == 0.5
    assert reciprocal_rank(positions) == pytest.approx((1 + 1 / 4 + 1 / 30) / 4)


def test_the_report_hides_missed_test_questions(settings):
    cases = [case([("a", "x")], id="q1", question="Dev?")]
    cases.append(case([("b", "y")], id="q2", question="Secret?", split="test"))
    found = {"hybrid": {"q1": None, "q2": None}}
    report = evaluation.retrieval_report(found, cases, settings)
    assert "Dev?" in report and "Secret?" not in report and "1 test questions" in report


def test_regressions(tmp_path):
    path, cases = tmp_path / "baseline.json", [case([("a", "x")])]
    before = {"hybrid": {"recall@5": 0.80}, "answers": {"faithfulness": 0.90}}
    assert regressions(path, "setup", cases, before) == ["no baseline is saved for setup"]

    evaluation.save_baseline(path, "setup", cases, before)
    evaluation.save_baseline(path, "other", cases, {})
    assert set(json.loads(path.read_text())) == {"setup", "other"}
    small = {"hybrid": {"recall@5": 0.78}, "answers": {"faithfulness": 0.86}}
    assert regressions(path, "setup", cases, small) == []
    big = {"hybrid": {"recall@5": 0.76}, "answers": {"faithfulness": 0.95}}
    assert regressions(path, "setup", cases, big) == ["hybrid recall@5 fell from 0.80 to 0.76"]

    edited = [case([("a", "x")], answer="Changed.")]
    (stale,) = regressions(path, "setup", edited, before)
    assert "golden set" in stale


def test_answer_scores_separate_declining_from_quality(settings, monkeypatch):
    texts = {"Known?": "Ten days.", "Gave up?": NOT_FOUND, "Unknown?": NOT_FOUND, "Made up?": "7"}
    cases = [case([("a", "x")], id=q, question=q) for q in ("Known?", "Gave up?")]
    cases += [
        case(id=q, question=q, type="unanswerable", answer="") for q in ("Unknown?", "Made up?")
    ]

    class Fake:
        def search(self, question, tenant_id):
            return []

        def stream(self, question, hits):
            yield {"type": "text", "text": texts[question]}

    async def judge(answered, settings):
        assert [a[0].question for a in answered] == ["Known?"]
        return [0.9], [0.8]

    monkeypatch.setattr(evaluation, "_judge", judge)
    assert evaluation.score_answers(Fake(), Fake(), cases, settings) == {
        "faithfulness": 0.9,
        "factual correctness": 0.8,
        "has a citation": 0,
        "answered when answerable": 0.5,
        "declined when unanswerable": 0.5,
    }
