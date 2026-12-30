"""Runs the real Anthropic client against canned HTTP responses."""

import json

import pytest
from anthropic import Anthropic, DefaultHttpxClient
from fastapi.testclient import TestClient

from hybrid_rag import api, reports
from hybrid_rag.answer import NOT_FOUND, Answerer
from hybrid_rag.config import MissingKeyError, Settings
from hybrid_rag.search import Hit

try:
    import httpx2 as httpx  # what current Anthropic clients use
except ImportError:
    import httpx

HIT = Hit(
    7, "https://x.com/leave/", "Leave", "Leave > Parental", "Intro.\n\nSixteen weeks.", 1, 1, 0.03
)

CITATION = {
    "type": "search_result_location",
    "cited_text": "Sixteen weeks.",
    "source": HIT.source_uri,
    "title": HIT.heading_path,
    "search_result_index": 0,
    "start_block_index": 1,
    "end_block_index": 2,
}


def sse(stop_reason="end_turn"):
    events = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": "claude-opus-5-6",
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": "", "citations": []},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "You get 16 weeks."},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "citations_delta", "citation": CITATION},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": 9},
        },
        {"type": "message_stop"},
    ]
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


@pytest.fixture
def claude(settings):
    """An Answerer, the requests it sent, and the response it will get."""

    class Claude:
        requests = []
        response = (200, sse())

    def handle(request):
        Claude.requests.append(json.loads(request.content))
        status, body = Claude.response
        return httpx.Response(status, text=body, headers={"content-type": "text/event-stream"})

    Claude.requests = []
    client = Anthropic(
        api_key="test",
        max_retries=0,
        http_client=DefaultHttpxClient(transport=httpx.MockTransport(handle)),
    )
    Claude.answerer = Answerer(client, settings)
    return Claude


def test_text_then_citation_then_done(claude):
    events = list(claude.answerer.stream("How long is parental leave?", [HIT]))
    assert events == [
        {"type": "text", "text": "You get 16 weeks."},
        {
            "type": "citation",
            "chunk_id": 7,
            "source_uri": HIT.source_uri,
            "title": HIT.heading_path,
            "quote": "Sixteen weeks.",
        },
        {"type": "done", "stop_reason": "end_turn"},
    ]


def test_a_citation_that_arrives_early_still_follows_its_text(claude):
    blocks = sse().split("\n\n")
    blocks[2], blocks[3] = blocks[3], blocks[2]
    claude.response = (200, "\n\n".join(blocks))
    events = list(claude.answerer.stream("How long?", [HIT]))
    assert [e["type"] for e in events] == ["text", "citation", "done"]


def test_chunks_are_sent_as_citable_search_results(claude):
    list(claude.answerer.stream("How long?", [HIT]))
    (request,) = claude.requests
    result, question = request["messages"][0]["content"]
    assert result["type"] == "search_result"
    assert result["citations"] == {"enabled": True}
    assert [b["text"] for b in result["content"]] == ["Intro.", "Sixteen weeks."]
    assert question == {"type": "text", "text": "How long?"}


def test_no_hits_means_no_claude_call(claude):
    events = list(claude.answerer.stream("Anything?", []))
    assert events[0]["text"] == NOT_FOUND
    assert claude.requests == []


@pytest.fixture
def web(claude, searcher, pool):
    api.app.dependency_overrides = {
        api.get_searcher: lambda: type("S", (), {"search": lambda self, q, tenant_id: [HIT]})(),
        api.get_answerer: lambda: claude.answerer,
        api.get_pool: lambda: pool,
        api.get_tenant_id: lambda: 1,
    }
    yield TestClient(api.app)  # not entered, so startup does not run
    api.app.dependency_overrides = {}


def events_of(response):
    return [
        json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")
    ]


def test_api_streams_sources_first(web):
    response = web.post("/api/ask", json={"question": "How long?"})
    assert response.status_code == 200
    assert [e["type"] for e in events_of(response)] == ["sources", "text", "citation", "done"]


def test_api_reports_a_claude_failure_in_the_stream(web, claude):
    error = {"type": "error", "error": {"type": "api_error", "message": "secret detail"}}
    claude.response = (500, json.dumps(error))
    response = web.post("/api/ask", json={"question": "How long?"})
    assert [e["type"] for e in events_of(response)] == ["sources", "error"]
    assert "secret detail" not in response.text


@pytest.mark.parametrize("question", ["", "x" * 2001])
def test_api_rejects_bad_questions(web, question):
    assert web.post("/api/ask", json={"question": question}).status_code == 422


def test_api_keeps_reported_answers_per_tenant(web, pool):
    body = {"question": "How long?", "answer": "Five days.", "comment": "It is ten."}
    assert web.post("/api/reports", json=body).status_code == 201
    (saved,) = reports.unused(pool, 1)
    assert {k: saved[k] for k in body} == body
    assert reports.unused(pool, 2) == []


def test_a_missing_claude_key_is_explained(web, settings, monkeypatch, tmp_path):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))  # no saved sign-in either
    keyless = Answerer(Anthropic(), settings)
    with pytest.raises(MissingKeyError, match="ANTHROPIC_API_KEY"):
        list(keyless.stream("How long?", [HIT]))

    api.app.dependency_overrides[api.get_answerer] = lambda: keyless
    events = events_of(web.post("/api/ask", json={"question": "How long?"}))
    assert [e["type"] for e in events] == ["sources", "error"]
    assert "ANTHROPIC_API_KEY" in events[1]["message"]


def test_an_unexpected_failure_still_ends_the_stream_with_an_error(web):
    class Broken:
        def stream(self, question, hits):
            raise ValueError("secret detail")

    api.app.dependency_overrides[api.get_answerer] = Broken
    response = web.post("/api/ask", json={"question": "How long?"})
    assert [e["type"] for e in events_of(response)] == ["sources", "error"]
    assert "secret detail" not in response.text


def test_an_empty_key_counts_as_missing(tmp_path, monkeypatch):
    for name in ("VOYAGE_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / ".env").write_text("VOYAGE_API_KEY=\nANTHROPIC_API_KEY=\n")
    empty = Settings(_env_file=tmp_path / ".env")
    assert empty.voyage_api_key is None and empty.anthropic_api_key is None
