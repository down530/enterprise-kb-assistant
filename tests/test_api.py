"""FastAPI SSE contract tests."""
import json

from fastapi.testclient import TestClient

from api import run_api


class FakeChain:
    async def stream(self, **kwargs):
        assert kwargs["strategy"] == "baseline"
        yield "search", {}
        yield "result", {
            "answer": "年假资格见官方法规。",
            "relevant_docs": [],
            "fallback": False,
            "query_used": kwargs["question"],
            "retry_count": 0,
            "llm_calls": 1,
            "input_tokens": 10,
            "output_tokens": 4,
            "elapsed_ms": 12.5,
        }


def test_chat_stream_emits_answer_and_metrics(monkeypatch):
    monkeypatch.setattr(run_api, "get_rag_chain", FakeChain)
    client = TestClient(run_api.app)

    response = client.post(
        "/api/chat/stream",
        json={"question": "年假资格是什么？", "strategy": "baseline"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [
        json.loads(frame.removeprefix("data: "))
        for frame in response.text.strip().split("\n\n")
    ]
    assert any(event["type"] == "chunk" for event in events)
    done = next(event for event in events if event["type"] == "done")
    assert done["elapsed_ms"] == 12.5
    assert done["llm_calls"] == 1


def test_chat_stream_rejects_unknown_strategy():
    response = TestClient(run_api.app).post(
        "/api/chat/stream",
        json={"question": "年假资格是什么？", "strategy": "unknown"},
    )
    assert response.status_code == 422
