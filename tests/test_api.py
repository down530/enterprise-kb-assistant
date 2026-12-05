"""FastAPI SSE contract tests."""
import json

from fastapi.testclient import TestClient

from api import run_api


class FakeChain:
    async def stream(self, **kwargs):
        assert kwargs["strategy"] == "baseline"
        yield "search", {}
        yield "result", {
            "answer": "答案见参考段落。",
            "relevant_docs": [],
            "fallback": False,
            "query_used": kwargs["question"],
            "retry_count": 0,
            "llm_calls": 1,
            "input_tokens": 10,
            "output_tokens": 4,
            "elapsed_ms": 12.5,
        }


class StreamingFakeChain:
    async def stream(self, **kwargs):
        yield "token", {"type": "token", "content": "参考答案"}
        yield "result", {
            "answer": "参考答案",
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
    with TestClient(run_api.app) as client:
        response = client.post(
            "/api/chat/stream",
            json={"question": "段落中提供什么信息？", "strategy": "baseline"},
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [
        json.loads(frame.removeprefix("data: "))
        for frame in response.text.strip().split("\n\n")
    ]
    assert any(event["type"] == "chunk" for event in events)
    assert any(
        event.get("step") and event["message"].startswith("检索：")
        for event in events
    )
    done = next(event for event in events if event["type"] == "done")
    assert done["elapsed_ms"] == 12.5
    assert done["llm_calls"] == 1


def test_chat_stream_does_not_repeat_streamed_answer(monkeypatch):
    monkeypatch.setattr(run_api, "get_rag_chain", StreamingFakeChain)
    with TestClient(run_api.app) as client:
        response = client.post(
            "/api/chat/stream",
            json={"question": "段落中提供什么信息？", "strategy": "baseline"},
        )

    answer_chunks = [
        json.loads(frame.removeprefix("data: "))["content"]
        for frame in response.text.strip().split("\n\n")
        if '"type": "chunk"' in frame
    ]
    assert answer_chunks == ["参考答案"]


def test_chat_stream_rejects_unknown_strategy(monkeypatch):
    monkeypatch.setattr(run_api, "get_rag_chain", FakeChain)
    with TestClient(run_api.app) as client:
        response = client.post(
            "/api/chat/stream",
            json={"question": "段落中提供什么信息？", "strategy": "unknown"},
        )
    assert response.status_code == 422


def test_step_trace_names_both_reflection_layers():
    retrieval_step = run_api._step_status(
        "grade", {"relevant": True, "scores": [0.72]}, "dual_reflection"
    )
    answer_step = run_api._step_status(
        "judge", {"relevant": True}, "dual_reflection"
    )

    assert retrieval_step.startswith("第一层反思：")
    assert "0.72" in retrieval_step
    assert answer_step.startswith("第二层反思：")
    assert "通过" in answer_step
    assert run_api._step_status(
        "judge", {"relevant": True}, "baseline"
    ) is None
