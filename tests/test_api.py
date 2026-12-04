"""FastAPI SSE contract tests."""
from fastapi.testclient import TestClient

from api import run_api


class FakeChain:
    async def stream(self, **kwargs):
        yield "search", {}
        yield "result", {
            "answer": "员工年假申请需通过系统提交。",
            "sources": "",
            "relevant_docs": [],
            "fallback": False,
            "query_used": kwargs["question"],
            "retry_count": 0,
        }


class FakeService:
    rag_chain = FakeChain()


def test_chat_stream_emits_answer_and_completion(monkeypatch):
    monkeypatch.setattr(run_api, "get_kb_service", lambda: FakeService())
    client = TestClient(run_api.app)

    response = client.post(
        "/api/chat/stream",
        json={"question": "年假怎么申请？", "user_name": "张三"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert '"type": "chunk"' in response.text
    assert '"type": "sources"' in response.text
    assert '"type": "done"' in response.text


def test_chat_stream_rejects_unknown_demo_user():
    client = TestClient(run_api.app)

    response = client.post(
        "/api/chat/stream",
        json={"question": "hello", "user_name": "unknown"},
    )

    assert response.status_code == 422
