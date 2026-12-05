"""Focused tests for baseline and dual-reflection graph paths."""
import asyncio

from langchain_core.documents import Document

from llm.deepseek_client import ModelOutput
from rag.graph import RAGGraph


class FakeVectorStore:
    def __init__(self, distances):
        self.distances = iter(distances)
        self.search_count = 0

    def search(self, _query_vector, _top_k):
        self.search_count += 1
        distance = next(self.distances)
        document = Document(
            page_content="参考段落中明确写出了问题答案。",
            metadata={"filename": "reference passage"},
        )
        return [document], [distance]


class FakeEmbedding:
    @staticmethod
    def encode_single(_text):
        class Vector:
            @staticmethod
            def tolist():
                return [0.1, 0.2]

        return Vector()


def install_model_mocks(monkeypatch, *, verdict="PASS"):
    calls = {"rewrite": 0, "generate": 0, "judge": 0}

    def rewrite(text):
        calls["rewrite"] += 1
        return ModelOutput(f"{text} 相关关键词", 2, 1)

    async def generate(_system, _user, on_chunk=None):
        calls["generate"] += 1
        if on_chunk:
            await on_chunk("答案由参考段落")
            await on_chunk("明确支持。")
        return ModelOutput("答案由参考段落明确支持。", 10, 5)

    async def judge(_prompt):
        calls["judge"] += 1
        return ModelOutput(verdict, 4, 1)

    monkeypatch.setattr("rag.graph.rewrite_query", rewrite)
    monkeypatch.setattr("rag.graph.generate_answer", generate)
    monkeypatch.setattr("rag.graph.evaluate_answer", judge)
    return calls


def test_baseline_skips_reflection_nodes(monkeypatch):
    calls = install_model_mocks(monkeypatch)
    store = FakeVectorStore([0.99])
    graph = RAGGraph(store, FakeEmbedding())

    result = asyncio.run(graph.ainvoke("段落能回答什么？", "baseline"))

    assert store.search_count == 1
    assert calls == {"rewrite": 0, "generate": 1, "judge": 0}
    assert not result["fallback"]
    assert result["llm_calls"] == 1


def test_baseline_streams_answer_chunks(monkeypatch):
    install_model_mocks(monkeypatch)
    graph = RAGGraph(FakeVectorStore([0.99]), FakeEmbedding())

    async def collect():
        return [
            item
            async for item in graph.astream("段落能回答什么？", "baseline")
        ]

    events = asyncio.run(collect())

    assert [event[1]["content"] for event in events if event[0] == "token"] == [
        "答案由参考段落",
        "明确支持。",
    ]
    assert events[-1][0] == "result"


def test_dual_reflection_skips_rewrite_when_initial_retrieval_is_relevant(monkeypatch):
    calls = install_model_mocks(monkeypatch)
    graph = RAGGraph(FakeVectorStore([0.1]), FakeEmbedding())

    result = asyncio.run(graph.ainvoke("段落能回答什么？", "dual_reflection"))

    assert calls == {"rewrite": 0, "generate": 1, "judge": 1}
    assert result["llm_calls"] == 2
    assert result["retry_count"] == 0


def test_dual_reflection_waits_for_judgement_before_answer_output(monkeypatch):
    install_model_mocks(monkeypatch)
    graph = RAGGraph(FakeVectorStore([0.1]), FakeEmbedding())

    async def collect():
        return [
            item
            async for item in graph.astream(
                "段落能回答什么？", "dual_reflection"
            )
        ]

    events = asyncio.run(collect())

    assert not any(event[0] == "token" for event in events)
    assert any(
        event[0] == "status" and "核验" in event[1]["message"]
        for event in events
    )
    assert events[-1][0] == "result"


def test_dual_reflection_retries_low_relevance(monkeypatch):
    calls = install_model_mocks(monkeypatch)
    store = FakeVectorStore([0.9, 0.1])
    graph = RAGGraph(store, FakeEmbedding(), max_retries=1)

    result = asyncio.run(graph.ainvoke("段落能回答什么？", "dual_reflection"))

    assert store.search_count == 2
    assert calls == {"rewrite": 1, "generate": 1, "judge": 1}
    assert result["retry_count"] == 1
    assert result["llm_calls"] == 3
    assert not result["fallback"]


def test_dual_reflection_falls_back_when_retries_exhausted(monkeypatch):
    calls = install_model_mocks(monkeypatch, verdict="RETRY: 资料未支持")
    store = FakeVectorStore([0.1, 0.1])
    graph = RAGGraph(store, FakeEmbedding(), max_retries=1)

    result = asyncio.run(graph.ainvoke("段落能回答什么？", "dual_reflection"))

    assert store.search_count == 2
    assert calls["judge"] == 2
    assert result["fallback"]
    assert result["retry_count"] == 1
