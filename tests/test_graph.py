"""Unit tests for Self-RAG reflection routing."""
import asyncio

from langchain_core.documents import Document

from rag.graph import SelfRAGGraph


class FakeVectorStore:
    def __init__(self, distances):
        self.distances = iter(distances)
        self.search_count = 0

    def search(self, query_vector, top_k, department):
        self.search_count += 1
        distance = next(self.distances)
        return [Document(page_content="员工年假申请需通过系统提交。", metadata={"filename": "policy.md"})], [distance]


class FakeEmbedding:
    class Vector:
        @staticmethod
        def tolist():
            return [0.1, 0.2]

    def encode_single(self, text):
        return self.Vector()


class FakeGraph(SelfRAGGraph):
    async def _generate_node(self, state):
        return {"answer": "员工年假申请需通过系统提交。[来源: policy.md]"}

    async def _judge_node(self, state):
        return {"relevant": True, "reflection": ""}


def test_retrieval_reflection_retries_before_answer(monkeypatch):
    monkeypatch.setattr("rag.graph.rewrite_query", lambda text: f"{text} 年假申请")
    store = FakeVectorStore([0.9, 0.1])
    graph = FakeGraph(store, FakeEmbedding(), max_retries=1)

    result = asyncio.run(
        graph.ainvoke("年假怎么申请？", "hr", use_query_rewrite=False)
    )

    assert store.search_count == 2
    assert result["retry_count"] == 1
    assert not result["fallback"]
    assert result["relevant_docs"]


def test_retrieval_reflection_falls_back_after_retry_limit():
    store = FakeVectorStore([0.9])
    graph = FakeGraph(store, FakeEmbedding(), max_retries=0)

    result = asyncio.run(
        graph.ainvoke("火星房价是多少？", "hr", use_query_rewrite=False)
    )

    assert store.search_count == 1
    assert result["fallback"]
    assert result["sources"] == ""


class RetryOnceJudgeGraph(FakeGraph):
    def __init__(self, vector_store, embedding_model, max_retries):
        super().__init__(vector_store, embedding_model, max_retries)
        self.judge_calls = 0

    async def _judge_node(self, state):
        self.judge_calls += 1
        if self.judge_calls == 1:
            return {"relevant": False, "reflection": "答案需要补充"}
        return {"relevant": True, "reflection": ""}


def test_answer_reflection_retries_generation(monkeypatch):
    monkeypatch.setattr("rag.graph.rewrite_query", lambda text: f"{text} 申请流程")
    store = FakeVectorStore([0.1, 0.1])
    graph = RetryOnceJudgeGraph(store, FakeEmbedding(), max_retries=1)

    result = asyncio.run(
        graph.ainvoke("年假怎么申请？", "hr", use_query_rewrite=False)
    )

    assert graph.judge_calls == 2
    assert store.search_count == 2
    assert result["retry_count"] == 1
    assert not result["fallback"]


class HistoryGraph(FakeGraph):
    def __init__(self, vector_store, embedding_model):
        super().__init__(vector_store, embedding_model, max_retries=0)
        self.observed_history = []

    async def _generate_node(self, state):
        self.observed_history.append(state.get("conversation_history", []))
        return {"answer": "年假申请应通过系统提交。"}


def test_checkpointer_preserves_history_per_thread():
    store = FakeVectorStore([0.1, 0.1])
    graph = HistoryGraph(store, FakeEmbedding())

    async def ask_twice():
        await graph.ainvoke(
            "年假怎么申请？",
            "hr",
            use_query_rewrite=False,
            thread_id="u001:conversation",
        )
        await graph.ainvoke(
            "需要走什么流程？",
            "hr",
            use_query_rewrite=False,
            thread_id="u001:conversation",
        )

    asyncio.run(ask_twice())

    assert graph.observed_history[0] == []
    assert graph.observed_history[1][0] == {
        "role": "user",
        "content": "年假怎么申请？",
    }
