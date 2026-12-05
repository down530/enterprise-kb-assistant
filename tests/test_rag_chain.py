"""Async chain facade tests."""
import asyncio

from rag.chain import RAGChain


class FakeGraph:
    async def ainvoke(self, question, strategy):
        return {"question": question, "strategy": strategy}

    async def astream(self, question, strategy):
        yield "result", {"question": question, "strategy": strategy}


def test_chain_forwards_strategy_and_question():
    chain = RAGChain.__new__(RAGChain)
    chain.graph = FakeGraph()

    result = asyncio.run(chain.query("段落中提供什么信息？", "baseline"))

    assert result == {"question": "段落中提供什么信息？", "strategy": "baseline"}


def test_chain_stream_forwards_strategy_and_question():
    chain = RAGChain.__new__(RAGChain)
    chain.graph = FakeGraph()

    async def collect():
        return [
            item
            async for item in chain.stream("段落中提供什么信息？", "dual_reflection")
        ]

    assert asyncio.run(collect()) == [
        ("result", {"question": "段落中提供什么信息？", "strategy": "dual_reflection"})
    ]
