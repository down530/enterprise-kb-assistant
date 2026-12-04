"""Small async facade shared by the API and experiment runner."""
from typing import AsyncIterator

from rag.graph import RAGGraph, Strategy


class RAGChain:
    def __init__(self, vector_store, embedding_model=None):
        self.graph = RAGGraph(vector_store, embedding_model)

    async def query(self, question: str, strategy: Strategy) -> dict:
        return await self.graph.ainvoke(question, strategy)

    async def stream(
        self, question: str, strategy: Strategy
    ) -> AsyncIterator[tuple[str, dict]]:
        async for update in self.graph.astream(question, strategy):
            yield update
