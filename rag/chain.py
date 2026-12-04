"""Compatibility facade for the LangGraph-backed RAG pipeline."""
import asyncio
import concurrent.futures

from kb_core.embedding import LocalEmbeddingModel
from kb_core.chunking import chunk_document
from kb_core.ingest import parse_document
from rag.graph import SelfRAGGraph


class RAGChain:
    """
    Retains the synchronous interface used by Streamlit while exposing async
    methods for the FastAPI service.
    """

    def __init__(self, vector_store):
        """
        Args:
            vector_store: VectorStoreManager 实例
        """
        self.vector_store = vector_store
        self.embedding_model = LocalEmbeddingModel()
        self.graph = SelfRAGGraph(vector_store, self.embedding_model)

    def query(self, question: str, user_department: str = "hr", use_query_rewrite: bool = True) -> dict:
        """
        执行一次完整的 RAG 查询。

        Args:
            question: 用户问题
            user_department: 用户所属部门（用于 RBAC 过滤）
            use_query_rewrite: 是否启用查询改写

        Returns:
            dict: {
                "answer": str,       # 生成的回答
                "sources": str,      # 来源引用
                "relevant_docs": list[Document],  # 相关文档
                "fallback": bool,    # 是否触发了兜底回复
                "query_used": str,   # 实际使用的查询词
            }
        """
        return self._run_sync(
            self.query_async(
                question,
                user_department=user_department,
                use_query_rewrite=use_query_rewrite,
            )
        )

    async def query_async(
        self,
        question: str,
        user_department: str = "hr",
        use_query_rewrite: bool = True,
        thread_id: str | None = None,
    ) -> dict:
        return await self.graph.ainvoke(
            question,
            user_department,
            use_query_rewrite,
            thread_id,
        )

    async def stream(
        self,
        question: str,
        user_department: str = "hr",
        use_query_rewrite: bool = True,
        thread_id: str | None = None,
    ):
        async for update in self.graph.astream(
            question,
            user_department,
            use_query_rewrite,
            thread_id,
        ):
            yield update

    @staticmethod
    def _run_sync(awaitable):
        try:
            asyncio.get_running_loop()
            with concurrent.futures.ThreadPoolExecutor() as executor:
                return executor.submit(asyncio.run, awaitable).result(timeout=120)
        except RuntimeError:
            return asyncio.run(awaitable)

    def ingest_document(self, file_path, metadata: dict = None) -> int:
        """
        解析、切分、嵌入并存储单个文档。

        Returns:
            插入的 chunk 数量
        """
        text, doc_metadata = parse_document(file_path)
        if metadata:
            doc_metadata.update(metadata)

        chunks = chunk_document(text, doc_metadata)
        return self.vector_store.add_documents(chunks)
