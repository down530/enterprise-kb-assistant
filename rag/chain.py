"""
RAG 链 — 组装完整的检索增强生成链路
"""
from kb_core.embedding import LocalEmbeddingModel
from kb_core.chunking import chunk_document
from kb_core.ingest import parse_document
from llm.deepseek_client import generate_answer
from rag.prompt_templates import build_system_prompt, build_user_prompt
from rag.safety import check_relevance, get_fallback_response, format_sources
from rag.query_rewriter import rewrite_query
from config.settings import RETRIEVE_TOP_K


class RAGChain:
    """
    完整的 RAG 链路：
    用户提问 → (可选)Query 改写 → Embedding → 向量检索(+RBAC) → 相关性检查 → Prompt 拼装 → LLM 生成 → 带溯源的回答
    """

    def __init__(self, vector_store):
        """
        Args:
            vector_store: VectorStoreManager 实例
        """
        self.vector_store = vector_store
        self.embedding_model = LocalEmbeddingModel()
        self.system_prompt = build_system_prompt()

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
        # 1. 查询改写（可选）
        query_text = rewrite_query(question) if use_query_rewrite else question

        # 2. 将问题向量化
        question_embedding = self.embedding_model.encode_single(query_text).tolist()

        # 3. 向量检索 + RBAC 部门过滤
        docs, scores = self.vector_store.search(
            query_vector=question_embedding,
            top_k=RETRIEVE_TOP_K,
            department=user_department,
        )

        # 4. 安全护栏：相关性检查（ChromaDB 返回余弦距离，需转为相似度）
        similarities = [1.0 - s for s in scores]  # 距离 0→相似度 1，距离 2→相似度 -1
        if not check_relevance(similarities):
            return {
                "answer": get_fallback_response(),
                "sources": "",
                "relevant_docs": [],
                "fallback": True,
                "query_used": query_text,
            }

        # 5. 拼装 Prompt
        user_prompt = build_user_prompt(docs, question)

        # 6. 调用 LLM 生成回答
        answer = self._sync_generate(user_prompt)

        # 7. 格式化来源
        sources = format_sources(docs)

        return {
            "answer": answer,
            "sources": sources,
            "relevant_docs": docs,
            "fallback": False,
            "query_used": query_text,
        }

    def _sync_generate(self, user_prompt: str) -> str:
        """
        同步调用 LLM 生成回答（Streamlit 兼容）。
        """
        import asyncio

        async def _run():
            return await generate_answer(self.system_prompt, user_prompt)

        try:
            # 尝试获取当前事件循环（Streamlit 环境中有活跃的 loop）
            loop = asyncio.get_running_loop()
            # 有活跃循环时，创建新任务
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(asyncio.run, _run())
                return future.result(timeout=60)
        except RuntimeError:
            # 无活跃循环，直接用 asyncio.run
            return asyncio.run(_run())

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
