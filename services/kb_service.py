"""
高层知识库编排服务
"""
from pathlib import Path

from kb_core.vector_store import VectorStoreManager
from kb_core.ingest import parse_document
from kb_core.chunking import chunk_document
from rag.chain import RAGChain
from rbac.models import User, DEMO_USERS
from rbac.engine import filter_documents_by_user


class KnowledgeBaseService:
    """
    知识库高层服务，封装所有业务逻辑。

    提供：
    - 构建知识库（批量导入文档）
    - 问答（带 RBAC 和溯源）
    - 文档管理（增删查）
    """

    def __init__(self, vector_store: VectorStoreManager = None):
        self.vector_store = vector_store or VectorStoreManager()
        self._rag_chain = None

    @property
    def rag_chain(self) -> RAGChain:
        if self._rag_chain is None:
            self._rag_chain = RAGChain(self.vector_store)
        return self._rag_chain

    # ── 知识库管理 ──

    def build_from_directory(self, dir_path: str | Path, recursive: bool = False) -> dict:
        """
        从目录批量构建知识库。

        Args:
            dir_path: 文档目录路径
            recursive: 是否递归子目录

        Returns:
            {"added": int, "failed": int, "details": [...]}
        """
        dir_path = Path(dir_path)
        stats = {"added": 0, "failed": 0, "details": []}

        files = sorted(dir_path.rglob("*")) if recursive else sorted(dir_path.glob("*"))

        for f in files:
            if not f.is_file():
                continue
            try:
                text, metadata = parse_document(f)
                chunks = chunk_document(text, metadata)
                count = self.vector_store.add_documents(chunks)
                stats["added"] += count
                stats["details"].append({"file": f.name, "chunks": count, "status": "ok"})
            except Exception as e:
                stats["failed"] += 1
                stats["details"].append({"file": f.name, "error": str(e), "status": "fail"})

        return stats

    def delete_document(self, filename: str) -> bool:
        """
        按文件名删除文档（增量更新）。

        Args:
            filename: 文档文件名

        Returns:
            是否成功删除
        """
        from kb_core.ingest import compute_source_id
        source_id = compute_source_id(filename)
        deleted = self.vector_store.delete_by_source(source_id)
        return deleted > 0

    def list_documents(self, user: User = None) -> list[dict]:
        """
        列出所有文档，可根据用户权限过滤。

        Args:
            user: 当前用户（可选），admin 查看全部

        Returns:
            文档元数据列表
        """
        all_docs = self.vector_store.list_documents()
        if user:
            return filter_documents_by_user(all_docs, user)
        return all_docs

    def get_stats(self) -> dict:
        """获取知识库统计信息"""
        return self.vector_store.get_stats()

    # ── 问答 ──

    def ask(self, question: str, user: User, use_rewrite: bool = True) -> dict:
        """
        执行一次问答。

        Args:
            question: 用户问题
            user: 当前用户（含部门信息）
            use_rewrite: 是否启用查询改写

        Returns:
            RAGChain.query() 的结果 dict
        """
        return self.rag_chain.query(
            question=question,
            user_department=user.department,
            use_query_rewrite=use_rewrite,
        )
