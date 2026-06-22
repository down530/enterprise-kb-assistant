"""
向量数据库管理模块 — ChromaDB 封装（纯向量存储模式）

不依赖 ChromaDB 内置 Embedding，所有向量由调用方预计算后传入。
这样可以绕过 ChromaDB 自动下载模型的网络问题。
"""
import chromadb
from langchain_core.documents import Document
from config.settings import (
    CHROMA_PERSIST_DIR,
    CHROMA_COLLECTION_NAME,
)


class VectorStoreManager:
    """
    ChromaDB 向量库管理器。

    纯向量存储：
    - 写入时：调用方传入预计算的 embedding 向量
    - 查询时：调用方传入预计算的查询向量
    - 不启用 ChromaDB 内置 EmbeddingFunction
    """

    def __init__(self, persist_directory: str = None):
        self.persist_directory = persist_directory or CHROMA_PERSIST_DIR
        self.collection_name = CHROMA_COLLECTION_NAME

        self._client = chromadb.PersistentClient(path=self.persist_directory)
        self._collection = self._get_or_create_collection()

    def _get_or_create_collection(self):
        """获取或创建 ChromaDB collection（不使用内置 EmbeddingFunction）"""
        collections = self._client.list_collections()
        for col in collections:
            if col.name == self.collection_name:
                return self._client.get_collection(self.collection_name)
        # 不传 embedding_function → 纯向量存储
        return self._client.create_collection(
            self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_documents(
        self,
        documents: list[Document],
        embeddings: list[list[float]] = None,
    ) -> int:
        """
        批量添加文档片段到向量库。

        Args:
            documents: langchain Document 列表
            embeddings: 对应的向量列表，形状 [N, dim]。若为 None 则跳过。

        Returns:
            实际添加的数量
        """
        if not documents:
            return 0

        ids = []
        metadatas = []
        texts = []

        for doc in documents:
            source_id = doc.metadata.get("source_id", "unknown")
            doc_id = f"{source_id}_chunk_{len(ids):04d}"
            ids.append(doc_id)
            metadatas.append(doc.metadata)
            texts.append(doc.page_content)

        if embeddings:
            self._collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
            )
        else:
            self._collection.upsert(
                ids=ids,
                documents=texts,
                metadatas=metadatas,
            )

        return len(documents)

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        department: str = None,
    ) -> tuple[list[Document], list[float]]:
        """
        语义搜索。

        Args:
            query_vector: 查询向量（由调用方预计算）
            top_k: 返回结果数量
            department: 部门名称，用于 RBAC 过滤

        Returns:
            (documents, distances) 元组
        """
        where_filter = None
        if department and department not in ["admin"]:
            where_filter = {"access_scope": {"$contains": department}}

        results = self._collection.query(
            query_embeddings=[query_vector],
            n_results=top_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        documents = []
        distances = []

        if results["ids"] and results["ids"][0] and results["documents"] and results["documents"][0]:
            for i in range(len(results["ids"][0])):
                doc = Document(
                    page_content=results["documents"][0][i],
                    metadata=dict(results["metadatas"][0][i]),
                )
                documents.append(doc)
                distances.append(results["distances"][0][i])

        return documents, distances

    def delete_by_source(self, source_id: str) -> int:
        """
        删除指定 source_id 的所有文档片段。
        """
        results = self._collection.get(
            where={"source_id": source_id},
            include=["metadatas"],
        )
        ids_to_delete = results["ids"]
        if ids_to_delete:
            self._collection.delete(ids=ids_to_delete)
        return len(ids_to_delete)

    def list_documents(self) -> list[dict]:
        """
        列出知识库中所有唯一的源文档。
        """
        all_docs = self._collection.get(include=["metadatas"])
        source_map = {}
        if not all_docs["metadatas"]:
            return []

        for i, meta in enumerate(all_docs["metadatas"]):
            sid = meta.get("source_id", "")
            if sid not in source_map:
                source_map[sid] = {
                    "source_id": sid,
                    "filename": meta.get("filename", "unknown"),
                    "filetype": meta.get("filetype", "unknown"),
                    "access_scope": meta.get("access_scope", []),
                    "chunk_count": 0,
                }
            source_map[sid]["chunk_count"] += 1

        return list(source_map.values())

    def get_stats(self) -> dict:
        """获取知识库统计信息"""
        count = self._collection.count()
        docs = self.list_documents()
        return {
            "total_chunks": count,
            "total_documents": len(docs),
            "documents": docs,
        }
