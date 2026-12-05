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

    def __init__(self):
        self.collection_name = CHROMA_COLLECTION_NAME

        self._client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        self._collection = self._get_or_create_collection()

    def _get_or_create_collection(self):
        """Get or create the study collection without a built-in embedder."""
        return self._client.get_or_create_collection(
            self.collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )

    def reset_collection(self) -> None:
        self._client.delete_collection(self.collection_name)
        self._collection = self._get_or_create_collection()

    def add_documents(
        self,
        documents: list[Document],
        embeddings: list[list[float]],
        chunk_offset: int = 0,
    ) -> int:
        """
        批量添加文档片段到向量库。

        Args:
            documents: langchain Document 列表
            embeddings: 对应的向量列表，形状 [N, dim]。
            chunk_offset: 当前批次在原文档片段中的起始索引。

        Returns:
            实际添加的数量
        """
        if not documents:
            return 0

        ids = []
        metadatas = []
        texts = []

        for index, doc in enumerate(documents):
            source_id = doc.metadata.get("source_id", "unknown")
            doc_id = f"{source_id}_chunk_{chunk_offset + index:04d}"
            ids.append(doc_id)
            metadatas.append(doc.metadata)
            texts.append(doc.page_content)

        if len(embeddings) != len(documents):
            raise ValueError("每个文档片段必须对应一个 embedding")
        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

        return len(documents)

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
    ) -> tuple[list[Document], list[float]]:
        """
        语义搜索。

        Args:
            query_vector: 查询向量（由调用方预计算）
            top_k: 返回结果数量
        Returns:
            (documents, distances) 元组
        """
        results = self._collection.query(
            query_embeddings=[query_vector],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        documents = []
        distances = []
        if not results["ids"] or not results["ids"][0]:
            return documents, distances

        for content, metadata, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            documents.append(
                Document(page_content=content, metadata=dict(metadata))
            )
            distances.append(distance)

        return documents, distances

    def get_stats(self) -> dict:
        return {"total_chunks": self._collection.count()}
