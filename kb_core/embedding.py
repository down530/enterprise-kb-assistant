"""
Embedding 模块 — 使用本地 BGE 中文嵌入模型
优先从本地缓存加载，避免反复联网下载
"""
import numpy as np
from config.settings import EMBEDDING_MODEL_NAME


class LocalEmbeddingModel:
    """本地 BGE Embedding 模型封装"""

    def __init__(self):
        from sentence_transformers import SentenceTransformer

        # 优先本地缓存，缓存不存在时自动从 hf-mirror 下载
        try:
            self.model = SentenceTransformer(
                EMBEDDING_MODEL_NAME,
                device="cpu",
                local_files_only=True,
            )
        except Exception:
            self.model = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")

    def encode(self, texts: list[str]) -> np.ndarray:
        """将文本列表编码为归一化向量"""
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        return embeddings

    def encode_single(self, text: str) -> np.ndarray:
        """编码单个文本"""
        return self.model.encode(text, normalize_embeddings=True)
