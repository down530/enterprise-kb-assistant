"""
文本切分模块
使用 LangChain 的 RecursiveCharacterTextSplitter 按语义边界切分文档。
"""
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from config.settings import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_document(text: str, metadata: dict) -> list[Document]:
    """
    将文档文本切分为多个片段，每个片段携带相同的元数据。

    Args:
        text: 原始文档纯文本
        metadata: 文档元数据（source_id, filename, access_scope 等）

    Returns:
        Document 列表，每个 Document 的 metadata 包含源文档信息
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", "。", ".", " ", ""],
    )
    docs = splitter.create_documents([text], metadatas=[metadata])
    return list(docs)
