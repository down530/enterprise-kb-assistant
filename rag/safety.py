"""
安全护栏模块
负责：相关性阈值检查、拒答策略
"""
from config.settings import RETRIEVE_TOP_K, RELEVANCE_THRESHOLD


def check_relevance(similarity_scores: list[float]) -> bool:
    """
    检查最高相似度的得分是否达到阈值。

    Args:
        similarity_scores: 检索结果的余弦相似度列表

    Returns:
        True 表示检索结果足够相关，可以继续生成；False 表示触发"我不知道"
    """
    if not similarity_scores:
        return False
    return similarity_scores[0] >= RELEVANCE_THRESHOLD


def get_fallback_response() -> str:
    """返回兜底回复"""
    return "根据现有资料，我无法回答这个问题。如需帮助，请联系相关部门。\n\n提示：您可以尝试换一种提问方式，或联系管理员更新知识库。"


def format_sources(documents) -> str:
    """
    将检索到的文档格式化为来源引用列表。

    Args:
        documents: list[Document]

    Returns:
        格式化的来源字符串
    """
    sources = []
    for doc in documents:
        filename = doc.metadata.get("filename", "未知文档")
        content_preview = doc.page_content[:80].replace("\n", " ")
        sources.append(f"- 《{filename}》: {content_preview}...")
    return "\n".join(sources)
