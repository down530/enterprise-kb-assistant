"""
查询改写模块
将口语化、模糊的问题改写为更利于检索的形式。
"""
from llm.deepseek_client import get_llm


def rewrite_query(original_query: str) -> str:
    """
    使用 LLM 将口语化问题改写为更精确的检索查询。

    例如：
        "请假怎么申请" → "请假申请流程 审批规定"
        "电脑蓝屏怎么办" → "电脑蓝屏故障处理 解决方法"

    Args:
        original_query: 用户的原始问题

    Returns:
        改写后的查询字符串
    """
    prompt = f"""请将以下口语化问题改写为更精确的检索关键词，便于在知识库中查找相关信息。
只输出改写后的关键词，用空格分隔，不要输出其他内容。

原始问题：{original_query}
改写结果："""

    llm = get_llm(temperature=0.0, max_tokens=100)
    response = llm.invoke(prompt)
    rewritten = response.content.strip()
    # 如果改写失败，返回原问题
    return rewritten if rewritten else original_query
