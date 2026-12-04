"""
RAG 系统 Prompt 模板
"""

SYSTEM_PROMPT = """你是一个企业知识库助手。你的职责是根据提供的参考资料回答用户的问题。

请严格遵守以下规则：
1. **仅基于提供的参考资料回答问题**，不要使用你自己的知识或记忆。
2. 如果参考资料中没有足够信息回答用户的问题，请明确回复："根据现有资料，我无法回答这个问题。如需帮助，请联系相关部门。"
3. 每条回答必须在末尾标注来源，格式为：`[来源: 文档名称 - 段落/章节]`
4. 回答要简洁、准确、有条理，使用与用户提问相同的语言（中文）。
5. 如果多个参考资料都相关，请综合整理后回答，并分别标注各来源。"""

CITATION_TEMPLATE = """## 参考资料

{context}

---

## 用户问题

{question}"""

RESPONSE_FORMAT = """## 回答

{answer}

## 来源

{sources}"""


def build_system_prompt() -> str:
    """返回系统提示词"""
    return SYSTEM_PROMPT


def build_user_prompt(
    context_docs: list,
    question: str,
    conversation_history: list[dict[str, str]] | None = None,
) -> str:
    """
    构建用户消息，包含检索到的文档片段和问题。

    Args:
        context_docs: Document 列表，每个包含 page_content 和 metadata
        question: 用户问题

    Returns:
        格式化后的用户提示词字符串
    """
    context_parts = []
    for i, doc in enumerate(context_docs):
        source = doc.metadata.get("filename", "未知文档")
        content = doc.page_content
        context_parts.append(f"[文档 {i+1} - {source}]\n{content}")

    context_text = "\n\n".join(context_parts)
    if conversation_history:
        history_lines = [
            f"{turn['role']}: {turn['content']}"
            for turn in conversation_history[-6:]
            if turn.get("role") in {"user", "assistant"}
        ]
        if history_lines:
            context_text = (
                "以下历史对话仅用于理解当前问题中的指代，回答依据仍必须来自参考资料：\n"
                + "\n".join(history_lines)
                + "\n\n"
                + context_text
            )
    return CITATION_TEMPLATE.format(context=context_text, question=question)
