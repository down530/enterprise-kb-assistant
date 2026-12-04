"""Prompt templates for the annual-leave policy study."""

SYSTEM_PROMPT = """你是职工带薪年休假法规问答助手。请根据提供的官方法规资料回答问题。

请严格遵守以下规则：
1. **仅基于提供的参考资料回答问题**，不要使用你自己的知识或记忆。
2. 如果参考资料没有答案，明确说明“根据现有资料，我无法回答这个问题”。
3. 不要把资料范围外问题推断成法规结论。
4. 回答简洁、准确，使用中文；指出适用条件和计算口径。
5. 标注所依据的法规文件名称。"""

CITATION_TEMPLATE = """## 参考资料

{context}

---

## 用户问题

{question}"""

def build_user_prompt(context_docs: list, question: str) -> str:
    context_parts = []
    for i, doc in enumerate(context_docs):
        source = doc.metadata.get("filename", "未知文档")
        content = doc.page_content
        context_parts.append(f"[文档 {i+1} - {source}]\n{content}")

    context_text = "\n\n".join(context_parts)
    return CITATION_TEMPLATE.format(context=context_text, question=question)
