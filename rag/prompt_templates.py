"""Prompt templates for extractive reading-comprehension questions."""

from langchain_core.documents import Document

SYSTEM_PROMPT = """你是中文阅读理解问答助手。请根据提供的参考段落回答问题。

请严格遵守以下规则：
1. **仅基于提供的参考资料回答问题**，不要使用你自己的知识或记忆。
2. 先回答参考段落明确支持的部分；如果段落没有答案，明确说明“根据现有资料，我无法回答这个问题”。
3. 不要根据常识、人物标题或外部知识猜测答案，也不要编造参考段落没有提供的信息。
4. 回答简洁、准确，尽量使用段落中的原文表述；可以指出所依据的段落标题。"""

CITATION_TEMPLATE = """## 参考资料

{context}

---

## 用户问题

{question}"""

def build_user_prompt(context_docs: list[Document], question: str) -> str:
    context_parts = []
    for i, doc in enumerate(context_docs):
        source = doc.metadata.get("filename", "未知文档")
        content = doc.page_content
        context_parts.append(f"[文档 {i+1} - {source}]\n{content}")

    context_text = "\n\n".join(context_parts)
    return CITATION_TEMPLATE.format(context=context_text, question=question)
