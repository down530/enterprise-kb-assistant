"""Rewrite a user question into retrieval-focused terms."""
from llm.deepseek_client import ModelOutput, invoke_sync


def rewrite_query(original_query: str) -> ModelOutput:
    prompt = f"""请将以下口语化问题改写为更精确的检索关键词，便于在知识库中查找相关信息。
只输出改写后的关键词，用空格分隔，不要输出其他内容。

原始问题：{original_query}
改写结果："""

    response = invoke_sync(prompt, temperature=0.0, max_tokens=100)
    return ModelOutput(
        response.content.strip() or original_query,
        response.input_tokens,
        response.output_tokens,
    )
