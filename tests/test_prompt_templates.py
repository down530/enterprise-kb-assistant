"""Prompt guidance for extractive reading-comprehension questions."""
from rag.prompt_templates import SYSTEM_PROMPT, build_user_prompt


def test_answers_are_limited_to_the_retrieved_passages():
    assert "中文阅读理解问答助手" in SYSTEM_PROMPT
    assert "仅基于提供的参考资料回答问题" in SYSTEM_PROMPT
    assert "段落没有答案" in SYSTEM_PROMPT
    assert "不要根据常识" in SYSTEM_PROMPT


def test_user_prompt_includes_retrieved_passage():
    from langchain_core.documents import Document

    prompt = build_user_prompt(
        [
            Document(
                page_content="参考段落包含事实。",
                metadata={"filename": "source passage"},
            )
        ],
        "段落中提供什么信息？",
    )

    assert "参考段落包含事实" in prompt
    assert "source passage" in prompt
