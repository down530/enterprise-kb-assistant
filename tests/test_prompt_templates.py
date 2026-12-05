"""Prompt guidance for questions with partially documented answers."""
from rag.prompt_templates import SYSTEM_PROMPT, build_user_prompt


def test_application_questions_answer_statutory_rules_before_missing_details():
    assert "员工劳动权益问答助手" in SYSTEM_PROMPT
    assert "先回答资料明确支持的部分" in SYSTEM_PROMPT
    assert "单位统筹安排并考虑职工本人意愿" in SYSTEM_PROMPT
    assert "不能自行编造" in SYSTEM_PROMPT
    assert "建议向本单位人事部门确认" in SYSTEM_PROMPT
    assert "报销、OA流程" in SYSTEM_PROMPT


def test_user_prompt_includes_retrieved_law_excerpt():
    from langchain_core.documents import Document

    prompt = build_user_prompt(
        [
            Document(
                page_content="单位统筹安排年休假。",
                metadata={"filename": "employee_annual_leave_regulation.md"},
            )
        ],
        "年假怎么申请？",
    )

    assert "单位统筹安排年休假" in prompt
    assert "employee_annual_leave_regulation.md" in prompt
