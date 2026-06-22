"""
DeepSeek API 封装 — 使用 OpenAI 兼容接口
"""
import os
from langchain_openai import ChatOpenAI
from config.settings import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL


def get_llm(temperature: float = 0.3, max_tokens: int = 1024) -> ChatOpenAI:
    """
    创建 DeepSeek LLM 实例。

    Args:
        temperature: 随机性，越低越确定（推荐 0.3 以获得准确事实性回答）
        max_tokens: 最大生成长度

    Returns:
        LangChain ChatOpenAI 实例（兼容 DeepSeek API）
    """
    if not DEEPSEEK_API_KEY:
        raise ValueError(
            "未设置 DEEPSEEK_API_KEY。请复制 .env.example 为 .env 并填入你的 API Key。"
        )

    return ChatOpenAI(
        model=DEEPSEEK_MODEL,
        api_key=DEEPSEEK_API_KEY,
        base_url=DEEPSEEK_BASE_URL,
        temperature=temperature,
        max_tokens=max_tokens,
    )


async def generate_answer(system_prompt: str, user_prompt: str, temperature: float = 0.3) -> str:
    """
    异步调用 DeepSeek API 生成回答。

    Args:
        system_prompt: 系统提示词
        user_prompt: 用户提示词（含上下文和问题）
        temperature: 温度参数

    Returns:
        模型生成的回答文本
    """
    llm = get_llm(temperature=temperature)
    from langchain_core.messages import SystemMessage, HumanMessage

    response = await llm.ainvoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ])
    return response.content
