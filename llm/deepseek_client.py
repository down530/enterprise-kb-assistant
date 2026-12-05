"""DeepSeek client with normalized token-usage reporting."""
from dataclasses import dataclass
from functools import lru_cache
from typing import Awaitable, Callable

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from config.settings import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL


@dataclass(frozen=True)
class ModelOutput:
    content: str
    input_tokens: int = 0
    output_tokens: int = 0


@lru_cache(maxsize=4)
def get_llm(
    temperature: float = 0.1,
    max_tokens: int = 1024,
    stream_usage: bool = False,
) -> ChatOpenAI:
    if not DEEPSEEK_API_KEY or DEEPSEEK_API_KEY == "sk-your-api-key-here":
        raise ValueError("请在 .env 中设置有效的 DEEPSEEK_API_KEY")
    return ChatOpenAI(
        model=DEEPSEEK_MODEL,
        api_key=DEEPSEEK_API_KEY,
        base_url=DEEPSEEK_BASE_URL,
        temperature=temperature,
        max_tokens=max_tokens,
        stream_usage=stream_usage,
        extra_body={"thinking": {"type": "disabled"}},
    )


def _output(response) -> ModelOutput:
    usage = response.usage_metadata or response.response_metadata.get("token_usage", {})
    return ModelOutput(
        content=str(response.content),
        input_tokens=int(usage.get("input_tokens", usage.get("prompt_tokens", 0))),
        output_tokens=int(
            usage.get("output_tokens", usage.get("completion_tokens", 0))
        ),
    )


def invoke_sync(prompt: str, temperature: float, max_tokens: int) -> ModelOutput:
    return _output(get_llm(temperature, max_tokens).invoke(prompt))


async def generate_answer(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.1,
    on_chunk: Callable[[str], Awaitable[None]] | None = None,
) -> ModelOutput:
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    llm = get_llm(temperature, stream_usage=on_chunk is not None)
    if on_chunk is None:
        return _output(await llm.ainvoke(messages))

    response = None
    async for chunk in llm.astream(messages):
        if isinstance(chunk.content, str) and chunk.content:
            await on_chunk(chunk.content)
        response = chunk if response is None else response + chunk
    if response is None:
        raise RuntimeError("DeepSeek returned an empty answer stream")
    return _output(response)


async def evaluate_answer(prompt: str) -> ModelOutput:
    response = await get_llm(temperature=0.0, max_tokens=120).ainvoke(prompt)
    return _output(response)
