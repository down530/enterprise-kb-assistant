"""Tests for answer streaming without external API calls."""
import asyncio

from langchain_core.messages import AIMessageChunk

from llm import deepseek_client


def test_default_model_config_disables_thinking(monkeypatch):
    kwargs = {}

    class FakeChatOpenAI:
        def __init__(self, **options):
            kwargs.update(options)

    monkeypatch.setattr(deepseek_client, "ChatOpenAI", FakeChatOpenAI)
    monkeypatch.setattr(deepseek_client, "DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setattr(deepseek_client, "DEEPSEEK_MODEL", "deepseek-flash")
    deepseek_client.get_llm.cache_clear()
    try:
        deepseek_client.get_llm()
    finally:
        deepseek_client.get_llm.cache_clear()

    assert kwargs["model"] == "deepseek-flash"
    assert kwargs["extra_body"] == {"thinking": {"type": "disabled"}}


class FakeStreamingLLM:
    async def astream(self, _messages):
        yield AIMessageChunk(content="年假")
        yield AIMessageChunk(
            content="规则。",
            usage_metadata={
                "input_tokens": 12,
                "output_tokens": 4,
                "total_tokens": 16,
            },
        )


def test_generate_answer_streams_chunks_and_keeps_usage(monkeypatch):
    monkeypatch.setattr(
        deepseek_client,
        "get_llm",
        lambda _temperature, stream_usage=False: FakeStreamingLLM(),
    )
    chunks = []

    async def collect():
        async def on_chunk(content):
            chunks.append(content)

        return await deepseek_client.generate_answer(
            "system",
            "question",
            on_chunk=on_chunk,
        )

    result = asyncio.run(collect())

    assert chunks == ["年假", "规则。"]
    assert result.content == "年假规则。"
    assert result.input_tokens == 12
    assert result.output_tokens == 4
