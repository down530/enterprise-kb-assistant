"""LangGraph implementations of the RAG baseline and dual-reflection method."""
import asyncio
import time
from typing import AsyncIterator, Awaitable, Callable, Literal, TypedDict

from langchain_core.documents import Document
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from config.settings import MAX_RETRIES, RETRIEVE_TOP_K
from kb_core.embedding import LocalEmbeddingModel
from llm.deepseek_client import (
    ModelOutput,
    evaluate_answer,
    generate_answer,
)
from rag.prompt_templates import SYSTEM_PROMPT, build_user_prompt
from rag.query_rewriter import rewrite_query
from rag.safety import check_relevance, format_sources, get_fallback_response

Strategy = Literal["baseline", "dual_reflection"]


class RAGState(TypedDict, total=False):
    question: str
    strategy: Strategy
    query_text: str
    docs: list[Document]
    scores: list[float]
    relevant: bool
    answer: str
    sources: str
    fallback: bool
    retry_count: int
    reflection: str
    llm_calls: int
    input_tokens: int
    output_tokens: int
    query_used: str
    stream_tokens: bool


class RAGGraph:
    """Run comparable direct-RAG and dual-reflection flows over one retriever."""

    def __init__(
        self,
        vector_store,
        embedding_model=None,
        max_retries: int = MAX_RETRIES,
    ):
        self.vector_store = vector_store
        self.embedding_model = embedding_model or LocalEmbeddingModel()
        self.max_retries = max_retries
        self.system_prompt = SYSTEM_PROMPT

        workflow = StateGraph(RAGState)
        workflow.add_node("rewrite", self._rewrite_node)
        workflow.add_node("search", self._search_node)
        workflow.add_node("grade", self._grade_node)
        workflow.add_node("generate", self._generate_node)
        workflow.add_node("judge", self._judge_node)
        workflow.add_node("fallback", self._fallback_node)
        workflow.add_node("finalize", self._finalize_node)

        workflow.add_edge(START, "search")
        workflow.add_edge("rewrite", "search")
        workflow.add_conditional_edges(
            "search",
            self._route_search,
            {"grade": "grade", "generate": "generate"},
        )
        workflow.add_conditional_edges(
            "grade",
            self._route_grade,
            {"generate": "generate", "rewrite": "rewrite", "fallback": "fallback"},
        )
        workflow.add_conditional_edges(
            "generate",
            self._route_generate,
            {"judge": "judge", "finalize": "finalize"},
        )
        workflow.add_conditional_edges(
            "judge",
            self._route_judge,
            {"finalize": "finalize", "rewrite": "rewrite", "fallback": "fallback"},
        )
        workflow.add_edge("fallback", "finalize")
        workflow.add_edge("finalize", END)
        self.app = workflow.compile()

    async def ainvoke(self, question: str, strategy: Strategy) -> dict:
        started = time.perf_counter()
        result = await self.app.ainvoke(
            self._initial_state(question, strategy, stream_tokens=False)
        )
        return self._public_result(result, time.perf_counter() - started)

    async def astream(
        self, question: str, strategy: Strategy
    ) -> AsyncIterator[tuple[str, dict]]:
        started = time.perf_counter()
        state = self._initial_state(question, strategy, stream_tokens=True)
        async for mode, update in self.app.astream(
            state, stream_mode=["updates", "custom"]
        ):
            if mode == "custom":
                yield update["type"], update
                continue
            for node, values in update.items():
                state.update(values)
                yield node, values
        yield "result", self._public_result(
            state, time.perf_counter() - started
        )

    async def _rewrite_node(self, state: RAGState) -> dict:
        original = state["question"]
        prompt = original
        if state.get("reflection"):
            prompt = (
                f"原问题：{original}\n上次反思：{state['reflection']}\n"
                f"上次检索词：{state.get('query_text', original)}"
            )
        output = await asyncio.to_thread(rewrite_query, prompt)
        if isinstance(output, str):
            output = ModelOutput(output)
        return {
            "query_text": output.content or original,
            "retry_count": state.get("retry_count", 0)
            + bool(state.get("reflection")),
            **self._usage(state, output),
        }

    async def _search_node(self, state: RAGState) -> dict:
        query = state.get("query_text") or state["question"]
        embedding = await asyncio.to_thread(self.embedding_model.encode_single, query)
        docs, distances = await asyncio.to_thread(
            self.vector_store.search,
            embedding.tolist(),
            RETRIEVE_TOP_K,
        )
        return {
            "query_text": query,
            "docs": docs,
            "scores": [1.0 - distance for distance in distances],
        }

    async def _grade_node(self, state: RAGState) -> dict:
        relevant = check_relevance(state.get("scores", []))
        return {
            "relevant": relevant,
            "reflection": "" if relevant else "检索结果相关性低于安全阈值",
        }

    async def _generate_node(self, state: RAGState) -> dict:
        on_chunk: Callable[[str], Awaitable[None]] | None = None
        if state.get("stream_tokens"):
            writer = get_stream_writer()
            writer(
                {
                    "type": "status",
                    "message": (
                        "正在生成回答"
                        if state["strategy"] == "baseline"
                        else "正在生成候选回答，随后核验资料支持情况"
                    ),
                }
            )
            if state["strategy"] == "baseline":
                async def emit_chunk(content: str) -> None:
                    writer({"type": "token", "content": content})

                on_chunk = emit_chunk

        output = await generate_answer(
            self.system_prompt,
            build_user_prompt(state.get("docs", []), state["question"]),
            on_chunk=on_chunk,
        )
        return {
            "answer": output.content,
            "fallback": output.content.strip().startswith("根据现有资料，我无法回答"),
            **self._usage(state, output),
        }

    async def _judge_node(self, state: RAGState) -> dict:
        if state.get("stream_tokens"):
            get_stream_writer()(
                {"type": "status", "message": "正在核验回答是否有资料支持"}
            )
        docs_text = "\n\n".join(
            doc.page_content for doc in state.get("docs", [])
        )
        prompt = f"""判断候选回答是否充分、且仅由参考资料支持地回答了用户问题。
如果充分，只输出 PASS；否则只输出 RETRY: 后跟简短原因。

用户问题：{state['question']}
参考资料：
{docs_text}

候选回答：
{state.get('answer', '')}
"""
        output = await evaluate_answer(prompt)
        verdict = output.content.strip()
        passed = verdict.upper().startswith("PASS")
        return {
            "relevant": passed,
            "reflection": "" if passed else verdict.removeprefix("RETRY:").strip()
            or "答案未通过充分性评估",
            **self._usage(state, output),
        }

    async def _fallback_node(self, _state: RAGState) -> dict:
        return {"answer": get_fallback_response(), "fallback": True}

    async def _finalize_node(self, state: RAGState) -> dict:
        fallback = state.get("fallback", False)
        return {
            "sources": format_sources(state.get("docs", [])) if not fallback else "",
            "query_used": state.get("query_text", state["question"]),
        }

    @staticmethod
    def _usage(state: RAGState, output: ModelOutput) -> dict:
        return {
            "llm_calls": state.get("llm_calls", 0) + 1,
            "input_tokens": state.get("input_tokens", 0) + output.input_tokens,
            "output_tokens": state.get("output_tokens", 0) + output.output_tokens,
        }

    @staticmethod
    def _initial_state(
        question: str, strategy: Strategy, stream_tokens: bool
    ) -> RAGState:
        return {
            "question": question,
            "strategy": strategy,
            "query_text": question,
            "docs": [],
            "scores": [],
            "relevant": False,
            "answer": "",
            "sources": "",
            "fallback": False,
            "retry_count": 0,
            "reflection": "",
            "llm_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "stream_tokens": stream_tokens,
        }

    @staticmethod
    def _route_search(state: RAGState) -> str:
        return "grade" if state["strategy"] == "dual_reflection" else "generate"

    @staticmethod
    def _route_generate(state: RAGState) -> str:
        return "judge" if state["strategy"] == "dual_reflection" else "finalize"

    def _route_grade(self, state: RAGState) -> str:
        if state.get("relevant"):
            return "generate"
        return self._retry_or_fallback(state)

    def _route_judge(self, state: RAGState) -> str:
        if state.get("relevant"):
            return "finalize"
        return self._retry_or_fallback(state)

    def _retry_or_fallback(self, state: RAGState) -> str:
        return (
            "rewrite"
            if state.get("retry_count", 0) < self.max_retries
            else "fallback"
        )

    @staticmethod
    def _public_result(state: dict, elapsed_seconds: float) -> dict:
        return {
            "answer": state.get("answer", get_fallback_response()),
            "sources": state.get("sources", ""),
            "relevant_docs": state.get("docs", []),
            "scores": state.get("scores", []),
            "fallback": state.get("fallback", False),
            "query_used": state.get("query_used", state.get("query_text", "")),
            "retry_count": state.get("retry_count", 0),
            "llm_calls": state.get("llm_calls", 0),
            "input_tokens": state.get("input_tokens", 0),
            "output_tokens": state.get("output_tokens", 0),
            "elapsed_ms": round(elapsed_seconds * 1000, 2),
        }
