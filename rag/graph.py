"""LangGraph Self-RAG graph with retrieval and answer reflection loops."""
import asyncio
from typing import AsyncIterator, TypedDict

from langchain_core.documents import Document
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from config.settings import MAX_RETRIES, RETRIEVE_TOP_K
from kb_core.embedding import LocalEmbeddingModel
from llm.deepseek_client import generate_answer, get_llm
from rag.prompt_templates import build_system_prompt, build_user_prompt
from rag.query_rewriter import rewrite_query
from rag.safety import check_relevance, format_sources, get_fallback_response


class RAGState(TypedDict, total=False):
    question: str
    department: str
    use_query_rewrite: bool
    query_text: str
    docs: list[Document]
    scores: list[float]
    relevant: bool
    answer: str
    sources: str
    fallback: bool
    retry_count: int
    reflection: str
    conversation_history: list[dict[str, str]]
    query_used: str


class SelfRAGGraph:
    """Orchestrates retrieval grading, grounded generation, and answer grading."""

    def __init__(
        self,
        vector_store,
        embedding_model=None,
        max_retries: int = MAX_RETRIES,
    ):
        self.vector_store = vector_store
        self.embedding_model = embedding_model or LocalEmbeddingModel()
        self.max_retries = max_retries
        self.system_prompt = build_system_prompt()

        workflow = StateGraph(RAGState)
        workflow.add_node("rewrite", self._rewrite_node)
        workflow.add_node("search", self._search_node)
        workflow.add_node("grade", self._grade_node)
        workflow.add_node("generate", self._generate_node)
        workflow.add_node("judge", self._judge_node)
        workflow.add_node("fallback", self._fallback_node)
        workflow.add_node("finalize", self._finalize_node)

        workflow.add_conditional_edges(
            START,
            lambda state: "rewrite" if state["use_query_rewrite"] else "search",
            {"rewrite": "rewrite", "search": "search"},
        )
        workflow.add_edge("rewrite", "search")
        workflow.add_edge("search", "grade")
        workflow.add_conditional_edges(
            "grade",
            self._route_grade,
            {"generate": "generate", "rewrite": "rewrite", "fallback": "fallback"},
        )
        workflow.add_edge("generate", "judge")
        workflow.add_conditional_edges(
            "judge",
            self._route_judge,
            {"finalize": "finalize", "rewrite": "rewrite", "fallback": "fallback"},
        )
        workflow.add_edge("fallback", "finalize")
        workflow.add_edge("finalize", END)
        self.app = workflow.compile(checkpointer=MemorySaver())

    async def ainvoke(
        self,
        question: str,
        department: str,
        use_query_rewrite: bool = True,
        thread_id: str | None = None,
    ) -> dict:
        config = self._config(thread_id)
        result = await self.app.ainvoke(
            self._initial_state(question, department, use_query_rewrite),
            config=config,
        )
        return self._public_result(result)

    async def astream(
        self,
        question: str,
        department: str,
        use_query_rewrite: bool = True,
        thread_id: str | None = None,
    ) -> AsyncIterator[tuple[str, dict]]:
        """Yield completed graph-node updates for progress reporting over SSE."""
        state = self._initial_state(question, department, use_query_rewrite)
        async for update in self.app.astream(
            state,
            config=self._config(thread_id),
            stream_mode="updates",
        ):
            for node, values in update.items():
                state.update(values)
                yield node, values
        yield "result", self._public_result(state)

    async def _rewrite_node(self, state: RAGState) -> dict:
        original = state["question"]
        prompt = original
        if state.get("reflection"):
            prompt = (
                f"原问题：{original}\n上次检索/回答反思：{state['reflection']}\n"
                f"上次检索词：{state.get('query_text', original)}"
            )
        rewritten = await asyncio.to_thread(rewrite_query, prompt)
        retry_count = state.get("retry_count", 0)
        if state.get("reflection"):
            retry_count += 1
        return {
            "query_text": rewritten or original,
            "retry_count": retry_count,
            "reflection": "",
        }

    async def _search_node(self, state: RAGState) -> dict:
        query_text = state.get("query_text") or state["question"]
        embedding = await asyncio.to_thread(
            self.embedding_model.encode_single, query_text
        )
        docs, distances = await asyncio.to_thread(
            self.vector_store.search,
            embedding.tolist(),
            RETRIEVE_TOP_K,
            state["department"],
        )
        return {
            "query_text": query_text,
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
        user_prompt = build_user_prompt(
            state.get("docs", []),
            state["question"],
            state.get("conversation_history", []),
        )
        answer = await generate_answer(self.system_prompt, user_prompt)
        return {"answer": answer}

    async def _judge_node(self, state: RAGState) -> dict:
        docs_text = "\n\n".join(doc.page_content for doc in state.get("docs", []))
        prompt = f"""判断候选回答是否充分、且仅由参考资料支持地回答了用户问题。
如果充分，只输出 PASS；否则只输出 RETRY: 后跟简短原因。

用户问题：{state['question']}
参考资料：
{docs_text}

候选回答：
{state.get('answer', '')}
"""
        response = await get_llm(temperature=0.0, max_tokens=120).ainvoke(prompt)
        verdict = str(response.content).strip()
        passed = verdict.upper().startswith("PASS")
        return {
            "relevant": passed,
            "reflection": "" if passed else verdict.removeprefix("RETRY:").strip()
            or "答案未通过充分性评估",
        }

    async def _fallback_node(self, state: RAGState) -> dict:
        return {"answer": get_fallback_response(), "fallback": True}

    async def _finalize_node(self, state: RAGState) -> dict:
        fallback = state.get("fallback", False)
        answer = state.get("answer", get_fallback_response())
        history = list(state.get("conversation_history", []))
        history.extend(
            [
                {"role": "user", "content": state["question"]},
                {"role": "assistant", "content": answer},
            ]
        )
        return {
            "answer": answer,
            "sources": format_sources(state.get("docs", [])) if not fallback else "",
            "fallback": fallback,
            "query_used": state.get("query_text", state["question"]),
            "conversation_history": history[-12:],
        }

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
    def _initial_state(
        question: str, department: str, use_query_rewrite: bool
    ) -> RAGState:
        return {
            "question": question,
            "department": department,
            "use_query_rewrite": use_query_rewrite,
            "query_text": question,
            "docs": [],
            "scores": [],
            "relevant": False,
            "answer": "",
            "sources": "",
            "fallback": False,
            "retry_count": 0,
            "reflection": "",
        }

    @staticmethod
    def _config(thread_id: str | None) -> dict:
        import uuid

        return {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}

    @staticmethod
    def _public_result(state: dict) -> dict:
        return {
            "answer": state.get("answer", get_fallback_response()),
            "sources": state.get("sources", ""),
            "relevant_docs": state.get("docs", []),
            "fallback": state.get("fallback", False),
            "query_used": state.get("query_used", state.get("query_text", "")),
            "retry_count": state.get("retry_count", 0),
        }
