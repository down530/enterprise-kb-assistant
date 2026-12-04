"""FastAPI application exposing the RAG pipeline over Server-Sent Events."""
import json
import logging
import uuid
from functools import lru_cache
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from starlette.requests import Request
from starlette.responses import StreamingResponse

from config.settings import API_HOST, API_PORT, FRONTEND_ORIGIN
from kb_core.vector_store import VectorStoreManager
from rbac.models import DEMO_USERS
from rag.chain import RAGChain

logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    user_name: str
    thread_id: uuid.UUID | None = None
    use_query_rewrite: bool = True


@lru_cache(maxsize=1)
def get_rag_chain() -> RAGChain:
    return RAGChain(VectorStoreManager())


app = FastAPI(title="Enterprise Knowledge Base Assistant API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_ORIGIN],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/api/chat/stream")
async def stream_chat(payload: ChatRequest, request: Request) -> StreamingResponse:
    user = DEMO_USERS.get(payload.user_name)
    if user is None:
        raise HTTPException(status_code=422, detail="未知的演示用户")
    if not payload.question.strip():
        raise HTTPException(status_code=422, detail="问题不能为空")

    thread_id = f"{user.user_id}:{payload.thread_id or uuid.uuid4()}"

    async def events() -> AsyncIterator[str]:
        try:
            yield _event({"type": "status", "message": "正在分析问题"})
            chain = get_rag_chain()
            result = None
            async for node, update in chain.stream(
                question=payload.question.strip(),
                user_department=user.department,
                use_query_rewrite=payload.use_query_rewrite,
                thread_id=thread_id,
            ):
                if await request.is_disconnected():
                    return
                if node == "result":
                    result = update
                else:
                    yield _event(
                        {
                            "type": "status",
                            "message": _STATUS_MESSAGES.get(node, "正在处理"),
                        }
                    )

            if result is None:
                raise RuntimeError("RAG graph completed without a result")

            answer = result["answer"]
            for offset in range(0, len(answer), 32):
                if await request.is_disconnected():
                    return
                yield _event({"type": "chunk", "content": answer[offset : offset + 32]})

            sources = [
                {
                    "filename": doc.metadata.get("filename", "未知文档"),
                    "preview": doc.page_content[:180].replace("\n", " "),
                }
                for doc in result.get("relevant_docs", [])
            ] if not result["fallback"] else []
            yield _event({"type": "sources", "sources": sources})
            yield _event(
                {
                    "type": "done",
                    "fallback": result["fallback"],
                    "query_used": result["query_used"],
                    "retry_count": result.get("retry_count", 0),
                }
            )
        except Exception:
            logger.exception("SSE chat request failed")
            yield _event(
                {"type": "error", "message": "问答暂时不可用，请检查服务配置后重试"}
            )

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _event(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


_STATUS_MESSAGES = {
    "rewrite": "检索表达已优化",
    "search": "知识库检索完成",
    "grade": "检索相关性评估完成",
    "generate": "回答已生成",
    "judge": "回答充分性评估完成",
    "fallback": "已生成资料不足回复",
    "finalize": "来源已整理",
}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.run_api:app", host=API_HOST, port=API_PORT, reload=False)
