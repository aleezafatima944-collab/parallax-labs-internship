"""FastAPI web service around the corrective RAG agent.

Endpoints:
  GET  /api/health                        is the service up, and is the agent ready
  POST /api/chat                          ask a question, get the final answer as JSON
  POST /api/chat/stream                   ask a question, get live events (Server-Sent Events)
  GET  /api/threads/{thread_id}/history   the saved conversation of one thread

Run it:   uvicorn src.api:app --port 8000      (interactive docs: http://127.0.0)

The agent itself is synchronous (Groq client, ChromaDB). The endpoints run it in
worker threads, so one slow question never blocks the other requests.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path as FilePath
from typing import Annotated, Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Path, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import RedirectResponse, StreamingResponse
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, ConfigDict, Field

from src.agent_service import stream_events
from src.guardrails import MAX_QUESTION_CHARS

load_dotenv()

DB_PATH = os.getenv("AGENT_DB_PATH", "data/agent_memory.db")
THREAD_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


# ---------------------------------------------------------------- request and response shapes
class ChatRequest(BaseModel):
    """Input payload for chat and streaming endpoints."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)

    question: str = Field(
        min_length=1, max_length=MAX_QUESTION_CHARS, description="The question to ask the agent."
    )
    thread_id: str | None = Field(
        default=None,
        pattern=THREAD_PATTERN,
        description="Conversation name. Use the same one to continue a conversation. "
        "A new one is created when it is left out.",
    )


class ChatResponse(BaseModel):
    """Structured JSON response returned by POST /api/chat."""

    thread_id: str
    status: str  # answered, fallback, blocked:<reason> or error
    answer: str
    fallback: bool
    attempts: int
    queries_tried: list[str]
    sources: list[str]
    timings_ms: dict[str, float]
    first_token_ms: float | None
    total_ms: float


# ---------------------------------------------------------------- helpers
def sse(event_type: str, data: dict[str, Any]) -> str:
    """Format one Server-Sent Event."""
    return f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def sse_stream(graph: CompiledStateGraph, question: str, thread_id: str) -> Iterator[str]:
    """A sync generator of SSE text. Starlette runs it in a worker thread."""
    yield sse("start", {"type": "start", "thread_id": thread_id})
    for event in stream_events(graph, question, thread_id=thread_id):
        yield sse(event["type"], event)


def build_real_graph(
    stack: ExitStack, db_path: str = DB_PATH, warm_up: bool = True
) -> CompiledStateGraph:
    """Build the real agent: Groq model, ChromaDB search and SQLite memory."""
    from langgraph.checkpoint.sqlite import SqliteSaver

    from src.crag_graph import build_graph
    from src.crag_nodes import build_dependencies

    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is missing. Add it to your .env file.")

    FilePath(db_path).parent.mkdir(parents=True, exist_ok=True)
    saver = stack.enter_context(SqliteSaver.from_conn_string(db_path))
    deps = build_dependencies(streaming=True)
    if warm_up:
        try:
            deps.retrieve("warm up")
        except Exception as error:
            print(f"Warning: the warm-up search failed ({type(error).__name__}).")
    return build_graph(deps, checkpointer=saver)


def get_graph(request: Request) -> CompiledStateGraph:
    """Retrieve the active compiled graph from application state or raise HTTP 503."""
    graph: CompiledStateGraph | None = request.app.state.graph
    if graph is None:
        raise HTTPException(status_code=503, detail="The agent is not ready yet.")
    return graph


GraphDep = Annotated[CompiledStateGraph, Depends(get_graph)]


# ---------------------------------------------------------------- the app
def create_app(
    graph: CompiledStateGraph | None = None,
    db_path: str = DB_PATH,
    warm_up: bool = True,
) -> FastAPI:
    """Create the FastAPI app. Builds the real agent unless a test graph is passed."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        with ExitStack() as stack:
            if app.state.graph is None:
                app.state.graph = build_real_graph(stack, db_path, warm_up)
            yield

    app = FastAPI(
        title="Corrective RAG Agent API",
        description="A LangGraph agent that searches Wikipedia articles, grades the results, "
        "rewrites poor queries and streams its progress live.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.graph = graph

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    @app.get("/api/health")
    async def health(request: Request) -> dict[str, str | bool]:
        return {"status": "ok", "agent_ready": request.app.state.graph is not None}

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(body: ChatRequest, response: Response, graph: GraphDep) -> ChatResponse:
        thread_id = body.thread_id or uuid.uuid4().hex
        events = await run_in_threadpool(
            lambda: list(stream_events(graph, body.question, thread_id=thread_id))
        )
        done = events[-1]
        if done["status"] == "error":
            response.status_code = 500
        return ChatResponse(
            thread_id=thread_id,
            **{key: done[key] for key in ChatResponse.model_fields if key != "thread_id"},
        )

    @app.post("/api/chat/stream")
    async def chat_stream(body: ChatRequest, graph: GraphDep) -> StreamingResponse:
        thread_id = body.thread_id or uuid.uuid4().hex
        return StreamingResponse(
            sse_stream(graph, body.question, thread_id),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/threads/{thread_id}/history")
    async def history(
        graph: GraphDep,
        thread_id: Annotated[str, Path(pattern=THREAD_PATTERN)],
    ) -> dict[str, Any]:
        saved = await run_in_threadpool(
            graph.get_state,
            {"configurable": {"thread_id": thread_id}},
        )
        values = saved.values or {}
        return {"thread_id": thread_id, "messages": values.get("messages", [])}

    return app


app = create_app()
