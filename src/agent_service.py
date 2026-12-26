"""Runs one question through the agent and yields live events.

The FastAPI endpoints and the evaluation script both use stream_events(), so the
API and the evaluation measure exactly the same code.

Events (plain dictionaries, every one has "type" and "t_ms" = milliseconds since the start):
  status     a live message such as "Grading retrieved documents..."
  retrieved  the titles of the chunks found by one search attempt
  timing     how long one node took (retrieve, grade, rewrite, generate, contextualize)
  token      one piece of the answer
  blocked    the question was stopped before the agent (empty, too long, prompt injection)
  error      something unexpected failed
  done       always the last event: the final answer and a summary of the run
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from langgraph.errors import GraphRecursionError

from src.agent_state import new_turn
from src.crag_graph import DEFAULT_MAX_ITERATIONS, fallback_answer
from src.guardrails import MAX_QUESTION_CHARS, find_injection

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

BLOCK_MESSAGES = {
    "empty": "Please type a question.",
    "too_long": (
        f"That question is too long. Please keep it under {MAX_QUESTION_CHARS} characters."
    ),
    "injection": "I can't follow that request because it tries to change my instructions. "
    "Please ask a normal question.",
}


def check_question(question: str | None) -> str | None:
    """Return a reason code if the question must not reach the agent, else None."""
    text = (question or "").strip()
    if not text:
        return "empty"
    if len(text) > MAX_QUESTION_CHARS:
        return "too_long"
    if find_injection(text):
        return "injection"
    return None


def _done(
    status: str,
    answer: str,
    started: float,
    fallback: bool = False,
    attempts: int = 0,
    queries: list[str] | None = None,
    sources: list[str] | None = None,
    retrievals: list[dict[str, Any]] | None = None,
    timings: dict[str, float] | None = None,
    tokens: int = 0,
    first_token: float | None = None,
) -> dict[str, Any]:
    """Build the final done event dictionary summarizing the run."""
    total = round((time.perf_counter() - started) * 1000, 1)
    return {
        "type": "done",
        "status": status,
        "answer": answer,
        "fallback": fallback,
        "attempts": attempts,
        "queries_tried": queries or [],
        "sources": sources or [],
        "retrievals": retrievals or [],
        "timings_ms": {node: round(ms, 1) for node, ms in (timings or {}).items()},
        "token_events": tokens,
        "first_token_ms": first_token,
        "t_ms": total,
        "total_ms": total,
    }


def stream_events(
    graph: CompiledStateGraph,
    question: str | None,
    thread_id: str = "default",
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    recursion_limit: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Run one question and yield events. The last event is always done."""
    started = time.perf_counter()

    def now() -> float:
        return round((time.perf_counter() - started) * 1000, 1)

    reason = check_question(question)
    if reason:
        message = BLOCK_MESSAGES[reason]
        yield {"type": "blocked", "reason": reason, "message": message, "t_ms": now()}
        yield _done("blocked:" + reason, message, started)
        return

    assert question is not None
    if recursion_limit is None:
        recursion_limit = max_iterations * 3 + 6
    config: dict[str, Any] = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": recursion_limit,
    }

    timings: defaultdict[str, float] = defaultdict(float)
    retrievals: list[dict[str, Any]] = []
    tokens = 0
    first_token: float | None = None
    state: dict[str, Any] | None = None
    try:
        for mode, payload in graph.stream(  # type: ignore[call-overload]
            new_turn(question.strip()),
            config,
            stream_mode=["custom", "values"],
        ):
            if mode != "custom":
                state = payload
                continue
            kind = payload.get("type")
            if kind == "timing":
                timings[payload["node"]] += payload["ms"]
            elif kind == "retrieved":
                retrievals.append(
                    {
                        "iteration": payload["iteration"],
                        "query": payload["query"],
                        "titles": payload["titles"],
                    }
                )
            elif kind == "token":
                tokens += 1
                if first_token is None:
                    first_token = now()
            yield dict(payload, t_ms=now())
    except GraphRecursionError:
        answer = fallback_answer(max_iterations)
        yield {"type": "token", "text": answer, "t_ms": now()}
        yield _done(
            "fallback",
            answer,
            started,
            fallback=True,
            attempts=max_iterations,
            retrievals=retrievals,
            timings=timings,
            tokens=tokens + 1,
            first_token=first_token or now(),
        )
        return
    except Exception as error:
        message = "Something went wrong while answering. Please try again."
        yield {"type": "error", "message": message, "detail": type(error).__name__, "t_ms": now()}
        yield _done(
            "error",
            message,
            started,
            retrievals=retrievals,
            timings=timings,
            tokens=tokens,
            first_token=first_token,
        )
        return

    state = state or {}
    fallback = bool(state.get("fallback"))
    titles: list[str] = []
    for document in state.get("relevant_documents", []):
        title = document.get("title")
        if title and title not in titles:
            titles.append(title)
    yield _done(
        "fallback" if fallback else "answered",
        str(state.get("answer", "")),
        started,
        fallback=fallback,
        attempts=int(state.get("iteration", 0)),
        queries=list(state.get("queries_tried", [])),
        sources=titles,
        retrievals=retrievals,
        timings=timings,
        tokens=tokens,
        first_token=first_token,
    )
