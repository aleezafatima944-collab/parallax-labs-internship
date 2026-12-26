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

import time
from collections import defaultdict

from langgraph.errors import GraphRecursionError

from src.agent_state import new_turn
from src.crag_graph import DEFAULT_MAX_ITERATIONS, fallback_answer
from src.guardrails import MAX_QUESTION_CHARS, find_injection

BLOCK_MESSAGES = {
    "empty": "Please type a question.",
    "too_long": f"That question is too long. Please keep it under {MAX_QUESTION_CHARS} characters.",
    "injection": "I can't follow that request because it tries to change my instructions. "
    "Please ask a normal question.",
}


def check_question(question) -> str | None:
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
    status,
    answer,
    started,
    fallback=False,
    attempts=0,
    queries=None,
    sources=None,
    retrievals=None,
    timings=None,
    tokens=0,
    first_token=None,
):
    total = round((time.perf_counter() - started) * 1000, 1)
    return {
        "type": "done",
        "status": status,  # answered, fallback, blocked:<reason> or error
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
    graph,
    question,
    thread_id="default",
    max_iterations=DEFAULT_MAX_ITERATIONS,
    recursion_limit=None,
):
    """Run one question and yield events. The last event is always "done"."""
    started = time.perf_counter()

    def now():
        return round((time.perf_counter() - started) * 1000, 1)

    reason = check_question(question)
    if reason:
        message = BLOCK_MESSAGES[reason]
        yield {"type": "blocked", "reason": reason, "message": message, "t_ms": now()}
        yield _done("blocked:" + reason, message, started)
        return

    if recursion_limit is None:
        recursion_limit = max_iterations * 3 + 6
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": recursion_limit}

    timings = defaultdict(float)
    retrievals = []
    tokens = 0
    first_token = None
    state = None
    try:
        for mode, payload in graph.stream(
            new_turn(question.strip()), config, stream_mode=["custom", "values"]
        ):
            if mode != "custom":
                state = payload  # the full state; the last one is the final state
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
        # LangGraph's own step limit: still end with the graceful fallback.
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
    except Exception as error:  # a bug or a broken database must not break the stream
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
    titles = []
    for document in state.get("relevant_documents", []):
        if document.get("title") not in titles:
            titles.append(document.get("title"))
    yield _done(
        "fallback" if fallback else "answered",
        state.get("answer", ""),
        started,
        fallback=fallback,
        attempts=state.get("iteration", 0),
        queries=state.get("queries_tried", []),
        sources=titles,
        retrievals=retrievals,
        timings=timings,
        tokens=tokens,
        first_token=first_token,
    )
