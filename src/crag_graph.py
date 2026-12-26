"""A self-correcting (corrective) RAG graph built with LangGraph.

Flow:  contextualize (follow-ups only) -> retrieve -> grade documents -> generate answer
                                                |
                                                +-- documents poor -> rewrite -> re-retrieve
                                                +-- too many attempts -> graceful fallback

The nodes get their real abilities (searching, grading, writing) from a
CRAGDependencies object, so the graph logic can be tested without any API.

Streaming: while the graph runs, each node can send live events (status messages,
answer tokens, timings). They only reach the caller when the graph is run with
stream_mode="custom" (see src/agent_service.py). Otherwise they are ignored.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from langgraph.config import get_stream_writer
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph

from src.agent_state import AgentState, new_turn

if TYPE_CHECKING:
    from langgraph.checkpoint.base import BaseCheckpointSaver
    from langgraph.graph.state import CompiledStateGraph

DEFAULT_MAX_ITERATIONS = 3


@dataclass
class CRAGDependencies:
    """The abilities the graph needs."""

    retrieve: Callable[[str], list[dict[str, Any]]]
    grade: Callable[[str, list[dict[str, Any]]], list[dict[str, Any]]]
    generate: Callable[[str, list[dict[str, Any]], list[dict[str, Any]]], str]
    rewrite: Callable[[str, str, list[str], list[dict[str, Any]]], str]
    contextualize: Callable[[str, list[dict[str, Any]]], str] | None = None
    generate_stream: (
        Callable[[str, list[dict[str, Any]], list[dict[str, Any]]], Iterator[str]] | None
    ) = None


def fallback_answer(attempts: int) -> str:
    """Return an honest fallback response when retrieval fails after max attempts."""
    return (
        f"I could not find conclusive information about that in my knowledge base "
        f"after {attempts} search attempt(s). Please try rephrasing the question "
        f"or ask about a different topic."
    )


def emit(event: dict[str, Any]) -> None:
    """Send a live event to the caller. Does nothing when nobody is listening."""
    try:
        get_stream_writer()(event)
    except RuntimeError:
        pass


def status(node: str, message: str) -> None:
    """Emit a live status message event for a graph node."""
    emit({"type": "status", "node": node, "message": message})


def timing(node: str, started: float) -> None:
    """Emit a timing event recording elapsed milliseconds since ``started``."""
    emit({"type": "timing", "node": node, "ms": round((time.perf_counter() - started) * 1000, 1)})


def build_graph(
    deps: CRAGDependencies,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph:
    """Create and compile the corrective RAG graph."""

    def contextualize_node(state: AgentState) -> dict[str, Any]:
        """For a follow-up question, make the first search query stand on its own."""
        question = state["question"]
        history = state.get("messages", [])
        if deps.contextualize is None or not history:
            return {"query": question}
        status("contextualize", "Understanding the follow-up question...")
        started = time.perf_counter()
        standalone = (deps.contextualize(question, history) or "").strip() or question
        timing("contextualize", started)
        status("contextualize", f'Searching for: "{standalone}"')
        return {
            "query": standalone,
            "tool_logs": [
                {"node": "contextualize", "old_query": question, "new_query": standalone}
            ],
        }

    def retrieve_node(state: AgentState) -> dict[str, Any]:
        """Embed the active query and retrieve candidate passages."""
        query = state["query"]
        attempt = state.get("iteration", 0) + 1
        status("retrieve", f"Searching the knowledge base (attempt {attempt})...")
        started = time.perf_counter()
        documents = deps.retrieve(query)
        timing("retrieve", started)
        emit(
            {
                "type": "retrieved",
                "iteration": attempt,
                "query": query,
                "titles": [d.get("title", "") for d in documents],
            }
        )
        return {
            "documents": documents,
            "iteration": attempt,
            "queries_tried": [*state.get("queries_tried", []), query],
            "tool_logs": [
                {
                    "node": "retrieve",
                    "iteration": attempt,
                    "query": query,
                    "documents": len(documents),
                }
            ],
        }

    def grade_documents_node(state: AgentState) -> dict[str, Any]:
        """Filter retrieved documents down to those relevant to the query."""
        documents = state.get("documents", [])
        status("grade", "Grading retrieved documents...")
        started = time.perf_counter()
        relevant = deps.grade(state["query"], documents) if documents else []
        timing("grade", started)
        status("grade", f"{len(relevant)} of {len(documents)} passages are relevant.")
        return {
            "relevant_documents": relevant,
            "tool_logs": [
                {
                    "node": "grade",
                    "iteration": state.get("iteration", 0),
                    "checked": len(documents),
                    "relevant": len(relevant),
                }
            ],
        }

    def generate_node(state: AgentState) -> dict[str, Any]:
        """Generate a grounded answer from relevant passages, streaming if configured."""
        relevant = state["relevant_documents"]
        history = state.get("messages", [])
        status("generate", "Writing the answer...")
        started = time.perf_counter()
        if deps.generate_stream is not None:
            pieces: list[str] = []
            for piece in deps.generate_stream(state["question"], relevant, history):
                pieces.append(piece)
                emit({"type": "token", "text": piece})
            answer = "".join(pieces).strip()
        else:
            answer = deps.generate(state["question"], relevant, history)
            emit({"type": "token", "text": answer})
        timing("generate", started)
        return {
            "answer": answer,
            "fallback": False,
            "messages": [
                {"role": "user", "content": state["question"]},
                {"role": "assistant", "content": answer},
            ],
            "tool_logs": [{"node": "generate", "sources": len(relevant)}],
        }

    def rewrite_query_node(state: AgentState) -> dict[str, Any]:
        """Rewrite a weak query using conversation history and prior attempts."""
        status("rewrite", "Rewriting query...")
        started = time.perf_counter()
        new_query = deps.rewrite(
            state["question"],
            state["query"],
            state.get("queries_tried", []),
            state.get("messages", []),
        )
        timing("rewrite", started)
        new_query = (new_query or "").strip() or state["query"]
        status("rewrite", f'New query: "{new_query}"')
        return {
            "query": new_query,
            "tool_logs": [
                {"node": "rewrite", "old_query": state["query"], "new_query": new_query}
            ],
        }

    def fallback_node(state: AgentState) -> dict[str, Any]:
        """Produce a graceful fallback answer when max retrieval iterations are reached."""
        status("fallback", "No conclusive answer found. Giving an honest fallback.")
        answer = fallback_answer(state.get("iteration", 0))
        emit({"type": "token", "text": answer})
        return {
            "answer": answer,
            "fallback": True,
            "messages": [
                {"role": "user", "content": state["question"]},
                {"role": "assistant", "content": answer},
            ],
            "tool_logs": [{"node": "fallback", "attempts": state.get("iteration", 0)}],
        }

    def route_after_grading(state: AgentState) -> str:
        """Choose the next graph node based on graded document relevance and attempt count."""
        if state.get("relevant_documents"):
            return "generate_node"
        if state.get("iteration", 0) >= max_iterations:
            return "fallback_node"
        return "rewrite_query_node"

    workflow = StateGraph(AgentState)
    workflow.add_node("contextualize_node", contextualize_node)
    workflow.add_node("retrieve_node", retrieve_node)
    workflow.add_node("grade_documents_node", grade_documents_node)
    workflow.add_node("generate_node", generate_node)
    workflow.add_node("rewrite_query_node", rewrite_query_node)
    workflow.add_node("fallback_node", fallback_node)

    workflow.add_edge(START, "contextualize_node")
    workflow.add_edge("contextualize_node", "retrieve_node")
    workflow.add_edge("retrieve_node", "grade_documents_node")
    workflow.add_conditional_edges(
        "grade_documents_node",
        route_after_grading,
        {
            "generate_node": "generate_node",
            "rewrite_query_node": "rewrite_query_node",
            "fallback_node": "fallback_node",
        },
    )
    workflow.add_edge("rewrite_query_node", "retrieve_node")
    workflow.add_edge("generate_node", END)
    workflow.add_edge("fallback_node", END)

    return workflow.compile(checkpointer=checkpointer)


def run_turn(
    graph: CompiledStateGraph,
    question: str,
    thread_id: str = "default",
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    recursion_limit: int | None = None,
) -> dict[str, Any]:
    """Run one user turn and return the final state."""
    if recursion_limit is None:
        recursion_limit = max_iterations * 3 + 6
    config: dict[str, Any] = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": recursion_limit,
    }
    try:
        result: dict[str, Any] = graph.invoke(new_turn(question), config)  # type: ignore[call-overload]
        return result
    except GraphRecursionError:
        fallback_state: dict[str, Any] = dict(new_turn(question))
        fallback_state["answer"] = fallback_answer(max_iterations)
        fallback_state["fallback"] = True
        return fallback_state
