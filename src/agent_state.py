"""LangGraph state schema and turn-initialization helper for the CRAG agent."""

import operator
from typing import Annotated, Any, TypedDict


class AgentState(TypedDict, total=False):
    """Shared state dictionary passed between LangGraph nodes across turns."""

    messages: Annotated[list[dict[str, Any]], operator.add]
    tool_logs: Annotated[list[dict[str, Any]], operator.add]
    question: str
    query: str
    queries_tried: list[str]
    documents: list[dict[str, Any]]
    relevant_documents: list[dict[str, Any]]
    iteration: int
    answer: str
    fallback: bool


def new_turn(question: str) -> AgentState:
    """Create initial per-turn state while preserving accumulated history.

    Args:
        question: The latest user question for this conversation turn.

    Returns:
        An ``AgentState`` dictionary with per-turn fields reset.
    """
    return {
        "question": question,
        "query": question,
        "queries_tried": [],
        "documents": [],
        "relevant_documents": [],
        "iteration": 0,
        "answer": "",
        "fallback": False,
    }
