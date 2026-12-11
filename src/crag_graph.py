"""A self-correcting (corrective) RAG graph built with LangGraph.

Flow:  contextualize (follow-ups only) -> retrieve -> grade documents -> generate answer
                                                |
                                                +-- documents poor -> rewrite query -> retrieve again
                                                +-- too many attempts -> graceful fallback

The nodes get their real abilities (searching, grading, writing) from a
CRAGDependencies object, so the graph logic can be tested without any API.
"""
from dataclasses import dataclass
from typing import Callable, Optional

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph

from src.agent_state import AgentState, new_turn

DEFAULT_MAX_ITERATIONS = 3


@dataclass
class CRAGDependencies:
    """The abilities the graph needs."""

    retrieve: Callable   # (query) -> list of chunk dicts
    grade: Callable      # (query, chunks) -> the chunks that are relevant
    generate: Callable   # (question, relevant chunks, history) -> answer text
    rewrite: Callable    # (question, last query, queries tried, history) -> new query text
    # Optional: (question, history) -> standalone search query. None means "off".
    contextualize: Optional[Callable] = None


def fallback_answer(attempts):
    return (
        f"I could not find conclusive information about that in my knowledge base "
        f"after {attempts} search attempt(s). Please try rephrasing the question "
        f"or ask about a different topic."
    )


def build_graph(deps, max_iterations=DEFAULT_MAX_ITERATIONS, checkpointer=None):
    """Create and compile the corrective RAG graph."""

    def contextualize_node(state):
        """For a follow-up question, make the first search query stand on its own."""
        question = state["question"]
        history = state.get("messages", [])
        if deps.contextualize is None or not history:
            return {"query": question}
        standalone = (deps.contextualize(question, history) or "").strip() or question
        return {
            "query": standalone,
            "tool_logs": [{"node": "contextualize", "old_query": question,
                           "new_query": standalone}],
        }

    def retrieve_node(state):
        query = state["query"]
        documents = deps.retrieve(query)
        iteration = state.get("iteration", 0) + 1
        return {
            "documents": documents,
            "iteration": iteration,
            "queries_tried": state.get("queries_tried", []) + [query],
            "tool_logs": [{"node": "retrieve", "iteration": iteration,
                           "query": query, "documents": len(documents)}],
        }

    def grade_documents_node(state):
        documents = state.get("documents", [])
        relevant = deps.grade(state["query"], documents) if documents else []
        return {
            "relevant_documents": relevant,
            "tool_logs": [{"node": "grade", "iteration": state.get("iteration", 0),
                           "checked": len(documents), "relevant": len(relevant)}],
        }

    def generate_node(state):
        answer = deps.generate(
            state["question"], state["relevant_documents"], state.get("messages", [])
        )
        return {
            "answer": answer,
            "fallback": False,
            "messages": [
                {"role": "user", "content": state["question"]},
                {"role": "assistant", "content": answer},
            ],
            "tool_logs": [{"node": "generate", "sources": len(state["relevant_documents"])}],
        }

    def rewrite_query_node(state):
        new_query = deps.rewrite(
            state["question"],
            state["query"],
            state.get("queries_tried", []),
            state.get("messages", []),
        )
        new_query = (new_query or "").strip() or state["query"]
        return {
            "query": new_query,
            "tool_logs": [{"node": "rewrite", "old_query": state["query"], "new_query": new_query}],
        }

    def fallback_node(state):
        answer = fallback_answer(state.get("iteration", 0))
        return {
            "answer": answer,
            "fallback": True,
            "messages": [
                {"role": "user", "content": state["question"]},
                {"role": "assistant", "content": answer},
            ],
            "tool_logs": [{"node": "fallback", "attempts": state.get("iteration", 0)}],
        }

    def route_after_grading(state):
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


def run_turn(graph, question, thread_id="default", max_iterations=DEFAULT_MAX_ITERATIONS,
             recursion_limit=None):
    """Run one user turn and return the final state.

    LangGraph's own step limit is a second safety net behind max_iterations.
    If it is ever hit, the agent still answers with the graceful fallback.
    """
    if recursion_limit is None:
        recursion_limit = max_iterations * 3 + 6
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": recursion_limit}
    try:
        return graph.invoke(new_turn(question), config)
    except GraphRecursionError:
        state = new_turn(question)
        state["answer"] = fallback_answer(max_iterations)
        state["fallback"] = True
        return state