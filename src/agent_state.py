
import operator
from typing import Annotated, TypedDict


class AgentState(TypedDict, total=False):
  
    messages: Annotated[list, operator.add]    # conversation history: {"role", "content"} (adds up)
    tool_logs: Annotated[list, operator.add]   # one record per node run (adds up)
    question: str                              # the user's latest question
    query: str                                 # the search query in use (may be rewritten)
    queries_tried: list                        # every query tried in this turn
    documents: list                            # chunks returned by the latest retrieval
    relevant_documents: list                   # chunks that passed grading
    iteration: int                             # retrieval attempts made in this turn
    answer: str                                # the final answer for this turn
    fallback: bool                             # True when the agent gave up gracefully


def new_turn(question):
    """The input for one user turn. Resets the per-turn fields and keeps the history."""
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