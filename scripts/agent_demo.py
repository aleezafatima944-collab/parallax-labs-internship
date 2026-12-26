"""Chat with the self-correcting RAG agent from the command line.

Examples:
    python scripts/agent_demo.py "Who was Auguste Rodin?" "What is his most famous work?"
    python scripts/agent_demo.py --thread alice          (type your own questions)

The conversation is saved in data/agent_memory.db. Running the script again
with the same --thread continues the same conversation.
"""

import argparse
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.crag_graph import build_graph, run_turn
from src.crag_nodes import build_dependencies

load_dotenv()

DB_PATH = "data/agent_memory.db"


def this_turn_logs(logs):
    """The log entries of the latest turn only (the log keeps growing across turns)."""
    starts = [
        i for i, log in enumerate(logs) if log["node"] == "retrieve" and log["iteration"] == 1
    ]
    if not starts:
        return []
    start = starts[-1]
    if start > 0 and logs[start - 1]["node"] == "contextualize":
        start -= 1
    return logs[start:]


def describe(log):
    node = log["node"]
    if node == "contextualize":
        return f'contextualize -> "{log["new_query"]}"'
    if node == "retrieve":
        return f"retrieve #{log['iteration']} ({log['documents']} chunks)"
    if node == "grade":
        return f"grade ({log['relevant']}/{log['checked']} relevant)"
    if node == "rewrite":
        return f'rewrite -> "{log["new_query"]}"'
    return node


def show(state, seconds) -> None:
    status = "FALLBACK (no conclusive answer)" if state.get("fallback") else "answered"
    print(f"\nAnswer: {state['answer']}\n")
    print(f"Status: {status} | attempts: {state['iteration']} | time: {seconds:.1f}s")
    print("Queries tried: " + " | ".join(state["queries_tried"]))
    steps = [describe(log) for log in this_turn_logs(state.get("tool_logs", []))]
    if steps:
        print("Path: " + " -> ".join(steps))
    print()


def ask(graph, question, thread) -> None:
    start = time.perf_counter()
    state = run_turn(graph, question, thread_id=thread)
    show(state, time.perf_counter() - start)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("questions", nargs="*", help="questions to ask, in order")
    parser.add_argument("--thread", default="demo", help="conversation name")
    parser.add_argument("--db", default=DB_PATH, help="where the conversation is saved")
    args = parser.parse_args()

    if not os.getenv("GROQ_API_KEY"):
        print("GROQ_API_KEY is missing. Add it to your .env file.")
        return

    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    with SqliteSaver.from_conn_string(args.db) as saver:
        graph = build_graph(build_dependencies(), checkpointer=saver)

        saved = graph.get_state({"configurable": {"thread_id": args.thread}})
        earlier = len(saved.values.get("messages", [])) if saved.values else 0
        if earlier:
            print(f"Continuing conversation '{args.thread}' ({earlier} earlier messages).")

        if args.questions:
            for question in args.questions:
                print(f"You: {question}")
                ask(graph, question, args.thread)
        else:
            print("Type a question, or press Enter on an empty line to quit.")
            while True:
                question = input("You: ").strip()
                if not question:
                    break
                ask(graph, question, args.thread)


if __name__ == "__main__":
    main()
