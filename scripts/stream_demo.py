"""Watch the agent work live: status messages first, then the answer token by token.

Examples:
    python scripts/stream_demo.py "Who was Auguste Rodin?"
    python scripts/stream_demo.py --thread rodin "Who was Auguste Rodin?" "When was he born?"

The conversation is saved in data/agent_memory.db, like in Week 4.
"""

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agent_service import stream_events

load_dotenv()

DB_PATH = "data/agent_memory.db"


def show(events) -> None:
    """Print events as they arrive."""
    printing_answer = False
    for event in events:
        kind = event["type"]
        seconds = event["t_ms"] / 1000
        if kind == "status":
            if printing_answer:
                print()
                printing_answer = False
            print(f"  [{seconds:5.1f}s] {event['message']}")
        elif kind == "token":
            if not printing_answer:
                print(f"  [{seconds:5.1f}s] Answer: ", end="")
                printing_answer = True
            print(event["text"], end="", flush=True)
        elif kind in ("blocked", "error"):
            print(f"  [{seconds:5.1f}s] {kind.upper()}: {event['message']}")
        elif kind == "done":
            if printing_answer:
                print()
            first = event["first_token_ms"]
            first_text = f"{first / 1000:.1f}s" if first is not None else "n/a"
            print(
                f"  Done: {event['status']} | attempts {event['attempts']} | "
                f"first token {first_text} | total {event['total_ms'] / 1000:.1f}s"
            )
            if event["sources"]:
                print("  Sources: " + ", ".join(event["sources"]))
            if event["timings_ms"]:
                print(
                    "  Time per step (ms): "
                    + ", ".join(f"{node} {ms:.0f}" for node, ms in event["timings_ms"].items())
                )
            print()


def main() -> None:
    from langgraph.checkpoint.sqlite import SqliteSaver

    from src.crag_graph import build_graph
    from src.crag_nodes import build_dependencies

    parser = argparse.ArgumentParser()
    parser.add_argument("questions", nargs="+", help="questions to ask, in order")
    parser.add_argument("--thread", default="stream-demo", help="conversation name")
    parser.add_argument("--db", default=DB_PATH, help="where the conversation is saved")
    args = parser.parse_args()

    if not os.getenv("GROQ_API_KEY"):
        print("GROQ_API_KEY is missing. Add it to your .env file.")
        return

    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    with SqliteSaver.from_conn_string(args.db) as saver:
        graph = build_graph(build_dependencies(streaming=True), checkpointer=saver)
        for question in args.questions:
            print(f"You: {question}")
            show(stream_events(graph, question, thread_id=args.thread))


if __name__ == "__main__":
    main()
