"""Interactive CLI walk-through for the self-correcting CRAG agent.

Supports two modes:
1. Live mode (default): Runs a short 2-turn interactive demo against the real
   CRAG graph, prints step-by-step node transitions, and saves the transcript.
2. Replay mode (--replay): Replays a previously saved transcript without making
   any Groq API calls.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_TRANSCRIPT = Path("results/cli_walkthrough_transcript.json")
SAMPLE_TURNS = [
    "What is Aardvark?",
    "Where does it live?",
]


def print_banner(mode: str) -> None:
    """Print a clean header banner for the CLI walk-through."""
    print("=" * 68)
    print("  PARALLAX LABS INTERNSHIP — CRAG AGENT INTERACTIVE WALK-THROUGH")
    print(f"  Mode: {mode}")
    print("=" * 68)


def run_replay(transcript_path: Path) -> None:
    """Replay a saved multi-turn session from disk with zero API calls."""
    if not transcript_path.exists():
        print(f"Transcript not found at {transcript_path}.")
        print("Run `python scripts/cli_walkthrough.py` once in live mode first.")
        return

    payload = json.loads(transcript_path.read_text(encoding="utf-8"))
    print_banner("REPLAY (Offline — 0 Groq API requests)")
    print(f"Recorded at : {payload.get('recorded_at', 'unknown')}")
    print(f"Thread ID   : {payload.get('thread_id', 'unknown')}\n")

    for idx, turn in enumerate(payload.get("turns", []), start=1):
        print(f"--- Turn {idx} ---")
        print(f"User > {turn['question']}")
        time.sleep(0.4)

        for step in turn.get("steps", []):
            print(f"  [node] {step}")
            time.sleep(0.25)

        print(f"\nAgent > {turn['answer']}")
        print(f"(Latency: {turn['latency_s']:.2f}s | Fallback: {turn['fallback']})\n")


def run_live(transcript_path: Path, interactive: bool) -> None:
    """Execute a live 2-turn session and save the transcript for offline replay."""
    from dotenv import load_dotenv
    from langgraph.checkpoint.sqlite import SqliteSaver

    from src.crag_graph import build_graph, run_turn
    from src.crag_nodes import build_dependencies

    load_dotenv()
    print_banner("LIVE (Uses minimal Groq API requests)")
    db_path = Path("data/agent_memory.db")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    thread_id = f"walkthrough-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}"

    questions = list(SAMPLE_TURNS)
    if interactive:
        first = input(f"Turn 1 question [Enter for '{SAMPLE_TURNS[0]}']: ").strip()
        second = input(f"Turn 2 follow-up [Enter for '{SAMPLE_TURNS[1]}']: ").strip()
        if first:
            questions[0] = first
        if second:
            questions[1] = second

    recorded_turns: list[dict[str, Any]] = []

    with SqliteSaver.from_conn_string(str(db_path)) as checkpointer:
        deps = build_dependencies()
        graph = build_graph(deps, checkpointer=checkpointer)

        for idx, question in enumerate(questions, start=1):
            print(f"\n--- Turn {idx} ---")
            print(f"User > {question}")
            t0 = time.perf_counter()

            state = run_turn(graph, question, thread_id=thread_id)
            elapsed = time.perf_counter() - t0

            steps = [
                f"{log.get('node', 'step')}: {log.get('detail', log)}"
                for log in state.get("tool_logs", [])
                if isinstance(log, dict)
            ]
            for step in steps:
                print(f"  [node] {step}")

            final_answer = str(state.get("answer", ""))
            fallback = bool(state.get("fallback", False))

            print(f"\nAgent > {final_answer}")
            print(f"(Latency: {elapsed:.2f}s | Fallback: {fallback})")

            recorded_turns.append(
                {
                    "question": question,
                    "steps": steps,
                    "answer": final_answer,
                    "latency_s": round(elapsed, 2),
                    "fallback": fallback,
                }
            )

    transcript_path.parent.mkdir(parents=True, exist_ok=True)
    transcript = {
        "recorded_at": datetime.now(UTC).isoformat(),
        "thread_id": thread_id,
        "turns": recorded_turns,
    }
    transcript_path.write_text(json.dumps(transcript, indent=2), encoding="utf-8")
    print(f"\nSaved transcript to {transcript_path} (can now run with --replay).")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="CRAG Agent CLI Walk-Through")
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Replay the saved transcript without calling the Groq API.",
    )
    parser.add_argument(
        "--no-prompt",
        action="store_true",
        help="Use default sample questions without waiting for keyboard input.",
    )
    parser.add_argument(
        "--transcript",
        type=Path,
        default=DEFAULT_TRANSCRIPT,
        help="Path to save or load the session transcript JSON.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for the CLI walk-through."""
    args = parse_args()
    if args.replay:
        run_replay(args.transcript)
    else:
        run_live(args.transcript, interactive=not args.no_prompt)


if __name__ == "__main__":
    main()
