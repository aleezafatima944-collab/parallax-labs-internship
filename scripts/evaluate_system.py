"""Week 5 evaluation: runs 30 test cases through the agent and writes a report.

Run from the project folder:
    python scripts/evaluate_system.py                 (all 30 cases, with the LLM judge)
    python scripts/evaluate_system.py --no-judge      (skip the judge: fewer API calls)
    python scripts/evaluate_system.py --check-titles  (only check that the expected articles exist)
    python scripts/evaluate_system.py --only S1 C2    (run only some cases)

Saves results/evaluation_week5.json and results/evaluation_report_week5.md.
The cases and the scoring rules are in src/evaluation.py.
"""

import argparse
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation import (
    CASES,
    capture_relevant,
    missing_titles,
    render_report,
    run_evaluation,
    summarize,
)

load_dotenv()

RESULTS_JSON = Path("results") / "evaluation_week5.json"
REPORT_MD = Path("results") / "evaluation_report_week5.md"


def check_titles(collection, cases):
    """Print the expected articles that are not in the database. Returns the ids of affected cases."""
    wanted = {title for case in cases for title in case["expect_titles"]}
    try:
        missing = missing_titles(collection, wanted)
    except Exception as error:  # for example a different metadata name
        print(f"Could not check the expected titles ({type(error).__name__}). Continuing.")
        return []
    if not missing:
        print(f"All {len(wanted)} expected articles are in the database.")
        return []
    print("These expected articles are NOT in the database: " + ", ".join(missing))
    affected = [c["id"] for c in cases if set(c["expect_titles"]) & set(missing)]
    print("These cases will probably fail or score a low precision: " + ", ".join(affected))
    return affected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-judge", action="store_true", help="skip the LLM judge")
    parser.add_argument(
        "--pause",
        type=float,
        default=30.0,
        help="seconds to wait between questions (the free tier limits tokens per minute)",
    )
    parser.add_argument("--only", nargs="+", help="run only these case ids, for example S1 C2")
    parser.add_argument(
        "--check-titles", action="store_true", help="only check the expected articles"
    )
    args = parser.parse_args()

    if not os.getenv("GROQ_API_KEY"):
        print("GROQ_API_KEY is missing. Add it to your .env file.")
        return

    from langgraph.checkpoint.memory import MemorySaver

    from src.crag_graph import build_graph
    from src.crag_nodes import LLM, build_dependencies
    from src.vectorstore import get_collection

    cases = [c for c in CASES if not args.only or c["id"] in args.only]
    if not cases:
        print("No case matches --only.")
        return

    collection = get_collection()
    check_titles(collection, cases)
    if args.check_titles:
        return

    llm = LLM()
    deps = build_dependencies(llm=llm, collection=collection, streaming=True)
    box = capture_relevant(deps)

    # Count the seconds the LLM helper spends waiting for the API rate limit, so the report can
    # show them separately from the real speed of the service.
    box["waited_s"] = 0.0
    real_sleep = llm.sleep

    def counted_sleep(seconds) -> None:
        box["waited_s"] += seconds
        real_sleep(seconds)

    llm.sleep = counted_sleep
    graph = build_graph(deps, checkpointer=MemorySaver())

    print("Warming up (loading the embedding model, about 30 seconds)...")
    started = time.perf_counter()
    deps.retrieve("warm up")
    cold_start_ms = (time.perf_counter() - started) * 1000

    print(f"Running {len(cases)} cases (pause {args.pause:.0f} s between questions)...")
    results = run_evaluation(
        graph, box, cases, judge_llm=None if args.no_judge else llm, pause=args.pause
    )

    metrics = summarize(results)
    meta = {
        "date": date.today().isoformat(),
        "model": llm.model,
        "judge": not args.no_judge,
        "cold_start_ms": cold_start_ms,
    }
    report = render_report(metrics, results, meta)

    RESULTS_JSON.parent.mkdir(exist_ok=True)
    RESULTS_JSON.write_text(
        json.dumps(
            {"meta": meta, "metrics": metrics, "cases": results}, indent=2, ensure_ascii=False
        ),
        encoding="utf-8",
    )
    REPORT_MD.write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Saved to {RESULTS_JSON} and {REPORT_MD}")


if __name__ == "__main__":
    main()
