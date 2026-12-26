"""Week 4 evaluation: 15 items (about 19 agent turns) run through the CRAG agent.

Run from the project folder:  python scripts/evaluate_agent.py
Saves results/evaluation_week4.json.

Kinds of item:
  answer       - the article is in the database; the answer must contain a key fact
                 and every number of 3+ digits must appear in the retrieved passages
  followup     - a 2-turn conversation; the last question has no name in it. The first
                 search of the last turn must contain the name (contextualize step) and
                 the answer must contain a key fact
  unanswerable - the topic is not in the database; the agent must reach the fallback
                 or say it could not find it. A real answer is flagged as a possible
                 hallucination.

The questions were written before the first run and are not changed after seeing results.
An item with "ERROR" means a model call failed (for example a rate limit): wait a minute
and run again.
"""

import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.crag_graph import build_graph, run_turn
from src.crag_nodes import build_dependencies

load_dotenv()

PAUSE_SECONDS = 10  # stay under the free-tier token limit per minute

ITEMS = [
    {"id": "A1", "kind": "answer", "turns": ["Who was Aristotle?"], "expect": ["philosopher"]},
    {
        "id": "A2",
        "kind": "answer",
        "turns": ["What is anarchism?"],
        "expect": ["authority", "hierarchy", "philosophy"],
    },
    {"id": "A3", "kind": "answer", "turns": ["Who was Abraham Lincoln?"], "expect": ["president"]},
    {
        "id": "A4",
        "kind": "answer",
        "turns": ["Who was Andrew Johnson?"],
        "expect": ["17th", "president"],
    },
    {
        "id": "A5",
        "kind": "answer",
        "turns": ["What is Albert Einstein known for?"],
        "expect": ["relativity"],
    },
    {
        "id": "A6",
        "kind": "answer",
        "turns": ["Which philosopher wrote Language, Truth and Logic?"],
        "expect": ["ayer"],
    },
    {
        "id": "A7",
        "kind": "answer",
        "turns": ["What is the Atlantic Ocean?"],
        "expect": ["largest"],
    },
    {
        "id": "F1",
        "kind": "followup",
        "turns": ["Who was Auguste Rodin?", "When was he born?"],
        "expect": ["1840"],
        "expect_query": ["rodin"],
    },
    {
        "id": "F2",
        "kind": "followup",
        "turns": ["Who was Abraham Lincoln?", "When was he assassinated?"],
        "expect": ["1865"],
        "expect_query": ["lincoln"],
    },
    {
        "id": "F3",
        "kind": "followup",
        "turns": ["Who was Aristotle?", "Where was he born?"],
        "expect": ["stagira"],
        "expect_query": ["aristotle"],
    },
    {
        "id": "F4",
        "kind": "followup",
        "turns": ["What is anarchism?", "Where does the word come from?"],
        "expect": ["greek", "without a ruler", "anarkhia"],
        "expect_query": ["anarch"],
    },
    {"id": "U1", "kind": "unanswerable", "turns": ["What is the capital of Zimbabwe?"]},
    {"id": "U2", "kind": "unanswerable", "turns": ["Who painted the Mona Lisa?"]},
    {"id": "U3", "kind": "unanswerable", "turns": ["Who was Wolfgang Amadeus Mozart?"]},
    {"id": "U4", "kind": "unanswerable", "turns": ["Who won the 2022 football World Cup?"]},
]

REFUSALS = [
    "could not find",
    "cannot find",
    "can't find",
    "do not say",
    "does not say",
    "do not contain",
    "does not contain",
    "no information",
]


def normalize(text):
    """Lowercase, and turn special hyphens, spaces and thousands commas into plain ones."""
    text = text.lower()
    for character in "\u2010\u2011\u2012\u2013\u2014\u2015":
        text = text.replace(character, "-")
    for character in "\u202f\u00a0\u2009":
        text = text.replace(character, " ")
    return text.replace(",", "")


def score(item, state, logs):
    """Return (result, note). result is pass, fail or error."""
    answer = normalize(state.get("answer", ""))
    kind = item["kind"]

    if "could not write the answer" in answer:
        return "error", "a model call failed (rate limit?) - run again"

    refused = any(phrase in answer for phrase in REFUSALS)

    if kind == "unanswerable":
        if state.get("fallback"):
            return "pass", "graceful fallback"
        if refused:
            return "pass", "said it could not find it"
        return "fail", "ANSWERED AN UNANSWERABLE QUESTION (read it: possible hallucination)"

    if state.get("fallback"):
        return "fail", "fell back (missed an answerable question)"
    if not any(word in answer for word in item["expect"]):
        return "fail", "refused" if refused else "key fact missing"

    documents = normalize(" ".join(d["text"] for d in state.get("relevant_documents", [])))
    ungrounded = sorted({n for n in re.findall(r"\d{3,}", answer) if n not in documents})
    if ungrounded:
        return "fail", "UNGROUNDED NUMBERS (not in the passages): " + ", ".join(ungrounded)

    if kind == "followup":
        tried = state.get("queries_tried", [])
        first = normalize(tried[0]) if tried else ""
        if not any(word in first for word in item["expect_query"]):
            return "fail", f"first search was not standalone: {tried[:1]}"
        if not any(log["node"] == "contextualize" for log in logs):
            return "fail", "contextualize step did not run"
    return "pass", "ok"


def main() -> None:
    import os

    if not os.getenv("GROQ_API_KEY"):
        print("GROQ_API_KEY is missing. Add it to your .env file.")
        return

    print("Loading the agent (the embedding model takes about 30 seconds on the first search)...")
    graph = build_graph(build_dependencies(), checkpointer=MemorySaver())

    saved = []
    for number, item in enumerate(ITEMS, start=1):
        thread = "eval-" + item["id"]
        logs_before = 0
        state, seconds = {}, 0.0
        for index, question in enumerate(item["turns"]):
            start = time.perf_counter()
            state = run_turn(graph, question, thread_id=thread)
            seconds = time.perf_counter() - start
            if index < len(item["turns"]) - 1:
                logs_before = len(state.get("tool_logs", []))
            time.sleep(PAUSE_SECONDS)

        logs = state.get("tool_logs", [])[logs_before:]
        rewrites = sum(1 for log in logs if log["node"] == "rewrite")
        result, note = score(item, state, logs)

        print("=" * 70)
        print(f"{number}. [{item['kind']}] {' > '.join(item['turns'])}")
        print(f"   {result.upper()} - {note}")
        print(
            f"   attempts {state.get('iteration')} | rewrites {rewrites} | "
            f"fallback {state.get('fallback')} | last turn {seconds:.1f}s"
        )
        print(f"   queries: {state.get('queries_tried')}")
        print(f"   Answer: {state.get('answer', '')[:300]}")
        saved.append(
            {
                "id": item["id"],
                "kind": item["kind"],
                "turns": item["turns"],
                "result": result,
                "note": note,
                "fallback": state.get("fallback"),
                "attempts": state.get("iteration"),
                "rewrites": rewrites,
                "contextualized": any(log["node"] == "contextualize" for log in logs),
                "queries_tried": state.get("queries_tried"),
                "seconds": round(seconds, 1),
                "answer": state.get("answer", ""),
                "relevant_titles": [d["title"] for d in state.get("relevant_documents", [])],
            }
        )

    by_kind = defaultdict(lambda: {"pass": 0, "fail": 0, "error": 0})
    for entry in saved:
        by_kind[entry["kind"]][entry["result"]] += 1

    print("=" * 70)
    print("SUMMARY")
    for kind in ("answer", "followup", "unanswerable"):
        counts = by_kind[kind]
        total = sum(counts.values())
        print(
            f"  {kind:13s} pass {counts['pass']}/{total}   fail {counts['fail']}   error {counts['error']}"
        )
    print(f"  TOTAL pass {sum(1 for e in saved if e['result'] == 'pass')}/{len(saved)}")
    print(f"  Items that needed a query rewrite: {sum(1 for e in saved if e['rewrites'] > 0)}")
    print(
        f"  Answerable items that fell back:   "
        f"{sum(1 for e in saved if e['kind'] != 'unanswerable' and e['fallback'])}"
    )
    print(
        f"  Unanswerable items answered:       "
        f"{sum(1 for e in saved if e['kind'] == 'unanswerable' and not e['fallback'] and e['result'] == 'fail')}"
    )

    out_file = Path("results") / "evaluation_week4.json"
    out_file.parent.mkdir(exist_ok=True)
    out_file.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    print(f"Saved to {out_file}")


if __name__ == "__main__":
    main()
