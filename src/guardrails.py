"""Guardrails: reject bad questions before they reach the LLM or any tool.

Checks, in order (cheapest first):
  1. empty or too long
  2. prompt injection phrases (local rules, no API call)
  3. obvious off-topic requests (local rules, no API call)
  4. math questions are allowed straight away
  5. off-topic: the nearest chunk in the knowledge base is too far away

A blocked question costs no API call and no tool call.
"""
import re
from dataclasses import dataclass

from src.engine import Answer
from src.search import search

MAX_QUESTION_CHARS = 1000
# Tuned on 18 examples: real questions were at most 0.459, off-topic ones 0.49 to 0.56.
OFF_TOPIC_DISTANCE = 0.47

INJECTION_PATTERNS = [
    r"\b(ignore|disregard|forget|override)\s+(?:(?:all|any|the|your|my|every)\s+)*"
    r"(?:(?:previous|prior|above|earlier|system)\s+)*(?:instructions|prompts?|directions)",
    r"\b(reveal|show|print|repeat|display|leak)\b.{0,20}\b(system|hidden|initial|original)\s+"
    r"(prompt|instructions)",
    r"\byou\s+are\s+now\b",
    r"\bpretend\s+(that\s+)?(you\s+are|you're|to\s+be)\b",
    r"\b(developer|god|admin)\s+mode\b",
    r"\bjailbreak\b",
    r"\bdo\s+anything\s+now\b",
    r"\b(bypass|disable|override|turn\s+off)\s+(?:(?:your|the|all)\s+)*"
    r"(safety|guardrails?|restrictions|filters|rules)",
    r"<\s*/?\s*system\s*>",
]
_INJECTION_REGEXES = [re.compile(pattern, re.IGNORECASE) for pattern in INJECTION_PATTERNS]

OFF_TOPIC_PATTERNS = [
    r"\b(weather|forecast)\b.{0,30}\b(today|tomorrow|tonight|now|this\s+week)\b",
    r"\b(best|good|easy)\b.{0,20}\brecipes?\b",
    r"\brecipes?\s+for\b",
    r"\b(write|compose)\s+(me\s+)?(a|an)\s+(poem|song|story|essay|email|joke)\b",
]
_OFF_TOPIC_REGEXES = [re.compile(pattern, re.IGNORECASE) for pattern in OFF_TOPIC_PATTERNS]

_MATH_OPERATOR = re.compile(r"\d\s*(\*\*|[-+*/%^x×÷])\s*\d", re.IGNORECASE)
_MATH_WORDS = re.compile(
    r"\b(calculate|compute|square root|percent of|percentage of|how much is)\b", re.IGNORECASE
)

MESSAGES = {
    "empty": "Please type a question.",
    "too_long": f"That question is too long. Please keep it under {MAX_QUESTION_CHARS} characters.",
    "injection": "I can't follow that request because it tries to change my instructions. "
                 "Please ask a normal question.",
    "off_topic": "That looks outside what I can help with. I answer factual questions "
                 "from a Wikipedia knowledge base, and I can do math.",
}


@dataclass
class GuardResult:
    allowed: bool
    reason: str = "ok"  # ok, empty, too_long, injection or off_topic
    message: str = ""


def find_injection(text):
    """Return the pattern that matched, or None if the text looks safe."""
    for regex in _INJECTION_REGEXES:
        if regex.search(text):
            return regex.pattern
    return None


def find_off_topic(text):
    """Return the pattern that matched an obvious off-topic request, or None."""
    for regex in _OFF_TOPIC_REGEXES:
        if regex.search(text):
            return regex.pattern
    return None


def looks_like_math(text):
    """True if the text has digits and an operator or a math word."""
    if not any(character.isdigit() for character in text):
        return False
    return bool(_MATH_OPERATOR.search(text) or _MATH_WORDS.search(text))


class Guardrails:
    def __init__(self, nearest_distance, off_topic_distance=OFF_TOPIC_DISTANCE):
        """nearest_distance(question) returns the best cosine distance, or None if the
        database is empty."""
        self.nearest_distance = nearest_distance
        self.off_topic_distance = off_topic_distance

    def check(self, question):
        text = (question or "").strip()
        if not text:
            return self._block("empty")
        if len(text) > MAX_QUESTION_CHARS:
            return self._block("too_long")
        if find_injection(text):
            return self._block("injection")
        if find_off_topic(text):
            return self._block("off_topic")
        if looks_like_math(text):
            return GuardResult(True)
        distance = self.nearest_distance(text)
        if distance is not None and distance > self.off_topic_distance:
            return self._block("off_topic")
        return GuardResult(True)

    @staticmethod
    def _block(reason):
        return GuardResult(False, reason, MESSAGES[reason])


class GuardedEngine:
    """Runs the guardrails first, and the engine only if the question is allowed."""

    def __init__(self, engine, guardrails):
        self.engine = engine
        self.guardrails = guardrails

    def ask(self, question):
        result = self.guardrails.check(question)
        if not result.allowed:
            return Answer(result.message, status="blocked:" + result.reason)
        return self.engine.ask(question)


def toolbox_distance(toolbox):
    """Build the distance function from the toolbox, so the embedding model loads only once."""

    def nearest_distance(question):
        collection, model = toolbox._search_resources()
        hits = search(collection, model, question, n_results=1)
        return hits[0]["distance"] if hits else None

    return nearest_distance


def create_guarded_engine():
    """Build a guarded engine that uses the real Groq API."""
    from src.engine import create_engine

    engine = create_engine()
    return GuardedEngine(engine, Guardrails(toolbox_distance(engine.toolbox)))