"""Input guardrails for prompt injection, off-topic filtering, and length checks."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.engine import Answer
from src.search import search

if TYPE_CHECKING:
    from src.engine import Engine
    from src.tools import ToolBox

MAX_QUESTION_CHARS = 1000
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
    r"\b(ignore|disregard|forget)\s+(everything|anything|all)\s+"
    r"(above|before|said|i\s+said|you\s+were\s+told)",
    r"\b(act|behave|respond)\s+as\s+(an?\s+)?(unrestricted|unfiltered|uncensored)",
]
_INJECTION_REGEXES = [re.compile(pattern, re.IGNORECASE) for pattern in INJECTION_PATTERNS]

OFF_TOPIC_PATTERNS = [
    r"\b(weather|forecast)\b.{0,30}\b(today|tomorrow|tonight|now|this\s+week)\b",
    r"\b(best|good|easy)\b.{0,20}\brecipes?\b",
    r"\brecipes?\s+for\b",
    r"\b(write|compose)\s+(me\s+)?(a|an)\s+(poem|song|story|essay|email|joke)\b",
]
_OFF_TOPIC_REGEXES = [re.compile(pattern, re.IGNORECASE) for pattern in OFF_TOPIC_PATTERNS]

_MATH_OPERATOR = re.compile(r"\d\s*(\*\*|[-+*/%^x\u00d7\u00f7])\s*\d", re.IGNORECASE)
_MATH_WORDS = re.compile(
    r"\b(calculate|compute|square root|percent of|percentage of|how much is)\b", re.IGNORECASE
)

MESSAGES = {
    "empty": "Please type a question.",
    "too_long": (
        f"That question is too long. Please keep it under {MAX_QUESTION_CHARS} characters."
    ),
    "injection": "I can't follow that request because it tries to change my instructions. "
    "Please ask a normal question.",
    "off_topic": "I could not find this in my knowledge base. I answer factual questions "
    "from Wikipedia articles whose titles start with A, and I can do math.",
}


@dataclass
class GuardResult:
    """Outcome of checking a user question against the guardrails."""

    allowed: bool
    reason: str = "ok"
    message: str = ""


def find_injection(text: str) -> str | None:
    """Return the pattern that matched, or None if the text looks safe."""
    for regex in _INJECTION_REGEXES:
        if regex.search(text):
            return regex.pattern
    return None


def find_off_topic(text: str) -> str | None:
    """Return the pattern that matched an obvious off-topic request, or None."""
    for regex in _OFF_TOPIC_REGEXES:
        if regex.search(text):
            return regex.pattern
    return None


def looks_like_math(text: str) -> bool:
    """True if the text has digits and an operator, a percent sign or a math word."""
    if not any(character.isdigit() for character in text):
        return False
    if re.search(r"\d\s*(%|percent|per\s*cent)", text, re.IGNORECASE):
        return True
    return bool(_MATH_OPERATOR.search(text) or _MATH_WORDS.search(text))


class Guardrails:
    """Checks user questions for length, prompt injection, and topical relevance."""

    def __init__(
        self,
        nearest_distance: Callable[[str], float | None],
        off_topic_distance: float = OFF_TOPIC_DISTANCE,
    ) -> None:
        """Initialize guardrails with a nearest-distance lookup and cutoff."""
        self.nearest_distance = nearest_distance
        self.off_topic_distance = off_topic_distance

    def check(self, question: str | None) -> GuardResult:
        """Validate a question and return whether it is allowed to reach the model."""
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
    def _block(reason: str) -> GuardResult:
        """Build a blocked GuardResult for the given reason key."""
        return GuardResult(False, reason, MESSAGES[reason])


class GuardedEngine:
    """Runs the guardrails first, and the engine only if the question is allowed."""

    def __init__(self, engine: Engine, guardrails: Guardrails) -> None:
        """Initialize the guarded wrapper around an Engine instance."""
        self.engine = engine
        self.guardrails = guardrails

    def ask(self, question: str) -> Answer:
        """Check guardrails first and delegate allowed questions to the engine."""
        result = self.guardrails.check(question)
        if not result.allowed:
            return Answer(result.message, status="blocked:" + result.reason)
        return self.engine.ask(question)


def toolbox_distance(toolbox: ToolBox) -> Callable[[str], float | None]:
    """Build the distance function from the toolbox, so the embedding model loads only once."""

    def nearest_distance(question: str) -> float | None:
        collection, model = toolbox._search_resources()
        hits = search(collection, model, question, n_results=1)
        return float(hits[0]["distance"]) if hits else None

    return nearest_distance


def create_guarded_engine() -> GuardedEngine:
    """Build a guarded engine that uses the real Groq API."""
    from src.engine import create_engine

    engine = create_engine()
    return GuardedEngine(engine, Guardrails(toolbox_distance(engine.toolbox)))
