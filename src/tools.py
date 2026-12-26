"""The three tools the LLM can call, and a ToolBox that runs them by name.

Every tool receives arguments that were already validated by src/schemas.py and
returns a short text for the model. Expected problems raise ToolExecutionError,
whose message is safe to show to the model so it can react to it.
"""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable
from typing import TYPE_CHECKING

import requests

from src.search import search

if TYPE_CHECKING:
    from chromadb.api.models.Collection import Collection
    from pydantic import BaseModel
    from sentence_transformers import SentenceTransformer

    from src.schemas import CalculatorArgs, SearchDocumentsArgs, WebSearchArgs
WEAK_MATCH_DISTANCE = 0.6  # best cosine distance above this means "weak match" (not tuned yet)
MAX_PASSAGE_CHARS = 500  # one passage in a tool answer
MAX_TOOL_OUTPUT_CHARS = 2500  # a whole tool answer (about 600 tokens)

WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = (
    "ParallaxLabsInternship/1.0 "
    "(https://github.com/aleezafatima944-collab/parallax-labs-internship)"
)
REQUEST_TIMEOUT_SECONDS = 10

MAX_EXPONENT = 100
MAX_RESULT_BITS = 4096


class ToolExecutionError(Exception):
    """A tool could not finish. The message is safe to show to the model."""


def truncate(text: str, limit: int) -> str:
    """Cut text to at most `limit` characters and mark the cut."""
    if len(text) <= limit:
        return text
    suffix = " [truncated]"
    return text[: limit - len(suffix)].rstrip() + suffix


# ---------------------------------------------------------------- document search
def search_documents(
    args: SearchDocumentsArgs,
    collection: Collection,
    model: SentenceTransformer,
) -> str:
    """Search the local ChromaDB collection and return compact passages."""
    hits = search(collection, model, args.query, n_results=args.n_results)
    if not hits:
        return "No results found in the local knowledge base."

    lines = []
    if hits[0]["distance"] > WEAK_MATCH_DISTANCE:
        lines.append(
            "Note: the best match is weak, so these passages may not answer "
            "the question. Consider web_search."
        )
    for number, hit in enumerate(hits, start=1):
        passage = truncate(hit["text"].replace("\n", " "), MAX_PASSAGE_CHARS)
        lines.append(f"[{number}] {hit['title']} (distance {hit['distance']:.2f}): {passage}")
    return truncate("\n".join(lines), MAX_TOOL_OUTPUT_CHARS)


# ---------------------------------------------------------------- calculator
_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _evaluate(node: ast.AST) -> int | float:
    """Evaluate a parsed expression. Only numbers and basic operators are allowed."""
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        if isinstance(node.value, bool):
            raise ToolExecutionError("Booleans are not allowed.")
        return node.value
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.UAdd):
            return +_evaluate(node.operand)
        if isinstance(node.op, ast.USub):
            return -_evaluate(node.operand)

    if isinstance(node, ast.BinOp):
        binary_fn = _BINARY_OPERATORS.get(type(node.op))
        if binary_fn is not None:
            left = _evaluate(node.left)
            right = _evaluate(node.right)
            if isinstance(node.op, ast.Pow):
                if abs(right) > MAX_EXPONENT:
                    raise ToolExecutionError(f"The exponent is too large (limit {MAX_EXPONENT}).")
                if (
                    isinstance(left, int)
                    and isinstance(right, int)
                    and right > 0
                    and left.bit_length() * right > MAX_RESULT_BITS
                ):
                    raise ToolExecutionError("The result would be too large.")
            return binary_fn(left, right)
    raise ToolExecutionError(
        "Only numbers with + - * / ** % and brackets are allowed. Use ** for powers."
    )


def _format_number(value: int | float) -> str:
    """Format a numeric result cleanly."""
    if isinstance(value, float):
        if value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        return f"{value:.10g}"
    return str(value)


def calculator(args: CalculatorArgs) -> str:
    """Safely evaluate a math expression (never uses eval)."""
    try:
        tree = ast.parse(args.expression, mode="eval")
    except (SyntaxError, ValueError):
        raise ToolExecutionError(
            "That is not a valid math expression. Example: (12 + 8) * 3 / 4."
        ) from None
    try:
        result = _evaluate(tree)
    except ZeroDivisionError:
        raise ToolExecutionError("Division by zero is not possible.") from None
    except OverflowError:
        raise ToolExecutionError("The result is too large to calculate.") from None
    if isinstance(result, complex) or (isinstance(result, float) and not math.isfinite(result)):
        raise ToolExecutionError("The result is not a real number.")
    return f"{args.expression} = {_format_number(result)}"


# ---------------------------------------------------------------- web fallback
def web_search(
    args: WebSearchArgs,
    http_get: Callable[..., requests.Response] = requests.get,
) -> str:
    """Look a topic up on Wikipedia online (fallback when local search fails)."""
    params = {
        "action": "query",
        "format": "json",
        "formatversion": 2,
        "generator": "search",
        "gsrsearch": args.query,
        "gsrlimit": args.max_results,
        "prop": "extracts",
        "exintro": 1,
        "explaintext": 1,
        "exchars": 400,
        "exlimit": "max",
    }
    try:
        response = http_get(
            WIKIPEDIA_API,
            params=params,
            headers={"User-Agent": USER_AGENT},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        data = response.json()
    except requests.Timeout:
        raise ToolExecutionError(
            "The web search timed out. Try again or answer without it."
        ) from None
    except (requests.RequestException, ValueError):
        raise ToolExecutionError("The web search is unavailable right now.") from None

    pages = data.get("query", {}).get("pages", [])
    if isinstance(pages, dict):
        pages = list(pages.values())
    pages = sorted(pages, key=lambda page: page.get("index", 0))
    if not pages:
        return "No results found online."

    lines = []
    for number, page in enumerate(pages[: args.max_results], start=1):
        extract = (page.get("extract") or "No summary available.").replace("\n", " ")
        lines.append(
            f"[{number}] {page.get('title', 'Untitled')}: {truncate(extract, MAX_PASSAGE_CHARS)}"
        )
    return truncate("\n".join(lines), MAX_TOOL_OUTPUT_CHARS)


# ---------------------------------------------------------------- the toolbox
class ToolBox:
    """Runs validated tool calls. The model and database load only when first needed."""

    def __init__(
        self,
        collection: Collection | None = None,
        model: SentenceTransformer | None = None,
        http_get: Callable[..., requests.Response] = requests.get,
    ) -> None:
        """Initialize the ToolBox."""
        self.collection = collection
        self.model = model
        self.http_get = http_get

    def _search_resources(self) -> tuple[Collection, SentenceTransformer]:
        """Lazy-load the ChromaDB collection and embedding model."""
        if self.collection is None:
            from src.vectorstore import get_collection

            self.collection = get_collection()
        if self.model is None:
            from src.embedding import load_model

            self.model = load_model()
        return self.collection, self.model

    def run(self, name: str, args: BaseModel) -> str:
        """Run one tool and return its text answer."""
        if name == "search_documents":
            from src.schemas import SearchDocumentsArgs

            assert isinstance(args, SearchDocumentsArgs)
            collection, model = self._search_resources()
            return search_documents(args, collection, model)
        if name == "calculator":
            from src.schemas import CalculatorArgs

            assert isinstance(args, CalculatorArgs)
            return calculator(args)
        if name == "web_search":
            from src.schemas import WebSearchArgs

            assert isinstance(args, WebSearchArgs)
            return web_search(args, self.http_get)
        raise ToolExecutionError(f"Unknown tool '{name}'.")
