"""Pydantic schemas for the three tools the LLM can call.

Each schema is strict about what it accepts: unknown fields are rejected and
every value has a length or range limit. The same classes are used to build
the JSON schemas sent to the model and to validate the arguments it sends back.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class SearchDocumentsArgs(BaseModel):
    """Arguments for searching the local document database."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(
        min_length=3,
        max_length=300,
        description="The question or topic to look up, in plain English.",
    )
    n_results: int = Field(
        default=3,
        ge=1,
        le=5,
        description="How many passages to return (1 to 5).",
    )


class CalculatorArgs(BaseModel):
    """Arguments for the calculator."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    expression: str = Field(
        min_length=1,
        max_length=200,
        description=(
            "A math expression such as (12 + 8) * 3 / 4. Allowed: + - * / ** % and brackets."
        ),
    )


class WebSearchArgs(BaseModel):
    """Arguments for the online fallback search."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(
        min_length=3,
        max_length=200,
        description="The topic to look up online.",
    )
    max_results: int = Field(
        default=3,
        ge=1,
        le=5,
        description="How many results to return (1 to 5).",
    )


TOOL_SPECS: dict[str, tuple[type[BaseModel], str]] = {
    "search_documents": (
        SearchDocumentsArgs,
        "Search the local knowledge base of Wikipedia articles (titles starting with A) "
        "for passages that answer a factual question. Returns the best passages with article "
        "titles.",
    ),
    "calculator": (
        CalculatorArgs,
        "Evaluate a math expression exactly. Use it for any arithmetic instead of calculating "
        "yourself.",
    ),
    "web_search": (
        WebSearchArgs,
        "Fallback: look a topic up on Wikipedia online. Use it only when search_documents "
        "found nothing relevant.",
    ),
}


class ToolArgumentError(ValueError):
    """The model sent an unknown tool or arguments that are not valid."""


def _clean(schema: dict[str, Any]) -> dict[str, Any]:
    """Drop 'title' entries from a JSON schema, because they only waste tokens."""
    cleaned = dict(schema)
    cleaned.pop("title", None)
    if "properties" in cleaned:
        cleaned["properties"] = {
            name: _clean(prop) for name, prop in cleaned["properties"].items()
        }
    return cleaned


def tool_definitions() -> list[dict[str, Any]]:
    """Return the tool list in the format the chat API expects.

    Returns:
        List of OpenAI/Groq-compatible tool definition dictionaries.
    """
    definitions: list[dict[str, Any]] = []
    for name, (model, description) in TOOL_SPECS.items():
        schema = _clean(model.model_json_schema())
        schema.pop("description", None)
        definitions.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": schema,
                },
            }
        )
    return definitions


def validate_arguments(name: str, raw_arguments: str | None) -> BaseModel:
    """Check a tool call from the model and return the validated arguments object.

    Args:
        name: Tool name requested by the model.
        raw_arguments: JSON string of arguments sent by the model.

    Returns:
        Validated Pydantic argument model instance.

    Raises:
        ToolArgumentError: If the tool name is unknown or arguments fail validation.
    """
    if name not in TOOL_SPECS:
        available = ", ".join(TOOL_SPECS)
        raise ToolArgumentError(f"Unknown tool '{name}'. Available tools: {available}.")

    try:
        data = json.loads(raw_arguments) if raw_arguments else {}
    except json.JSONDecodeError as error:
        raise ToolArgumentError(
            f"Arguments for '{name}' are not valid JSON: {error.msg}."
        ) from error
    if not isinstance(data, dict):
        raise ToolArgumentError(f"Arguments for '{name}' must be a JSON object.")

    model = TOOL_SPECS[name][0]
    try:
        return model.model_validate(data)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in item['loc']) or 'arguments'}: {item['msg']}"
            for item in error.errors()
        )
        raise ToolArgumentError(f"Invalid arguments for '{name}': {problems}.") from error
