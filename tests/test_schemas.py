import json

import pytest

from src.schemas import ToolArgumentError, tool_definitions, validate_arguments


def test_three_tools_are_defined():
    definitions = tool_definitions()
    names = [d["function"]["name"] for d in definitions]
    assert names == ["search_documents", "calculator", "web_search"]
    assert all(d["type"] == "function" for d in definitions)


def test_schemas_are_strict_json_objects():
    for definition in tool_definitions():
        parameters = definition["function"]["parameters"]
        assert parameters["type"] == "object"
        assert parameters["additionalProperties"] is False
        assert parameters["required"]
        json.dumps(parameters)  # must be valid JSON


def test_valid_arguments_are_accepted_and_trimmed():
    args = validate_arguments("search_documents", '{"query": "  Who was Aristotle?  "}')
    assert args.query == "Who was Aristotle?"
    assert args.n_results == 3  # default


def test_calculator_arguments():
    assert validate_arguments("calculator", '{"expression": "2 + 2"}').expression == "2 + 2"


def test_number_out_of_range_is_rejected():
    with pytest.raises(ToolArgumentError, match="n_results"):
        validate_arguments("search_documents", '{"query": "Area 51", "n_results": 50}')


def test_missing_required_field_is_rejected():
    with pytest.raises(ToolArgumentError, match="query"):
        validate_arguments("web_search", "{}")


def test_unknown_extra_field_is_rejected():
    with pytest.raises(ToolArgumentError, match="Extra inputs"):
        validate_arguments("calculator", '{"expression": "1+1", "mode": "fast"}')


def test_broken_json_is_rejected():
    with pytest.raises(ToolArgumentError, match="not valid JSON"):
        validate_arguments("calculator", '{"expression": ')


def test_json_that_is_not_an_object_is_rejected():
    with pytest.raises(ToolArgumentError, match="JSON object"):
        validate_arguments("calculator", "[1, 2]")


def test_unknown_tool_lists_the_real_ones():
    with pytest.raises(ToolArgumentError, match="search_documents"):
        validate_arguments("delete_everything", "{}")
