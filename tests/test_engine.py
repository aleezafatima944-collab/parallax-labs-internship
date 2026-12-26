import copy
from types import SimpleNamespace

import httpx
import pytest
from groq import (
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    RateLimitError,
)

from src import engine as engine_module
from src.engine import Engine
from src.tools import ToolBox


# ---------------------------------------------------------------- helpers
class FakeClient:
    """Plays back a script: each item is a response, or an exception to raise."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def reply(content="Done.", tool_calls=None, finish="stop", tokens=100):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish)],
        usage=SimpleNamespace(total_tokens=tokens),
    )


def tool_call(name, arguments, call_id="call_1"):
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def tool_reply(name, arguments, **kwargs):
    return reply(content=None, tool_calls=[tool_call(name, arguments)], **kwargs)


def http_request():
    return httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def status_error(error_class, code, headers=None, message="error"):
    response = httpx.Response(code, headers=headers or {}, request=http_request())
    return error_class(message, response=response, body=None)


def make_engine(script, **kwargs):
    client = FakeClient(script)
    sleeps = []
    engine = Engine(client, ToolBox(), "test-model", sleep=sleeps.append, **kwargs)
    return engine, client, sleeps


# ---------------------------------------------------------------- normal flow
def test_answer_without_tools():
    engine, client, _ = make_engine([reply("Hello there.")])
    answer = engine.ask("Hi")
    assert answer.status == "ok"
    assert answer.text == "Hello there."
    assert answer.tool_calls == []
    assert answer.total_tokens == 100
    assert len(client.calls) == 1


def test_tool_call_then_answer():
    engine, client, _ = make_engine(
        [
            tool_reply("calculator", '{"expression": "(12 + 8) * 3 / 4"}'),
            reply("The result is 15."),
        ]
    )
    answer = engine.ask("What is (12 + 8) * 3 / 4?")
    assert answer.status == "ok"
    assert answer.text == "The result is 15."
    assert answer.rounds == 2
    assert answer.tool_calls[0]["ok"] is True
    assert answer.tool_calls[0]["result"] == "(12 + 8) * 3 / 4 = 15"
    # the tool result was sent back to the model with the matching call id
    last = client.calls[1]["messages"][-1]
    assert last["role"] == "tool"
    assert last["tool_call_id"] == "call_1"
    assert last["name"] == "calculator"
    assert last["content"] == "(12 + 8) * 3 / 4 = 15"


def test_empty_question_is_rejected():
    engine, client, _ = make_engine([])
    with pytest.raises(ValueError):
        engine.ask("   ")
    assert client.calls == []


# ---------------------------------------------------------------- bad tool calls
def test_malformed_arguments_go_back_to_the_model():
    engine, client, _ = make_engine(
        [
            tool_reply("calculator", '{"expression": '),
            tool_reply("calculator", '{"expression": "2 + 2"}'),
            reply("It is 4."),
        ]
    )
    answer = engine.ask("What is 2 + 2?")
    assert answer.status == "ok"
    assert answer.tool_calls[0]["ok"] is False
    assert "not valid JSON" in answer.tool_calls[0]["result"]
    assert answer.tool_calls[1]["ok"] is True
    error_message = client.calls[1]["messages"][-1]
    assert error_message["content"].startswith("Error:")


def test_unknown_tool_goes_back_to_the_model():
    engine, _, _ = make_engine(
        [
            tool_reply("delete_everything", "{}"),
            reply("Sorry."),
        ]
    )
    answer = engine.ask("Do something")
    assert answer.tool_calls[0]["ok"] is False
    assert "Unknown tool" in answer.tool_calls[0]["result"]


def test_tool_execution_error_goes_back_to_the_model():
    engine, _, _ = make_engine(
        [
            tool_reply("calculator", '{"expression": "1 / 0"}'),
            reply("Division by zero is not possible."),
        ]
    )
    answer = engine.ask("What is 1 / 0?")
    assert answer.tool_calls[0]["ok"] is False
    assert "Division by zero" in answer.tool_calls[0]["result"]
    assert answer.status == "ok"


def test_tool_use_failed_asks_the_model_to_try_again():
    engine, client, _ = make_engine(
        [
            status_error(BadRequestError, 400, message="tool_use_failed: bad call"),
            reply("Fixed."),
        ]
    )
    answer = engine.ask("Hi")
    assert answer.status == "ok"
    assert len(client.calls) == 2
    assert client.calls[1]["messages"][-1]["role"] == "user"
    assert "malformed" in client.calls[1]["messages"][-1]["content"]


# ---------------------------------------------------------------- API errors
def test_timeout_is_retried():
    engine, client, sleeps = make_engine(
        [
            APITimeoutError(request=http_request()),
            reply("Back again."),
        ]
    )
    answer = engine.ask("Hi")
    assert answer.status == "ok"
    assert len(client.calls) == 2
    assert sleeps == [2]


def test_rate_limit_respects_retry_after():
    engine, _, sleeps = make_engine(
        [
            status_error(RateLimitError, 429, headers={"retry-after": "3"}),
            reply("Ok."),
        ]
    )
    assert engine.ask("Hi").status == "ok"
    assert sleeps == [3.0]


def test_rate_limit_gives_up_after_all_attempts():
    errors = [status_error(RateLimitError, 429) for _ in range(engine_module.MAX_ATTEMPTS)]
    engine, client, sleeps = make_engine(errors)
    answer = engine.ask("Hi")
    assert answer.status == "error"
    assert "busy" in answer.text
    assert len(client.calls) == engine_module.MAX_ATTEMPTS
    assert sleeps == [2, 4, 8]


def test_very_long_retry_after_is_not_waited_for():
    engine, client, sleeps = make_engine(
        [
            status_error(RateLimitError, 429, headers={"retry-after": "600"}),
        ]
    )
    answer = engine.ask("Hi")
    assert answer.status == "error"
    assert len(client.calls) == 1
    assert sleeps == []


def test_authentication_error_is_not_retried():
    engine, client, sleeps = make_engine([status_error(AuthenticationError, 401)])
    answer = engine.ask("Hi")
    assert answer.status == "error"
    assert "401" in answer.text
    assert len(client.calls) == 1
    assert sleeps == []


# ---------------------------------------------------------------- limits
def test_reply_cut_off_by_token_limit():
    engine, _, _ = make_engine([reply("Partial answer", finish="length")])
    answer = engine.ask("Hi")
    assert answer.status == "truncated"
    assert answer.text.startswith("Partial answer")
    assert "cut off" in answer.text


def test_stops_after_max_rounds_and_forces_a_final_answer_attempt():
    engine, client, _ = make_engine(
        [
            tool_reply("calculator", '{"expression": "1 + 1"}'),
            tool_reply("calculator", '{"expression": "1 + 1"}'),
        ],
        max_rounds=2,
    )
    answer = engine.ask("Loop forever")
    assert answer.status == "max_rounds"
    assert len(client.calls) == 2
    assert client.calls[0]["tool_choice"] == "auto"
    assert client.calls[1]["tool_choice"] == "none"
    assert len(answer.tool_calls) == 1  # the tool was not run in the last round


def test_token_budget_is_enforced():
    too_many = engine_module.MAX_TOTAL_TOKENS + 1
    engine, client, _ = make_engine(
        [
            tool_reply("calculator", '{"expression": "1 + 1"}', tokens=too_many),
        ]
    )
    answer = engine.ask("Hi")
    assert answer.status == "token_budget"
    assert len(client.calls) == 1
