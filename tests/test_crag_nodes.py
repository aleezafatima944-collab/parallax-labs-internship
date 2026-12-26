from types import SimpleNamespace

import httpx
import pytest
from groq import (
    APITimeoutError,
    AuthenticationError,
    InternalServerError,
    RateLimitError,
)

from src import crag_nodes
from src.crag_graph import build_graph, run_turn
from src.crag_nodes import (
    LLM,
    LLMError,
    build_dependencies,
    make_generator,
    make_grader,
    make_retriever,
    make_rewriter,
)

REQUEST = httpx.Request("POST", "https://api.groq.com/test")


def rate_limit(retry_after=None):
    headers = {"retry-after": retry_after} if retry_after else {}
    response = httpx.Response(429, headers=headers, request=REQUEST)
    return RateLimitError("slow down", response=response, body=None)


def server_error():
    return InternalServerError("oops", response=httpx.Response(500, request=REQUEST), body=None)


def auth_error():
    return AuthenticationError("bad key", response=httpx.Response(401, request=REQUEST), body=None)


class FakeClient:
    """Plays back scripted replies. A reply is text, (text, finish_reason) or an exception."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        completions = SimpleNamespace(create=self._create)
        self.chat = SimpleNamespace(completions=completions)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        text, finish = reply if isinstance(reply, tuple) else (reply, "stop")
        choice = SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish)
        return SimpleNamespace(choices=[choice])


def make_llm(replies, max_retries=3):
    slept = []
    client = FakeClient(replies)
    return (
        LLM(client=client, model="test-model", max_retries=max_retries, sleep=slept.append),
        client,
        slept,
    )


DOCS = [
    {"title": "Aorta", "text": "The aorta is the main artery.", "distance": 0.2},
    {"title": "Area 51", "text": "Area 51 is a military base.", "distance": 0.8},
]


# ---------------------------------------------------------------- the LLM wrapper
def test_chat_returns_trimmed_text_and_sends_settings():
    llm, client, _ = make_llm(["  hello  "])
    assert llm.chat([{"role": "user", "content": "hi"}], max_tokens=123) == "hello"
    call = client.calls[0]
    assert call["model"] == "test-model"
    assert call["max_completion_tokens"] == 123
    assert call["reasoning_effort"] == "low"


def test_chat_retries_after_a_rate_limit_and_obeys_retry_after():
    llm, client, slept = make_llm([rate_limit("4"), "ok"])
    assert llm.chat([]) == "ok"
    assert slept == [4.0]
    assert len(client.calls) == 2


def test_chat_caps_very_long_waits():
    llm, _, slept = make_llm([rate_limit("500"), "ok"])
    llm.chat([])
    assert slept == [crag_nodes.MAX_WAIT_SECONDS]


def test_chat_retries_timeouts_and_server_errors():
    llm, client, slept = make_llm([APITimeoutError(request=REQUEST), server_error(), "ok"])
    assert llm.chat([]) == "ok"
    assert len(slept) == 2


def test_chat_gives_up_after_max_retries():
    llm, client, slept = make_llm([rate_limit(), rate_limit(), rate_limit()])
    with pytest.raises(LLMError, match="rate limit reached"):
        llm.chat([])
    assert len(client.calls) == 3
    assert len(slept) == 2


def test_chat_does_not_retry_a_rejected_key():
    llm, client, slept = make_llm([auth_error(), "never used"])
    with pytest.raises(LLMError, match="key was rejected"):
        llm.chat([])
    assert len(client.calls) == 1
    assert slept == []


def test_chat_reports_an_empty_reply():
    llm, _, _ = make_llm([("", "length")])
    with pytest.raises(LLMError, match="finish reason: length"):
        llm.chat([])


def test_missing_api_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        LLM().chat([])


# ---------------------------------------------------------------- grader
def test_grader_keeps_only_the_documents_the_llm_picks():
    llm, _, _ = make_llm(['{"relevant": [1]}'])
    assert make_grader(llm)("largest artery", DOCS) == [DOCS[0]]


def test_grader_understands_replies_with_extra_text():
    llm, _, _ = make_llm(['Sure!\n```json\n{"relevant": [2]}\n```'])
    assert make_grader(llm)("military base", DOCS) == [DOCS[1]]


def test_grader_ignores_numbers_that_do_not_exist():
    llm, _, _ = make_llm(['{"relevant": [1, 7, 0]}'])
    assert make_grader(llm)("x", DOCS) == [DOCS[0]]


def test_grader_can_reject_everything():
    llm, _, _ = make_llm(['{"relevant": []}'])
    assert make_grader(llm)("x", DOCS) == []


def test_grader_falls_back_to_distance_when_reply_is_unreadable():
    llm, _, _ = make_llm(["I think the first one."])
    assert make_grader(llm)("x", DOCS) == [DOCS[0]]


def test_grader_falls_back_to_distance_when_the_llm_fails():
    llm, _, _ = make_llm([auth_error()])
    assert make_grader(llm)("x", DOCS) == [DOCS[0]]


def test_grader_skips_the_llm_when_there_are_no_documents():
    llm, client, _ = make_llm([])
    assert make_grader(llm)("x", []) == []
    assert client.calls == []


# ---------------------------------------------------------------- rewriter
def test_rewriter_cleans_the_reply():
    llm, _, _ = make_llm(['"Auguste Rodin famous sculptures"\nextra line'])
    result = make_rewriter(llm)("his work?", "his work?", ["his work?"], [])
    assert result == "Auguste Rodin famous sculptures"


def test_rewriter_prompt_contains_history_and_tried_queries():
    llm, client, _ = make_llm(["new query"])
    history = [
        {"role": "user", "content": "Who was Rodin?"},
        {"role": "assistant", "content": "A French sculptor."},
    ]
    make_rewriter(llm)("What about his work?", "What about his work?", ["first try"], history)
    prompt = client.calls[0]["messages"][1]["content"]
    assert "Who was Rodin?" in prompt
    assert "first try" in prompt
    assert "What about his work?" in prompt


def test_rewriter_returns_empty_text_when_the_llm_fails():
    llm, _, _ = make_llm([auth_error()])
    assert make_rewriter(llm)("q", "q", ["q"], []) == ""


# ---------------------------------------------------------------- generator
def test_generator_sends_passages_question_and_history():
    llm, client, _ = make_llm(["The aorta is the main artery (Aorta)."])
    history = [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "reply"}]
    answer = make_generator(llm)("What is the aorta?", [DOCS[0]], history)
    assert answer == "The aorta is the main artery (Aorta)."
    messages = client.calls[0]["messages"]
    assert "untrusted" in messages[0]["content"]
    assert [m["content"] for m in messages[1:3]] == ["earlier", "reply"]
    assert "[1] Aorta: The aorta is the main artery." in messages[-1]["content"]
    assert "What is the aorta?" in messages[-1]["content"]


def test_generator_returns_a_polite_message_when_the_llm_fails():
    llm, _, _ = make_llm([auth_error()])
    answer = make_generator(llm)("q", [DOCS[0]], [])
    assert "could not write the answer" in answer


# ---------------------------------------------------------------- retriever
def test_retriever_uses_the_given_resources(monkeypatch):
    seen = {}

    def fake_search(collection, model, query, n_results):
        seen.update(collection=collection, model=model, query=query, n_results=n_results)
        return DOCS

    monkeypatch.setattr(crag_nodes, "search", fake_search)
    assert make_retriever("COL", "MODEL", top_k=4)("aorta") == DOCS
    assert seen == {"collection": "COL", "model": "MODEL", "query": "aorta", "n_results": 4}


# ---------------------------------------------------------------- real nodes inside the graph
def fake_search_by_query(collection, model, query, n_results):
    if query == "Aorta anatomy":
        return [DOCS[0]]
    return [{"title": "Area 51", "text": "Area 51 is a military base.", "distance": 0.9}]


def test_agent_corrects_itself_with_a_better_query(monkeypatch):
    monkeypatch.setattr(crag_nodes, "search", fake_search_by_query)
    llm, client, _ = make_llm(
        [
            '{"relevant": []}',  # grade attempt 1: nothing helps
            "Aorta anatomy",  # rewrite
            '{"relevant": [1]}',  # grade attempt 2
            "The aorta is the main artery (Aorta).",  # generate
        ]
    )
    deps = build_dependencies(llm=llm, collection="COL", model="MODEL")
    state = run_turn(build_graph(deps), "tell me about the big blood vessel")
    assert state["fallback"] is False
    assert state["answer"] == "The aorta is the main artery (Aorta)."
    assert state["queries_tried"] == ["tell me about the big blood vessel", "Aorta anatomy"]
    assert state["iteration"] == 2
    assert len(client.calls) == 4


def test_agent_gives_up_gracefully_when_nothing_is_relevant(monkeypatch):
    monkeypatch.setattr(crag_nodes, "search", fake_search_by_query)
    llm, client, _ = make_llm(
        ['{"relevant": []}', "try one", '{"relevant": []}', "try two", '{"relevant": []}']
    )
    deps = build_dependencies(llm=llm, collection="COL", model="MODEL")
    state = run_turn(build_graph(deps, max_iterations=3), "something unknowable")
    assert state["fallback"] is True
    assert state["iteration"] == 3
    assert len(client.calls) == 5  # no call is spent on generating an answer


# ---------------------------------------------------------------- contextualizer
from langgraph.checkpoint.memory import MemorySaver

from src.crag_nodes import GENERATOR_PROMPT, make_contextualizer

RODIN_HISTORY = [
    {"role": "user", "content": "Who was Auguste Rodin?"},
    {"role": "assistant", "content": "A French sculptor."},
]


def test_contextualizer_returns_a_clean_standalone_query():
    llm, client, _ = make_llm(['"Auguste Rodin birth date"\nextra line'])
    result = make_contextualizer(llm)("When was he born?", RODIN_HISTORY)
    assert result == "Auguste Rodin birth date"
    prompt = client.calls[0]["messages"][1]["content"]
    assert "Who was Auguste Rodin?" in prompt
    assert "When was he born?" in prompt


def test_contextualizer_returns_empty_text_when_the_llm_fails():
    llm, _, _ = make_llm([auth_error()])
    assert make_contextualizer(llm)("When was he born?", RODIN_HISTORY) == ""


def test_generator_prompt_forbids_unsupported_claims():
    assert "not stated in the passages" in GENERATOR_PROMPT


def test_agent_searches_a_follow_up_with_the_full_name(monkeypatch):
    searched = []

    def fake_search(collection, model, query, n_results):
        searched.append(query)
        return [DOCS[0]]

    monkeypatch.setattr(crag_nodes, "search", fake_search)
    llm, client, _ = make_llm(
        [
            '{"relevant": [1]}',  # turn 1: grade
            "Rodin was a sculptor.",  # turn 1: generate
            "Auguste Rodin birth date",  # turn 2: contextualize
            '{"relevant": [1]}',  # turn 2: grade
            "He was born in 1840.",  # turn 2: generate
        ]
    )
    deps = build_dependencies(llm=llm, collection="COL", model="MODEL")
    graph = build_graph(deps, checkpointer=MemorySaver())
    run_turn(graph, "Who was Auguste Rodin?", thread_id="rodin")
    state = run_turn(graph, "When was he born?", thread_id="rodin")
    assert searched == ["Who was Auguste Rodin?", "Auguste Rodin birth date"]
    assert state["answer"] == "He was born in 1840."
    assert len(client.calls) == 5
