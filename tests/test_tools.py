import pytest
import requests

from src import tools
from src.schemas import CalculatorArgs, SearchDocumentsArgs, WebSearchArgs
from src.tools import (
    MAX_TOOL_OUTPUT_CHARS,
    ToolBox,
    ToolExecutionError,
    calculator,
    search_documents,
    web_search,
)


def calc(expression):
    return calculator(CalculatorArgs(expression=expression))


# ---------------------------------------------------------------- calculator
def test_calculator_basic_sum():
    assert calc("2 + 2") == "2 + 2 = 4"


def test_calculator_precedence_and_brackets():
    assert calc("(12 + 8) * 3 / 4").endswith("= 15")
    assert calc("2 + 3 * 4").endswith("= 14")


def test_calculator_decimals():
    assert calc("10 / 4").endswith("= 2.5")
    assert calc("0.1 + 0.2").endswith("= 0.3")


def test_calculator_negative_numbers_and_modulo():
    assert calc("-5 + 2").endswith("= -3")
    assert calc("17 % 5").endswith("= 2")


def test_calculator_division_by_zero():
    with pytest.raises(ToolExecutionError, match="Division by zero"):
        calc("1 / 0")


def test_calculator_rejects_code():
    with pytest.raises(ToolExecutionError, match="Only numbers"):
        calc("__import__('os').system('dir')")


def test_calculator_xor_gets_a_hint():
    with pytest.raises(ToolExecutionError, match=r"Use \*\* for powers"):
        calc("2 ^ 3")


def test_calculator_rejects_huge_powers():
    with pytest.raises(ToolExecutionError, match="too large"):
        calc("9**9**9")
    with pytest.raises(ToolExecutionError, match="too large"):
        calc("(9**99)**99")


def test_calculator_rejects_invalid_syntax():
    with pytest.raises(ToolExecutionError, match="not a valid"):
        calc("2 +")


def test_calculator_rejects_complex_results():
    with pytest.raises(ToolExecutionError, match="not a real number"):
        calc("(-8) ** 0.5")


# ---------------------------------------------------------------- document search
def make_hits(distance=0.2, text="Aorta is the largest artery."):
    return [
        {
            "chunk_id": "1_0",
            "doc_id": "1",
            "title": "Aorta",
            "chunk_index": 0,
            "distance": distance,
            "text": text,
        }
    ]


def test_search_documents_formats_passages(monkeypatch):
    monkeypatch.setattr(tools, "search", lambda *a, **k: make_hits())
    result = search_documents(SearchDocumentsArgs(query="largest artery"), "col", "model")
    assert result == "[1] Aorta (distance 0.20): Aorta is the largest artery."


def test_search_documents_warns_about_weak_match(monkeypatch):
    monkeypatch.setattr(tools, "search", lambda *a, **k: make_hits(distance=0.9))
    result = search_documents(SearchDocumentsArgs(query="something odd"), "col", "model")
    assert result.startswith("Note: the best match is weak")
    assert "[1] Aorta" in result


def test_search_documents_without_hits(monkeypatch):
    monkeypatch.setattr(tools, "search", lambda *a, **k: [])
    result = search_documents(SearchDocumentsArgs(query="nothing here"), "col", "model")
    assert result == "No results found in the local knowledge base."


def test_search_documents_truncates_long_text(monkeypatch):
    monkeypatch.setattr(tools, "search", lambda *a, **k: make_hits(text="word " * 2000))
    result = search_documents(SearchDocumentsArgs(query="long text"), "col", "model")
    assert "[truncated]" in result
    assert len(result) <= MAX_TOOL_OUTPUT_CHARS


def test_search_documents_passes_arguments_to_search(monkeypatch):
    seen = {}

    def fake_search(collection, model, query, n_results):
        seen.update(collection=collection, model=model, query=query, n_results=n_results)
        return make_hits()

    monkeypatch.setattr(tools, "search", fake_search)
    search_documents(SearchDocumentsArgs(query="Area 51", n_results=2), "COL", "MODEL")
    assert seen == {"collection": "COL", "model": "MODEL", "query": "Area 51", "n_results": 2}


# ---------------------------------------------------------------- web fallback
class FakeResponse:
    def __init__(self, data, error=None):
        self._data = data
        self._error = error

    def raise_for_status(self):
        if self._error:
            raise self._error

    def json(self):
        return self._data


def fake_get(data, error=None, record=None):
    def get(url, params=None, headers=None, timeout=None):
        if record is not None:
            record.update(url=url, params=params, headers=headers, timeout=timeout)
        return FakeResponse(data, error)

    return get


PAGES = [
    {"pageid": 2, "title": "Second", "index": 2, "extract": "Second text."},
    {"pageid": 1, "title": "First", "index": 1, "extract": "First text."},
]


def test_web_search_sorts_by_search_rank():
    result = web_search(WebSearchArgs(query="topic"), fake_get({"query": {"pages": PAGES}}))
    assert result.splitlines()[0] == "[1] First: First text."
    assert result.splitlines()[1] == "[2] Second: Second text."


def test_web_search_accepts_dictionary_pages():
    pages = {"1": PAGES[1], "2": PAGES[0]}
    result = web_search(WebSearchArgs(query="topic"), fake_get({"query": {"pages": pages}}))
    assert result.startswith("[1] First")


def test_web_search_respects_max_results():
    result = web_search(
        WebSearchArgs(query="topic", max_results=1), fake_get({"query": {"pages": PAGES}})
    )
    assert len(result.splitlines()) == 1


def test_web_search_timeout():
    def get(*args, **kwargs):
        raise requests.Timeout()

    with pytest.raises(ToolExecutionError, match="timed out"):
        web_search(WebSearchArgs(query="topic"), get)


def test_web_search_network_error():
    def get(*args, **kwargs):
        raise requests.ConnectionError()

    with pytest.raises(ToolExecutionError, match="unavailable"):
        web_search(WebSearchArgs(query="topic"), get)


def test_web_search_http_error():
    error = requests.HTTPError("503")
    with pytest.raises(ToolExecutionError, match="unavailable"):
        web_search(WebSearchArgs(query="topic"), fake_get({}, error=error))


def test_web_search_no_results():
    assert web_search(WebSearchArgs(query="zzzzzz"), fake_get({})) == "No results found online."


def test_web_search_sends_query_and_user_agent():
    seen = {}
    web_search(WebSearchArgs(query="Area 51", max_results=2), fake_get({}, record=seen))
    assert seen["params"]["gsrsearch"] == "Area 51"
    assert seen["params"]["gsrlimit"] == 2
    assert "ParallaxLabsInternship" in seen["headers"]["User-Agent"]
    assert seen["timeout"] == tools.REQUEST_TIMEOUT_SECONDS


# ---------------------------------------------------------------- toolbox
def test_toolbox_runs_calculator():
    assert ToolBox().run("calculator", CalculatorArgs(expression="3 * 3")) == "3 * 3 = 9"


def test_toolbox_uses_the_resources_it_was_given(monkeypatch):
    seen = {}

    def fake_search(collection, model, query, n_results):
        seen.update(collection=collection, model=model)
        return make_hits()

    monkeypatch.setattr(tools, "search", fake_search)
    box = ToolBox(collection="COL", model="MODEL")
    box.run("search_documents", SearchDocumentsArgs(query="largest artery"))
    assert seen == {"collection": "COL", "model": "MODEL"}


def test_toolbox_unknown_tool():
    with pytest.raises(ToolExecutionError, match="Unknown tool"):
        ToolBox().run("delete_everything", None)
