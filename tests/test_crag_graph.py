from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from src.crag_graph import CRAGDependencies, build_graph, run_turn

DOC = {"title": "Aorta", "text": "The aorta is the main artery.", "distance": 0.2}


def make_deps(retrieve=None, grade=None, generate=None, rewrite=None, calls=None):
    """Fake abilities. `calls` records how often each one ran."""
    calls = calls if calls is not None else {}

    def count(name, function):
        def wrapper(*args):
            calls.setdefault(name, []).append(args)
            return function(*args)

        return wrapper

    return CRAGDependencies(
        retrieve=count("retrieve", retrieve or (lambda query: [DOC])),
        grade=count("grade", grade or (lambda query, docs: docs)),
        generate=count("generate", generate or (lambda question, docs, history: "An answer.")),
        rewrite=count("rewrite", rewrite or (lambda q, last, tried, history: "better query")),
    )


def test_graph_has_the_expected_nodes():
    graph = build_graph(make_deps())
    names = set(graph.get_graph().nodes)
    assert {
        "retrieve_node",
        "grade_documents_node",
        "generate_node",
        "rewrite_query_node",
        "fallback_node",
    } <= names


def test_good_documents_go_straight_to_generate():
    calls = {}
    state = run_turn(build_graph(make_deps(calls=calls)), "What is the aorta?")
    assert state["answer"] == "An answer."
    assert state["fallback"] is False
    assert state["iteration"] == 1
    assert state["queries_tried"] == ["What is the aorta?"]
    assert "rewrite" not in calls


def test_poor_retrieval_is_rewritten_and_retried():
    calls = {}
    deps = make_deps(
        retrieve=lambda query: [DOC] if query == "better query" else [],
        grade=lambda query, docs: docs,
        calls=calls,
    )
    state = run_turn(build_graph(deps), "tell me about it")
    assert state["fallback"] is False
    assert state["iteration"] == 2
    assert state["queries_tried"] == ["tell me about it", "better query"]
    assert len(calls["rewrite"]) == 1


def test_irrelevant_documents_trigger_a_rewrite():
    graded = iter([[], [DOC]])
    deps = make_deps(grade=lambda query, docs: next(graded))
    state = run_turn(build_graph(deps), "vague question")
    assert state["iteration"] == 2
    assert state["fallback"] is False


def test_gives_up_after_max_iterations():
    calls = {}
    deps = make_deps(grade=lambda query, docs: [], calls=calls)
    state = run_turn(build_graph(deps, max_iterations=3), "impossible question")
    assert state["fallback"] is True
    assert state["iteration"] == 3
    assert len(calls["retrieve"]) == 3
    assert len(calls["rewrite"]) == 2
    assert "generate" not in calls
    assert "3 search attempt" in state["answer"]


def test_max_iterations_of_one_never_rewrites():
    calls = {}
    deps = make_deps(grade=lambda query, docs: [], calls=calls)
    state = run_turn(build_graph(deps, max_iterations=1), "impossible question", max_iterations=1)
    assert state["fallback"] is True
    assert "rewrite" not in calls


def test_rewriter_receives_context():
    calls = {}
    deps = make_deps(grade=lambda query, docs: [], calls=calls)
    run_turn(build_graph(deps, max_iterations=2), "original question", max_iterations=2)
    question, last_query, tried, history = calls["rewrite"][0]
    assert question == "original question"
    assert last_query == "original question"
    assert tried == ["original question"]
    assert history == []


def test_empty_rewrite_keeps_the_previous_query():
    deps = make_deps(grade=lambda query, docs: [], rewrite=lambda q, last, tried, h: "   ")
    state = run_turn(build_graph(deps, max_iterations=2), "same question", max_iterations=2)
    assert state["queries_tried"] == ["same question", "same question"]


def test_no_documents_skips_the_grader():
    calls = {}
    deps = make_deps(retrieve=lambda query: [], calls=calls)
    state = run_turn(build_graph(deps, max_iterations=2), "nothing found", max_iterations=2)
    assert state["fallback"] is True
    assert "grade" not in calls


def test_tool_logs_record_every_step_in_order():
    state = run_turn(build_graph(make_deps()), "What is the aorta?")
    assert [log["node"] for log in state["tool_logs"]] == ["retrieve", "grade", "generate"]


def test_tool_logs_show_the_retry_loop():
    deps = make_deps(grade=lambda query, docs: [])
    state = run_turn(build_graph(deps, max_iterations=2), "q", max_iterations=2)
    assert [log["node"] for log in state["tool_logs"]] == [
        "retrieve",
        "grade",
        "rewrite",
        "retrieve",
        "grade",
        "fallback",
    ]


def test_history_is_remembered_across_turns():
    calls = {}
    graph = build_graph(make_deps(calls=calls), checkpointer=MemorySaver())
    run_turn(graph, "First question", thread_id="chat1")
    state = run_turn(graph, "Second question", thread_id="chat1")
    assert [m["content"] for m in state["messages"]] == [
        "First question",
        "An answer.",
        "Second question",
        "An answer.",
    ]
    first_history = calls["generate"][0][2]
    second_history = calls["generate"][1][2]
    assert first_history == []
    assert len(second_history) == 2


def test_per_turn_fields_reset_but_logs_keep_growing():
    graph = build_graph(make_deps(), checkpointer=MemorySaver())
    run_turn(graph, "First question", thread_id="chat1")
    state = run_turn(graph, "Second question", thread_id="chat1")
    assert state["iteration"] == 1
    assert state["queries_tried"] == ["Second question"]
    assert len(state["tool_logs"]) == 6


def test_threads_do_not_share_history():
    graph = build_graph(make_deps(), checkpointer=MemorySaver())
    run_turn(graph, "Question A", thread_id="alice")
    state = run_turn(graph, "Question B", thread_id="bob")
    assert [m["content"] for m in state["messages"]] == ["Question B", "An answer."]


def test_saved_state_can_be_read_back():
    graph = build_graph(make_deps(), checkpointer=MemorySaver())
    run_turn(graph, "What is the aorta?", thread_id="chat1")
    saved = graph.get_state({"configurable": {"thread_id": "chat1"}})
    assert saved.values["answer"] == "An answer."
    assert len(saved.values["messages"]) == 2


def test_history_survives_a_restart_with_sqlite(tmp_path):
    database = str(tmp_path / "agent.db")
    with SqliteSaver.from_conn_string(database) as saver:
        run_turn(build_graph(make_deps(), checkpointer=saver), "First question", thread_id="t1")

    calls = {}
    with SqliteSaver.from_conn_string(database) as saver:
        graph = build_graph(make_deps(calls=calls), checkpointer=saver)
        state = run_turn(graph, "Second question", thread_id="t1")
    assert len(state["messages"]) == 4
    assert len(calls["generate"][0][2]) == 2


def test_langgraph_step_limit_is_a_second_safety_net():
    deps = make_deps(grade=lambda query, docs: [])
    graph = build_graph(deps, max_iterations=1000)
    state = run_turn(graph, "endless", max_iterations=1000, recursion_limit=10)
    assert state["fallback"] is True
    assert "could not find" in state["answer"]


# ---------------------------------------------------------------- contextualize (follow-ups)
def make_deps_with_contextualize(contextualize, calls):
    def record(name, function):
        def wrapper(*args):
            calls.setdefault(name, []).append(args)
            return function(*args)

        return wrapper

    return CRAGDependencies(
        retrieve=record("retrieve", lambda query: [DOC]),
        grade=record("grade", lambda query, docs: docs),
        generate=record("generate", lambda question, docs, history: "An answer."),
        rewrite=record("rewrite", lambda q, last, tried, history: "better query"),
        contextualize=record("contextualize", contextualize),
    )


def test_first_turn_does_not_call_contextualize():
    calls = {}
    deps = make_deps_with_contextualize(lambda question, history: "standalone query", calls)
    state = run_turn(
        build_graph(deps, checkpointer=MemorySaver()), "First question", thread_id="c1"
    )
    assert "contextualize" not in calls
    assert state["queries_tried"] == ["First question"]


def test_follow_up_is_made_standalone_before_the_first_search():
    calls = {}
    deps = make_deps_with_contextualize(lambda question, history: "standalone query", calls)
    graph = build_graph(deps, checkpointer=MemorySaver())
    run_turn(graph, "First question", thread_id="c1")
    state = run_turn(graph, "When was he born?", thread_id="c1")
    assert len(calls["contextualize"]) == 1
    asked_question, asked_history = calls["contextualize"][0]
    assert asked_question == "When was he born?"
    assert len(asked_history) == 2
    assert state["queries_tried"] == ["standalone query"]
    assert calls["retrieve"][1] == ("standalone query",)
    assert calls["grade"][1][0] == "standalone query"
    assert state["question"] == "When was he born?"


def test_empty_contextualize_result_keeps_the_question():
    calls = {}
    deps = make_deps_with_contextualize(lambda question, history: "   ", calls)
    graph = build_graph(deps, checkpointer=MemorySaver())
    run_turn(graph, "First question", thread_id="c1")
    state = run_turn(graph, "Second question", thread_id="c1")
    assert state["queries_tried"] == ["Second question"]


def test_contextualize_step_is_logged():
    calls = {}
    deps = make_deps_with_contextualize(lambda question, history: "standalone query", calls)
    graph = build_graph(deps, checkpointer=MemorySaver())
    run_turn(graph, "First question", thread_id="c1")
    state = run_turn(graph, "Second question", thread_id="c1")
    logs = state["tool_logs"]
    assert [log["node"] for log in logs] == [
        "retrieve",
        "grade",
        "generate",
        "contextualize",
        "retrieve",
        "grade",
        "generate",
    ]
    assert logs[3]["old_query"] == "Second question"
    assert logs[3]["new_query"] == "standalone query"
