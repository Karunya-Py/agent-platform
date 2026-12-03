# Tests for pausing and resuming. No model is needed, so nothing here is faked.
# Runs and memory files go to pytest's tmp_path.
#
# Run from the project root: python -m pytest tests/test_pause.py

import os

import pytest

from runtime.memory import Memory
from runtime.nodes import AgentNode, Node, PauseNode, StartNode
from runtime.spine import Paused, Spine


# runs a function on the state
class DoNode(Node):
    def __init__(self, name, func, next=None):
        super().__init__(name, next)
        self.func = func

    def run(self, state):
        self.func(state)
        return state


def fails(state):
    raise ValueError("boom")


def sets(key, value):
    return lambda state: state.update({key: value})


def saved_runs():
    return os.listdir("runs") if os.path.isdir("runs") else []


# a spine that starts at the first node
def make_spine(*nodes, memory=None, output_key=None):
    return Spine(memory=memory, nodes={n.name: n for n in nodes},
                 start=nodes[0].name, output_key=output_key)


@pytest.fixture(autouse=True)
def in_tmp_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MEMORY_STORE_PATH", str(tmp_path / "default_store"))


def test_resume_runs_only_what_comes_after_the_pause():
    ran = []
    spine = make_spine(
        DoNode("before", lambda s: ran.append("before"), next="pause"),
        PauseNode("pause", next="after"),
        DoNode("after", lambda s: ran.append("after") or s.update(out="done")),
        output_key="out",
    )

    paused = spine.run("hello")

    assert isinstance(paused, Paused)
    assert paused.next_node == "after"
    assert ran == ["before"]
    assert spine.resume(paused.run_id) == "done"
    assert ran == ["before", "after"]
    assert saved_runs() == []


def test_run_that_fails_after_resume_can_be_resumed_again():
    outcomes = iter([fails, sets("out", "done")])
    spine = make_spine(
        PauseNode("pause", next="flaky"),
        DoNode("flaky", lambda s: next(outcomes)(s)),
        output_key="out",
    )
    paused = spine.run("hello")

    with pytest.raises(ValueError, match="boom"):
        spine.resume(paused.run_id)

    assert spine.resume(paused.run_id) == "done"
    assert saved_runs() == []


def test_pause_as_the_last_node_resumes_to_the_result():
    spine = make_spine(
        DoNode("work", sets("out", "done"), next="pause"),
        PauseNode("pause"),
        output_key="out",
    )

    paused = spine.run("hello")

    assert isinstance(paused, Paused)
    assert spine.resume(paused.run_id) == "done"
    assert saved_runs() == []


def test_state_that_is_not_json_leaves_no_saved_run():
    spine = make_spine(
        DoNode("work", sets("bad", {1, 2}), next="pause"),
        PauseNode("pause", next="end"),
        StartNode("end"),
    )

    with pytest.raises(TypeError, match="not JSON serializable"):
        spine.run("hello")

    assert saved_runs() == []


def test_resume_finds_memory_in_a_custom_store(tmp_path):
    memory = Memory.create(store="custom_store")  # relative, like a user might pass
    spine = make_spine(
        PauseNode("pause", next="after"),
        DoNode("after", lambda s: s["memory"].add("resumed", type="note")),
        memory=memory,
    )

    paused = spine.run("hello")
    spine.resume(paused.run_id)

    entries = Memory.load(memory.id, store=tmp_path / "custom_store").all()
    assert [e["content"] for e in entries] == ["hello", "resumed"]


def make_agent_graph(ran, inner_nodes, after=lambda s: None):
    inner = make_spine(*inner_nodes, output_key="out")
    outer = make_spine(
        DoNode("before", lambda s: ran.append("before"), next="agent"),
        # This route reads the agent's output, which doesn't exist while it is paused.
        AgentNode("agent", inner, input_key="input", output_key="answer",
                  next=lambda s: "after" if s["answer"] else None),
        DoNode("after", after),
        output_key="answer",
    )
    return outer


def test_pause_inside_an_agent_pauses_the_outer_run_and_continues_the_inner_one():
    ran = []
    outer = make_agent_graph(ran, [
        DoNode("first", lambda s: ran.append("inner first"), next="pause"),
        PauseNode("pause", next="second"),
        DoNode("second", lambda s: ran.append("inner second") or s.update(out="done")),
    ])

    paused = outer.run("hello")

    assert isinstance(paused, Paused)
    assert paused.next_node == "agent"
    assert outer.resume(paused.run_id) == "done"
    assert ran == ["before", "inner first", "inner second"]
    outer.memory.refresh()
    results = [e["content"] for e in outer.memory.all("agent_result")]
    assert results == [{"agent": "agent", "task": "hello", "result": "done"}]
    assert saved_runs() == []


def test_agent_that_pauses_twice_pauses_the_outer_run_twice():
    outer = make_agent_graph([], [
        PauseNode("pause1", next="pause2"),
        PauseNode("pause2", next="work"),
        DoNode("work", sets("out", "done")),
    ])

    first = outer.run("hello")
    second = outer.resume(first.run_id)

    assert isinstance(second, Paused)
    assert len(saved_runs()) == 2  # one for the outer run, one for the inner
    assert outer.resume(second.run_id) == "done"
    assert saved_runs() == []


def test_failure_after_a_resumed_agent_can_be_resumed_again():
    outcomes = iter([fails, lambda s: None])
    outer = make_agent_graph(
        [],
        [PauseNode("pause", next="work"), DoNode("work", sets("out", "done"))],
        after=lambda s: next(outcomes)(s),
    )
    paused = outer.run("hello")

    with pytest.raises(ValueError, match="boom"):
        outer.resume(paused.run_id)

    assert outer.resume(paused.run_id) == "done"
    assert saved_runs() == []


def test_resume_hands_a_persons_answer_to_the_rest_of_the_run():
    spine = make_spine(
        PauseNode("review", next="after"),
        DoNode("after", lambda s: s.update(out=f"approved={s['approved']}")),
        output_key="out",
    )
    paused = spine.run("hello")

    assert spine.resume(paused.run_id, updates={"approved": True}) == "approved=True"


def test_answer_to_a_pause_inside_an_agent_reaches_the_inner_run():
    outer = make_agent_graph([], [
        PauseNode("review", next="after"),
        DoNode("after", lambda s: s.update(out=s["approved"])),
    ])
    paused = outer.run("hello")

    assert outer.resume(paused.run_id, updates={"approved": "yes"}) == "yes"
