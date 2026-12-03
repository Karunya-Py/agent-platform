# Tests for the spine loop. Only the model is faked: memory, nodes and tools are
# the real ones, with memory files kept in pytest's tmp_path.
#
# Run from the project root: python -m pytest tests/test_spine.py

from itertools import repeat

import pytest

from runtime.memory import Memory
from runtime.nodes import AgentNode, LLMNode, StartNode
from runtime.spine import Spine
from runtime.tools import Tool

from .fakes import FakeModel, calls_tool, says, seen


@pytest.fixture
def new_memory(tmp_path):
    return lambda: Memory.create(store=tmp_path)


def test_second_tool_runs_after_the_model_sees_the_first_result(new_memory):
    weather = Tool(
        "get_weather",
        lambda location: f"25C in {location}",
        schema={"type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"]},
    )
    fahrenheit = Tool(
        "to_fahrenheit",
        lambda celsius: celsius * 9 / 5 + 32,
        schema={"type": "object",
                "properties": {"celsius": {"type": "number"}},
                "required": ["celsius"]},
    )
    model = FakeModel([
        calls_tool("get_weather", location="Hyderabad"),
        calls_tool("to_fahrenheit", celsius=25),
        says("It is 77F in Hyderabad."),
    ])
    memory = new_memory()
    spine = Spine(model=model, tools=[weather, fahrenheit], memory=memory)

    answer = spine.run("Weather in Hyderabad, in Fahrenheit?")

    question = ("user", "Weather in Hyderabad, in Fahrenheit?")
    first_tool = [
        ("tool_call", {"name": "get_weather", "args": {"location": "Hyderabad"}}),
        ("tool_result", "25C in Hyderabad"),
    ]
    second_tool = [
        ("tool_call", {"name": "to_fahrenheit", "args": {"celsius": 25}}),
        ("tool_result", 77.0),
    ]
    assert answer == "It is 77F in Hyderabad."
    assert [c["entries"] for c in model.calls] == [
        [question],
        [question, *first_tool],
        [question, *first_tool, *second_tool],
    ]
    assert [c["tools"] for c in model.calls] == [["get_weather", "to_fahrenheit"]] * 3
    assert seen(memory) == [
        question, *first_tool, *second_tool,
        ("assistant", "It is 77F in Hyderabad."),
    ]


def test_unknown_tool_is_reported_to_the_model_and_the_run_continues(new_memory):
    ran = []
    known = Tool("known", lambda: ran.append("known"))
    model = FakeModel([calls_tool("ghost_tool", x=1), says("No such tool.")])
    spine = Spine(model=model, tools=[known], memory=new_memory())

    answer = spine.run("Use ghost_tool")

    assert answer == "No such tool."
    assert ran == []
    assert model.calls[1]["entries"] == [
        ("user", "Use ghost_tool"),
        ("tool_call", {"name": "ghost_tool", "args": {"x": 1}}),
        ("tool_result", "Unknown tool: ghost_tool"),
    ]


def test_missing_argument_is_reported_to_the_model_without_running_the_tool(new_memory):
    ran = []

    # `b` has a default, so Python would accept this call. Only the schema's
    # "required" list can reject it.
    def add(a, b=0):
        ran.append((a, b))
        return a + b

    tool = Tool("add", add, schema={
        "type": "object",
        "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
        "required": ["a", "b"],
    })
    model = FakeModel([
        calls_tool("add", a=234),
        calls_tool("add", a=234, b=456),
        says("690"),
    ])
    spine = Spine(model=model, tools=[tool], memory=new_memory())

    answer = spine.run("What is 234 + 456?")

    assert answer == "690"
    assert ran == [(234, 456)]  # the incomplete call never reached add()
    assert model.calls[1]["entries"][-1] == ("tool_result", "Error running tool add: missing b")
    assert model.calls[2]["entries"][-1] == ("tool_result", 690)


def test_bad_node_name_is_caught_when_the_spine_is_built(new_memory):
    nodes = {
        "start": StartNode("start", next="ghost_node"),
        "llm": LLMNode("llm", FakeModel([]), tools=[]),
    }

    with pytest.raises(ValueError, match="ghost_node"):
        Spine(nodes=nodes, memory=new_memory())


def test_bad_node_name_from_a_route_raises_key_error(new_memory):
    nodes = {"start": StartNode("start", next=lambda s: "ghost_node")}
    spine = Spine(nodes=nodes, memory=new_memory())

    with pytest.raises(KeyError, match="ghost_node"):
        spine.run("hello")


def test_nodes_and_model_together_raise(new_memory):
    nodes = {"start": StartNode("start")}

    with pytest.raises(ValueError, match="not both"):
        Spine(model=FakeModel([]), nodes=nodes, memory=new_memory())


def test_text_said_before_a_tool_call_is_kept(new_memory):
    tool = Tool("look", lambda: "found it")
    model = FakeModel([
        {"text": "Let me look.", "tool_calls": [{"name": "look", "args": {}}]},
        says("Done."),
    ])
    memory = new_memory()
    spine = Spine(model=model, tools=[tool], memory=memory)

    spine.run("go")

    assert seen(memory) == [
        ("user", "go"),
        ("assistant", "Let me look."),
        ("tool_call", {"name": "look", "args": {}}),
        ("tool_result", "found it"),
        ("assistant", "Done."),
    ]


def test_model_merges_text_with_its_tool_call_and_names_every_result(new_memory, monkeypatch):
    import ollama
    from runtime.model import Model

    sent = {}

    class Reply:
        class message:
            content = "ok"
            tool_calls = None

    def chat(model, messages, tools):
        sent["messages"] = messages
        return Reply

    monkeypatch.setattr(ollama, "chat", chat)
    model = Model.__new__(Model)  # skips the check that Ollama is running
    model.model_name = "fake"
    memory = new_memory()
    memory.add("go", type="user")
    memory.add("Let me look.", type="assistant")
    memory.add({"name": "look", "args": {}}, type="tool_call")
    memory.add("found it", type="tool_result")
    memory.add({"name": "count", "args": {"n": 2}}, type="tool_call")
    memory.add(2, type="tool_result")

    model.generate(memory.all(), [])

    assert sent["messages"] == [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "Let me look.", "tool_calls": [
            {"function": {"name": "look", "arguments": {}}}]},
        {"role": "tool", "tool_name": "look", "content": "found it"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "count", "arguments": {"n": 2}}}]},
        {"role": "tool", "tool_name": "count", "content": "2"},
    ]


def test_step_limit_raises_runtime_error(new_memory):
    ran = []
    tool = Tool("again", lambda: ran.append("again"))
    model = FakeModel(repeat(calls_tool("again")))  # never gives a final answer
    spine = Spine(model=model, tools=[tool], memory=new_memory(), max_steps=5)

    with pytest.raises(RuntimeError, match="5"):
        spine.run("loop forever")

    # Five steps: start, llm, tools, llm, tools.
    assert len(model.calls) == 2
    assert len(ran) == 2


def test_agent_chain_passes_each_result_to_the_next_agent(new_memory):
    search = Tool("search", lambda query: f"raw findings on {query}")
    researcher_model = FakeModel([calls_tool("search", query="AI"), says("long report")])
    summarizer_model = FakeModel([says("short summary")])
    lead_model = FakeModel([says("final answer")])

    researcher = Spine(model=researcher_model, tools=[search], memory=new_memory(),
                       system="You research.")
    summarizer = Spine(model=summarizer_model, memory=new_memory(), system="You summarize.")
    lead_memory = new_memory()
    nodes = {
        "start": StartNode("start", next="researcher"),
        "researcher": AgentNode("researcher", researcher, input_key="input",
                                output_key="research", next="summarizer"),
        "summarizer": AgentNode("summarizer", summarizer, input_key="research",
                                output_key="summary", next="llm"),
        "llm": LLMNode("llm", lead_model, tools=None, system="You lead."),
    }
    lead = Spine(nodes=nodes, memory=lead_memory)

    answer = lead.run("Tell me about AI")

    assert answer == "final answer"
    # Each agent gets only its own task, under its own system prompt.
    assert researcher_model.calls[0] == {
        "entries": [("user", "Tell me about AI")],
        "tools": ["search"],
        "system": "You research.",
    }
    assert summarizer_model.calls == [{
        "entries": [("user", "long report")],
        "tools": [],
        "system": "You summarize.",
    }]
    # The lead sees both results, and none of the researcher's tool calls.
    assert lead_model.calls == [{
        "entries": [
            ("user", "Tell me about AI"),
            ("agent_result", {"agent": "researcher", "task": "Tell me about AI",
                              "result": "long report"}),
            ("agent_result", {"agent": "summarizer", "task": "long report",
                              "result": "short summary"}),
        ],
        "tools": [],
        "system": "You lead.",
    }]
    assert seen(lead_memory)[-1] == ("assistant", "final answer")
