# Tests for MCP tools. The server is the real one in examples/demo_mcp_server.py,
# only the model is faked. Each test starts the server, so these take a few seconds.
#
# Run from the project root: python -m pytest tests/test_mcp.py

import sys

import pytest

from runtime.mcp_tools import MCP
from runtime.memory import Memory
from runtime.spine import Spine

from .fakes import FakeModel, calls_tool, says, seen


def demo_server(**kwargs):
    return MCP(sys.executable, args=["-m", "examples.demo_mcp_server"], **kwargs)


@pytest.fixture
def memory(tmp_path):
    return Memory.create(store=tmp_path)


def test_lists_every_tool_with_its_schema():
    tools = {t.name: t for t in demo_server().tools()}

    assert sorted(tools) == ["add", "divide", "echo", "multiply"]
    assert tools["add"].description == "Add two numbers."
    assert tools["add"].schema["required"] == ["a", "b"]


def test_prefix_goes_on_the_name_the_model_sees():
    names = [t.name for t in demo_server(prefix="demo").tools()]

    assert sorted(names) == ["demo_add", "demo_divide", "demo_echo", "demo_multiply"]


def test_allow_keeps_only_the_named_tools():
    names = [t.name for t in demo_server(allow={"add", "echo"}).tools()]

    assert sorted(names) == ["add", "echo"]


def test_a_typo_in_allow_raises():
    with pytest.raises(ValueError, match="mulitply"):
        demo_server(allow={"add", "mulitply"}).tools()


def test_model_calls_an_mcp_tool_and_gets_the_result(memory):
    tools = demo_server(prefix="demo").tools()
    model = FakeModel([calls_tool("demo_multiply", a=12, b=7), says("84")])
    spine = Spine(model=model, tools=tools, memory=memory)

    assert spine.run("What is 12 times 7?") == "84"
    assert seen(memory)[1:3] == [
        ("tool_call", {"name": "demo_multiply", "args": {"a": 12, "b": 7}}),
        ("tool_result", "84"),
    ]


def test_a_tool_that_crashes_is_reported_to_the_model(memory):
    tools = demo_server().tools()
    model = FakeModel([calls_tool("divide", a=1, b=0), says("Can't divide by zero.")])
    spine = Spine(model=model, tools=tools, memory=memory)

    assert spine.run("1 / 0?") == "Can't divide by zero."
    assert model.calls[1]["entries"][-1] == ("tool_result", "Error from divide: Error executing tool divide")


def test_a_tool_the_server_does_not_have_comes_back_as_an_error():
    assert demo_server().run("ghost", {}) == "Error from ghost: Unknown tool: ghost"


def test_a_server_that_does_not_exist_raises_a_clear_error():
    with pytest.raises(RuntimeError, match="Could not start the MCP server 'no-such-server'"):
        MCP("no-such-server").tools()
