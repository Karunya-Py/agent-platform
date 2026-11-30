<img src="docs/hero.svg" width="100%" alt="agent-platform, a learning project. A backbone sketched on squared paper with labels: nodes.py, the steps it can take; model.py, talks to Ollama; tools.py, functions it can call; memory.py, what it remembers; spine.py, runs the whole loop.">

> [!NOTE]
> **This is a learning project.** I'm building it to understand how AI agents work, so it doesn't use an agent framework. Expect rough edges and breaking changes. Please don't use it in production.

## What it does

An agent is a loop. The model reads the conversation and may ask for a tool. The program runs the tool and shows the model the result, and this repeats until the model has an answer.

This project implements that loop in a few small Python files. Models run on your own machine through [Ollama](https://ollama.com), so you don't need an API key.

| File | What it does |
|---|---|
| [`runtime/spine.py`](runtime/spine.py) | Runs the graph one node at a time, up to a step limit |
| [`runtime/nodes.py`](runtime/nodes.py) | Defines the steps: start, LLM, tool and decision |
| [`runtime/model.py`](runtime/model.py) | Turns memory into chat messages and calls Ollama |
| [`runtime/tools.py`](runtime/tools.py) | Wraps a Python function so the model can call it |
| [`runtime/memory.py`](runtime/memory.py) | Saves each conversation as a JSON file |

## How it works

If you don't pass your own nodes, the spine uses this graph:

<img src="docs/default-graph.svg" width="640" alt="start leads to llm. If the reply has tool calls, llm goes to tools and the results go back to llm. With no tool calls, the run ends.">

Each node reads and updates a shared `state`, then says which node runs next. A node's `next` can be:

- a **node name**, to always go there
- a **function** that takes `state` and returns a name, to branch
- **`None`**, to end the run

Every step reads from memory, so the model sees earlier tool calls and their results (up to the last 20 entries).

## Try it

You need Python 3.10 or newer and [Ollama](https://ollama.com/download) running.

```bash
git clone https://github.com/Karunya-Py/agent-platform.git
cd agent-platform
pip install ollama filelock
ollama pull qwen3:4b
python -m tests.basic_test_with_decission
```

Run it from the project root with `-m` and no `.py`. The first reply can take a few minutes while the model loads.

That script asks for the weather in Hyderabad in Fahrenheit, using a made-up weather tool. Here is one real run:

```text
[decision] -> tools
[decision] -> tools
[decision] -> None
The weather in Hyderabad is sunny with a high of 77°F.
```

The model asked for tools twice, then answered. Your wording may differ.

> [!IMPORTANT]
> `runtime/main.py` and `tests/basic_dummy_test.py` load a saved memory that isn't in the repo. To run them on a fresh clone, replace `Memory.load("...")` with `Memory.create()`.

## Give it a tool

Save this as `example.py` in the project root and run `python example.py`:

```python
from runtime.memory import Memory
from runtime.model import Model
from runtime.spine import Spine
from runtime.tools import Tool


def add(a, b):
    return a + b


add_tool = Tool(
    name="add",
    func=add,
    description="Add two numbers together.",
    schema={
        "type": "object",
        "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
        "required": ["a", "b"],
    },
)

memory = Memory.create()
spine = Spine(model=Model("qwen3:4b"), tools=[add_tool], memory=memory)

print(spine.run("What is 234 + 456? Use the tool."))
print("Saved as", memory.id)
```

The schema tells the model what arguments to send. To continue the same conversation later, pass `Memory.load("<that id>")`.

## Build your own graph

Pass `nodes` to replace the default graph. This one moves the branching into a `DecisionNode`:

<img src="docs/decision-graph.svg" width="640" alt="start leads to llm, then to a decision node called check. If check returns tools, the tools run and the results go back to llm. If it returns None, the run ends.">

```python
from runtime.nodes import DecisionNode, LLMNode, StartNode, ToolNode

model = Model("qwen3:4b")
tools = [add_tool]


def needs_tools(state):
    return "tools" if state["reply"]["tool_calls"] else None


nodes = {
    "start": StartNode("start", next="llm"),
    "llm": LLMNode("llm", model, tools, next="check"),
    "check": DecisionNode("check", needs_tools),
    "tools": ToolNode("tools", tools, next="llm"),
}

spine = Spine(model=model, memory=Memory.create(), nodes=nodes)
print(spine.run("What is 234 + 456? Use the tool."))
```

A decision function returns the next node's name, or `None` to finish. Every custom graph needs a node called `"start"`.

## What I've learned so far

- **An agent is mostly a loop.** The model only asks for a tool. Ordinary code decides whether and how to run it.
- **A step limit has edge cases.** My first loop lost the answer when the run finished on its last allowed step.
- **The schema is part of the prompt.** Without one, the model isn't told what arguments a tool takes.
- **Imports depend on how you run Python.** `python file.py` and `python -m package.module` put different folders on the import path.
- **`.gitignore` only covers its own folder and below**, and it doesn't affect files Git already tracks.

## Known rough edges

- The test files are scripts that call a real model and print the result. They don't assert anything yet.
- Tool arguments are checked for missing keys, but not for types.
- The 20-entry memory window can separate a tool call from its result.
- An unknown node name or a step limit returns a message as if it were the answer, instead of raising an error.
- Custom graphs still require `model`, even though the nodes already have their own.
- Replies arrive all at once, with no streaming.

## Versions

- **v-0.1.1:** custom graphs, `StartNode` and `DecisionNode`
- **v-0.1:** the spine, with model, tools, memory and nodes
