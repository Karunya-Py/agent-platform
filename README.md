<img src="docs/hero.svg" width="100%" alt="agent-platform, a learning project. A backbone sketched on squared paper with labels: nodes.py, the steps it can take; model.py, talks to Ollama; tools.py, functions it can call; memory.py, what it remembers; spine.py, runs the whole loop.">

> [!NOTE]
> **This is a learning project.** I'm building it to understand how AI agents work, so it doesn't use an agent framework. Expect rough edges and breaking changes. Use it in production at your own risk (ps make sure to msg me if u do 😆).

## What it does

An agent is a loop. The model reads the conversation and may ask for a tool. The program runs the tool and shows the model the result, and this repeats until the model has an answer.

This project implements that loop in a few small Python files. Models run on your own machine through [Ollama](https://ollama.com), so you don't need an API key.

| File | What it does |
|---|---|
| [`runtime/spine.py`](runtime/spine.py) | Runs the graph one node at a time, up to a step limit |
| [`runtime/nodes.py`](runtime/nodes.py) | Defines the steps: start, LLM, tool, decision and agent |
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

A decision function returns the next node's name, or `None` to finish. The run begins at `"start"`, or at the name you pass as `Spine(..., start="name")`.

## Use several agents

An `AgentNode` runs a whole other `Spine` as one step, with its own tools and memory. [`tests/basic_multiagent_test.py`](tests/basic_multiagent_test.py) chains two of them:

<img src="docs/agents-graph.svg" width="640" alt="start leads to a researcher agent, then a summarizer agent, then llm, then the end. Each agent has its own spine, tools and memory. The llm sees both results.">

```python
from runtime.nodes import AgentNode

adder = Spine(model=model, tools=[add_tool],
              system="You add numbers. Report only what your tool returns.")

nodes = {
    "start": StartNode("start", next="adder"),
    "adder": AgentNode("adder", adder, input_key="input", output_key="total", next="llm"),
    "llm": LLMNode("llm", model, tools=None,
                   system="Answer the user using only the tool results."),
}

spine = Spine(memory=Memory.create(), nodes=nodes)
print(spine.run("What is 234 + 456?"))
```

- **`input_key`** is the part of `state` the agent reads. `"input"` is the user's message.
- **`output_key`** is where its result goes, so another agent can read it.
- **`system`** gives an agent its instructions.

The agent's result reaches later LLM nodes as a tool result, so the model knows the user didn't write it. If you don't want a final LLM, pass `output_key` to the outer `Spine` to return that value from `state`.

To run the two-agent test:

```bash
python -m tests.basic_multiagent_test
```

## What I've learned so far

- **An agent is mostly a loop.** The model only asks for a tool. Ordinary code decides whether and how to run it.
- **A step limit has edge cases.** My first loop lost the answer when the run finished on its last allowed step.
- **The schema is part of the prompt.** Without one, the model isn't told what arguments a tool takes.
- **Roles matter.** I sent agent results as `user` messages, and the model thought the user had pasted them. Sending them as tool results with a system prompt fixed it.
- **Unknown roles can vanish.** With qwen3, a made-up `sub-assistant` role was dropped without an error.
- **Imports depend on how you run Python.** `python file.py` and `python -m package.module` put different folders on the import path.
- **`.gitignore` only covers its own folder and below**, and it doesn't affect files Git already tracks.

## Known rough edges

- The test files are scripts that call a real model and print the result. They don't assert anything yet.
- Tool arguments are checked for missing keys, but not for types.
- The 20-entry memory window can separate a tool call from its result.
- A `Spine` without a `memory` saves a new file each time, even if the run fails.
- System prompts reduce made-up details, but a model can still add some.
- Replies arrive all at once, with no streaming.

## Versions

- **v-0.2:** `AgentNode` for multi-agent graphs, system prompts and `output_key`
- **v-0.1.1:** custom graphs, `StartNode` and `DecisionNode`
- **v-0.1:** the spine, with model, tools, memory and nodes
