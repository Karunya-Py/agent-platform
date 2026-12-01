# agent-platform

A small AI agent runtime in plain Python, written to learn how agents work. It has an agent loop, tools, saved memory, custom graphs, multiple agents and runs you can pause, in about 500 lines. It doesn't use an agent framework or an API key, because models run locally through [Ollama](https://ollama.com).

This is a learning project, so expect rough edges and breaking changes. Use it in production at your own risk (ps make sure to msg me if u do 😆).

## The loop

A model can't run anything. It can only ask for a tool, and the program around it decides what to do. Here is one real run with `qwen3:4b` and two made-up tools:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/context-dark.svg">
  <img src="docs/context-light.svg" width="100%" alt="Three calls to the model in one run. Call 1 gets the user's question and replies with a call to get_weather. Call 2 also gets that call and its result, and replies with a call to to_farenheit. Call 3 gets all five messages and replies with the answer, 77 degrees Fahrenheit.">
</picture>

The model remembers nothing between calls. Every call sends the recent messages again (up to the last 20 memory entries), with the newest tool result at the end.

## Install

You need Python 3.10+ and [Ollama](https://ollama.com/download).

```bash
git clone https://github.com/Karunya-Py/agent-platform.git
cd agent-platform
pip install ollama filelock
ollama pull qwen3:4b
```

Run the example above. The first reply can take a few minutes while the model loads.

```bash
python -m tests.basic_test_with_decission
```

## Usage

Save this as `example.py` in the project root and run `python example.py`.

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

model = Model("qwen3:4b")
memory = Memory.create()
spine = Spine(model=model, tools=[add_tool], memory=memory)

print(spine.run("What is 234 + 456? Use the tool."))
print(memory.id)  # pass this to Memory.load() to continue the conversation
```

## Files

1. [runtime/spine.py](runtime/spine.py) runs a graph one node at a time, up to a step limit, and saves and resumes paused runs.
2. [runtime/nodes.py](runtime/nodes.py) has the six node types: start, LLM, tool, decision, agent and pause.
3. [runtime/model.py](runtime/model.py) turns memory into chat messages and calls Ollama.
4. [runtime/tools.py](runtime/tools.py) wraps a Python function so a model can ask for it.
5. [runtime/memory.py](runtime/memory.py) saves each conversation as a JSON file.

## Graphs

An agent is a dictionary of nodes. Each node does its work, then names the node that runs next.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/graph-dark.svg">
  <img src="docs/graph-light.svg" width="100%" alt="Each line of a nodes dictionary beside the node it creates. start goes to llm and llm goes to check. check goes to tools, or stops if needs_tools returns None. tools goes back to llm.">
</picture>

`next` can be a node's name, a function that picks one from `state`, or `None` to stop. Pass your dictionary as `Spine(nodes=nodes)`. Without one, you get this same loop with the check built into `llm`. The full version is in [tests/basic_test_with_decission.py](tests/basic_test_with_decission.py).

## Multiple agents

An `AgentNode` runs another `Spine` as a single step. That inner spine has its own tools, memory and system prompt.

```python
from runtime.nodes import AgentNode, LLMNode, StartNode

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

The hard part is telling each model where a message came from. This is a real run of [tests/basic_multiagent_test.py](tests/basic_multiagent_test.py). Follow the same text across the 21 s row:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/agents-dark.svg">
  <img src="docs/agents-light.svg" width="100%" alt="Three agents over 43 seconds. At 21 seconds the researcher's answer reaches the lead as a tool result and the summarizer as a user message. At 41 seconds the summarizer's answer reaches the lead as a tool result, and at 43 seconds the lead answers.">
</picture>

It is the researcher's answer, the lead's tool result and the summarizer's user message. At first I sent it to the lead as a user message too, and the model thought the user had pasted it in.

## Pause and resume

A `PauseNode` stops a run so a person can look before it goes on. This is the graph from the last section with a pause before the answer:

```python
from runtime.nodes import PauseNode

nodes = {
    "start": StartNode("start", next="adder"),
    "adder": AgentNode("adder", adder, input_key="input", output_key="total", next="pause"),
    "pause": PauseNode("pause", next="llm"),
    "llm": LLMNode("llm", model, tools=None,
                   system="Answer the user using only the tool results."),
}

spine = Spine(memory=Memory.create(), nodes=nodes)

paused = spine.run("What is 234 + 456?")
print(paused)                        # Paused(run_id='...', next='llm')
print(spine.resume(paused.run_id))   # runs llm and returns its answer
```

`run` returns a `Paused` object instead of an answer. The state, the memory ID and the next node are saved to `runs/<run_id>.json`, in the folder you ran from. To resume in another process, build the same graph there, keep the `run_id` and run from the same folder. [tests/basic_pause_test.py](tests/basic_pause_test.py) is a short example that needs no model.

`resume` starts a fresh step count. It deletes the saved file only when it finishes or pauses again, so a run that fails can be resumed again. Every step after the pause then runs a second time, including its tools and memory entries.

A pause inside an `AgentNode`'s inner spine pauses the outer run too. Resume the outer run and the inner one continues where it stopped.

Everything in `state` must be JSON-serializable, or the run fails with `TypeError` at the pause. `resume` doesn't take any input yet. You can let a run continue, but you can't send it an answer.

## Invoice agent

[trial-case/invoice-processing.py](trial-case/invoice-processing.py) is the first real agent built on the runtime. It reads an invoice PDF, checks it against a purchase order and writes the verdict to a CSV file. The invoices, companies and tax IDs are made up.

1. `extractor` (agent) finds the PDF, reads it and replies with JSON.
2. `check_fields` (decision, plain Python) looks for missing fields. If there are any it sends the run back to `extractor`, up to three tries in total, then stops with `Needs review`.
3. `validator` (agent) looks up the purchase order, compares the two and writes the CSV row.

Run it from the project root. The invoice number is in the last line of the script.

```bash
pip install pymupdf
python -m trial-case.invoice-processing
```

Two real runs with `qwen3:4b`, both in [validated-invoices.csv](trial-case/validated-invoices.csv):

| Invoice | Order | Verdict | Time | Why |
| --- | --- | --- | --- | --- |
| INV-2026-0417 | PO-7731 | VALID | 93 s | every line matches the order |
| ZP-26-0093 | PO-7745 | INVALID | 141 s | 46 drums at 1,240, but the order says 40 at 1,180 |

The other two samples are harder, and these runs don't cover them. `LS-1182` has no PO number. `RIG-4471` matches its order, but one line is added up wrong (31 × 2,800 is 86,800, not 96,800).

The verdict is the model's own. No code checks the quantities, the prices or the sums, so don't pay anyone based on it.

## Tests

[tests/test_spine.py](tests/test_spine.py) covers the loop with a fake model, and [tests/test_pause.py](tests/test_pause.py) covers pausing with no model. Both run in about two seconds without Ollama.

```bash
pip install pytest
python -m pytest tests/test_spine.py tests/test_pause.py
```

Name the files. Plain `pytest` also imports the three `basic_*_test.py` scripts. They save memory files, and all but `basic_pause_test.py` call a real model.

## Notes to self

- A step limit has an off-by-one waiting in it. My first loop lost the answer if the run finished on its last step.
- Without a schema, the model isn't told what arguments a tool takes.
- qwen3 drops messages with a role it doesn't know, and nothing warns you.
- `python file.py` and `python -m package.module` put different folders on the import path.

## Todo

- [x] real tests with asserts
- [ ] move the `basic_*` scripts out of `tests/`, so plain `pytest` is safe
- [ ] let `resume` take input from a person
- [ ] check invoice quantities, prices and sums in Python instead of asking the model
- [ ] write a CSV row for invoices that need review
- [ ] check the types of tool arguments, not just missing ones
- [ ] keep a tool call and its result together at the edge of the 20-entry window
- [ ] don't save a memory file for a run that fails
- [ ] streaming
- [ ] make `runtime/main.py` and `tests/basic_dummy_test.py` work on a fresh clone (they load a memory that isn't in the repo, so use `Memory.create()` for now)
