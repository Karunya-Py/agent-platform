# Spine

A small AI agent runtime in plain Python, written to learn how agents work. It has an agent loop, tools, saved memory, custom graphs, multiple agents, runs you can pause and resume, and tools from MCP servers, in about 600 lines. It doesn't use an agent framework or an API key, because models run locally through [Ollama](https://ollama.com).

This is **v1.0**, and it's finished for now. Memory management and a vector store will come in later versions, but for the moment I'm putting my time into my other project, [protein-transformer-from-scratch](https://github.com/Karunya-Py/protein-transformer-from-scratch).

This is a learning project, so expect rough edges. Use it in production at your own risk (ps make sure to msg me if u do 😆).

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
pip install -e .
ollama pull qwen3:4b
```

`pip install -e ".[invoice]"` also installs `pymupdf` for the invoice agent, and `".[dev]"` installs `pytest`.

Run the example above. The first reply can take a few minutes while the model loads.

```bash
python -m examples.basic_decision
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
6. [runtime/mcp_tools.py](runtime/mcp_tools.py) turns the tools of an MCP server into `Tool` objects.

The scripts in [examples/](examples) show one feature each.

## Graphs

An agent is a dictionary of nodes. Each node does its work, then names the node that runs next.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/graph-dark.svg">
  <img src="docs/graph-light.svg" width="100%" alt="Each line of a nodes dictionary beside the node it creates. start goes to llm and llm goes to check. check goes to tools, or stops if needs_tools returns None. tools goes back to llm.">
</picture>

`next` can be a node's name, a function that picks one from `state`, or `None` to stop. Pass your dictionary as `Spine(nodes=nodes)`. Without one, you get this same loop with the check built into `llm`. The full version is in [examples/basic_decision.py](examples/basic_decision.py).

The spine checks every fixed `next` name when you build it, so a typo fails straight away instead of halfway through a run. Pass either `nodes`, or `model` and `tools` for the default loop. Passing both raises an error, because with `nodes` the model and tools belong to the nodes.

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

The hard part is telling each model where a message came from. This is a real run of [examples/basic_multiagent.py](examples/basic_multiagent.py). Follow the same text across the 21 s row:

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

`run` returns a `Paused` object instead of an answer. The state, the memory ID and the next node are saved to `runs/<run_id>.json`, in the folder you ran from. To resume in another process, build the same graph there, keep the `run_id` and run from the same folder. [examples/basic_pause.py](examples/basic_pause.py) is a short example that needs no model.

A person can answer the pause. `updates` goes into `state` before the run goes on:

```python
spine.resume(paused.run_id, updates={"approved": True, "note": "fine by me"})
```

`resume` starts a fresh step count. It deletes the saved file only when it finishes or pauses again, so a run that fails can be resumed again. Every step after the pause then runs a second time, including its tools and memory entries.

A pause inside an `AgentNode`'s inner spine pauses the outer run too. Resume the outer run and the inner one continues where it stopped, and `updates` go to the inner run, since that's where the question was asked.

Everything in `state` must be JSON-serializable, or the run fails with `TypeError` at the pause.

## MCP tools

An `MCP` object starts an [MCP](https://modelcontextprotocol.io) server and gives you its tools as normal `Tool` objects, so anything that takes tools takes these too.

```python
import sys
from runtime.mcp_tools import MCP

server = MCP(sys.executable, args=["-m", "examples.demo_mcp_server"],
             prefix="mcp", allow={"add", "multiply"})
tools = server.tools()          # mcp_add, mcp_multiply
spine = Spine(model=model, tools=tools)
```

- `prefix` goes in front of every name, so two servers can both have a `search` tool.
- `allow` keeps only the tools you name. A name the server doesn't have raises an error, so a typo doesn't quietly drop a tool.
- If a tool fails, or the server can't be reached during a call, the model gets the error as the tool result and the run goes on. A server that can't start at all raises `RuntimeError` when you call `tools()`.
- The server's own logs go nowhere by default. Pass `log=sys.stderr` to see them.

Every call starts the server, makes one request and stops it again. That's slow for a busy agent, but there's nothing to clean up. [examples/basic_mcp.py](examples/basic_mcp.py) runs a model with the tools of [examples/demo_mcp_server.py](examples/demo_mcp_server.py).

## Invoice agent

[trial-case/invoice-processing.py](trial-case/invoice-processing.py) is the real agent built on the runtime, and it uses every part of it. It reads an invoice PDF, checks it against the purchase order, waits for a person to approve or reject it, writes to the vendor and records the result. The invoices, companies, people and tax IDs are made up.

1. `extractor` (agent, local tools) finds the PDF, reads it and replies with JSON.
2. `check_fields` (decision) looks for missing fields. If there are any it sends the run back to `extractor`, up to three tries in total, then sends it to review as `NEEDS REVIEW`.
3. `check_order` (plain Python) gets the purchase order from the ERP's MCP server and checks every quantity, rate and sum.
4. `review` (pause) stops the run. A person reads the check and resumes it with `--approve` or `--reject` and a note, from any terminal.
5. `writer` (agent, MCP tool) looks up the vendor's contact in the ERP and writes them a short email about the decision.
6. `record` (plain Python) writes the row to [invoice-register.csv](trial-case/invoice-register.csv) through the ERP's MCP server.

The ERP is [trial-case/erp_server.py](trial-case/erp_server.py), a small MCP server with three tools: `get_purchase_order`, `get_vendor_contact` and `record_invoice`. The model never decides whether an invoice is right. It only reads the PDF and writes the email, and the status in the register comes from the Python check and the person.

```bash
pip install -e ".[invoice]"
python -m trial-case.invoice-processing ZP-26-0093
# ... [pause] Pausing at node: review
# Waiting for review. Run id: fa677c27...
python -m trial-case.invoice-processing --resume fa677c27... --reject --note "We ordered 40 drums at 1,180."
```

All four samples, run with `qwen3:4b`:

| Invoice | Order | Python check | What it found | Reviewer | Time |
| --- | --- | --- | --- | --- | --- |
| INV-2026-0417 | PO-7731 | VALID | every line matches the order | approved | 64 s + 22 s |
| ZP-26-0093 | PO-7745 | INVALID | 46 drums at 1,240, but the order says 40 at 1,180 | rejected | 70 s + 29 s |
| RIG-4471 | PO-7752 | INVALID | 31 × 2,800 is 86,800, not 96,800 | rejected | 54 s + 28 s |
| LS-1182 | none | INVALID | the invoice has no PO number | rejected | 62 s + 24 s |

The times are the run up to the pause, then the resume. Each email went to the right contact from the ERP. The rows, with the emails, are in [invoice-register.csv](trial-case/invoice-register.csv). [validated-invoices.csv](trial-case/validated-invoices.csv) has the two runs from v0.3, when the model gave the verdict itself.

## Tests

[tests/test_spine.py](tests/test_spine.py) covers the loop with a fake model, [tests/test_pause.py](tests/test_pause.py) covers pausing and resuming with no model, and [tests/test_mcp.py](tests/test_mcp.py) runs the demo MCP server for real with a fake model. None of them need Ollama. The 28 tests take about 30 seconds, mostly starting MCP servers.

```bash
pip install -e ".[dev]"
pytest
```

## Design decisions

- **Sync, not async.** A run is one step after another, so plain function calls are easier to read and debug. The MCP library is async, and `mcp_tools.py` keeps that inside with `asyncio.run`.
- **Data in files, references in state.** Memory lives in its own JSON file and a paused run saves only the memory's ID. `state` stays small and JSON-only, which is what makes a run resumable from another process.
- **Nodes ask, the Spine acts.** A `PauseNode` only sets a flag, an `AgentNode` only reports that its inner run paused, and an LLM only asks for tools. The spine does the saving, and the tool node does the running.

## Not included, on purpose

- No cloud models or API keys. Everything runs on Ollama.
- No streaming, no async API, no parallel nodes.
- No type checking of tool arguments beyond the schema's `required` list.
- No plugin system or config files. A graph is a Python dictionary.
- No retries or timeouts around the model. If Ollama fails, the run fails, and a paused run can be resumed.

## After 1.0

Not in this version, and maybe later:

- memory management: summarising old entries and keeping a tool call with its result at the edge of the window
- a vector store, to search memory by meaning instead of by substring
- a trace of every step, and a viewer for it



## Notes to self

- A step limit has an off-by-one waiting in it. My first loop lost the answer if the run finished on its last step.
- Without a schema, the model isn't told what arguments a tool takes.
- qwen3 drops messages with a role it doesn't know, and nothing warns you.
- `python file.py` and `python -m package.module` put different folders on the import path.
- A model that reads numbers off an invoice will sometimes fix them for you. Ask it to copy them as printed and check the maths in code.

## Todo

- [x] real tests with asserts
- [x] move the `basic_*` scripts out of `tests/`, so plain `pytest` is safe
- [x] let `resume` take input from a person
- [x] check invoice quantities, prices and sums in Python instead of asking the model
- [x] write a CSV row for invoices that need review
- [x] tools from MCP servers
- [ ] check the types of tool arguments, not just missing ones
- [ ] keep a tool call and its result together at the edge of the 20-entry window
- [ ] don't save a memory file for a run that fails
- [ ] streaming
