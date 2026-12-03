# spine.py
import json
import os
import uuid

from .memory import Memory
from .nodes import LLMNode, Paused, StartNode, ToolNode

RUNS_DIR = "runs"  # Directory to store run states


class Spine:
    def __init__(self, model=None, tools=None, memory=None, max_steps=20,
                 nodes=None, start="start", output_key=None, system=None):
        if nodes is not None and (model is not None or tools or system is not None):
            raise ValueError("Pass either nodes, or model/tools/system for the default loop, not both. "
                             "With nodes, give the model and tools to the nodes themselves.")
        self.memory = memory if memory is not None else Memory.create()
        self.max_steps = max_steps
        self.output_key = output_key          # e.g. "draft"; None = use the LLM reply
        tools = tools or []

        if nodes is not None:
            self.nodes = nodes
            self.start = start
        else:
            self.nodes = {
                "start": StartNode("start", next="llm"),
                "llm": LLMNode("llm", model, tools,
                               next=lambda s: "tools" if s["reply"]["tool_calls"] else None,
                               system=system),
                "tools": ToolNode("tools", tools, next="llm"),
            }
            self.start = "start"
        self._check_graph()

    def _check_graph(self):
        # only fixed names can be checked here, a function picks its node while the run is going
        if self.start not in self.nodes:
            raise ValueError(f"Start node '{self.start}' not found in spine")
        for name, node in self.nodes.items():
            if isinstance(node.next, str) and node.next not in self.nodes:
                raise ValueError(f"Node '{name}' points to '{node.next}', which is not in the spine")

    def run(self, user_input):
        self.memory.add(user_input, type="user")
        state = {"memory": self.memory, "reply": None, "input": user_input}
        return self._walk(self.start, state)

    def resume(self, run_id, updates=None, keep=False):
        path = os.path.join(RUNS_DIR, f"{run_id}.json")
        with open(path) as f:
            saved = json.load(f)
        state = saved["state"]
        state["memory"] = Memory.load(saved["memory_id"], saved.get("store"))
        if updates:
            if "_inner_run" in state:                # the pause was inside an agent, so the answer goes there
                state["_inner_updates"] = updates
            else:
                state.update(updates)
        if saved["current"] is None:                 # the pause was the last node
            result = self._result(state)
        else:
            result = self._walk(saved["current"], state)   # the next node comes from the file
        if not keep:
            self._discard(run_id)                    # only now, so a failed run can be resumed again
        return result

    def _discard(self, run_id):
        path = os.path.join(RUNS_DIR, f"{run_id}.json")
        with open(path) as f:
            inner_run = json.load(f)["state"].get("_inner_run")
        os.remove(path)
        if inner_run:
            self._discard(inner_run)

    def _walk(self, current, state):
        for _ in range(self.max_steps):
            if current not in self.nodes:
                raise KeyError(f"Node '{current}' not found in spine")
            node = self.nodes[current]
            state = node.run(state)
            if "_inner_run" in state:                # an AgentNode paused, so come back to it
                return self._save(current, state)
            # route returns the name of the next node, or None if this is the end
            current = node.route(state)
            if state.pop("_pause", False):
                return self._save(current, state)
            if current is None:
                return self._result(state)
        raise RuntimeError(f"Step limit reached ({self.max_steps})")

    def _save(self, current, state):
        run_id = uuid.uuid4().hex
        data = {k: v for k, v in state.items() if k != "memory"}
        # Serialize before opening the file, so a failure doesn't leave a broken one.
        text = json.dumps({"current": current,
                           "memory_id": state["memory"].id,
                           "store": str(state["memory"].store),
                           "state": data}, indent=2)
        os.makedirs(RUNS_DIR, exist_ok=True)
        with open(os.path.join(RUNS_DIR, f"{run_id}.json"), "w") as f:
            f.write(text)
        return Paused(run_id, current)

    def _result(self, state):
        if self.output_key is not None:
            return state[self.output_key]
        return state["reply"]["text"] if state["reply"] else None
