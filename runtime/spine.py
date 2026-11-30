# spine.py
from .memory import Memory
from .nodes import LLMNode, StartNode, ToolNode


class Spine:
    def __init__(self, model=None, tools=None, memory=None, max_steps=20,
                 nodes=None, start="start", output_key=None, system=None):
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

    def run(self, user_input):
        self.memory.add(user_input, type="user")
        state = {"memory": self.memory, "reply": None, "input": user_input}
        
        current = self.start
        for _ in range(self.max_steps):
            if current not in self.nodes:
                raise KeyError(f"Node '{current}' not found in spine")
            node = self.nodes[current]
            state = node.run(state)
            current = node.route(state)
            if current is None:
                return self._result(state)

        raise RuntimeError(f"Step limit reached ({self.max_steps})")

    def _result(self, state):
        if self.output_key is not None:
            return state[self.output_key]
        return state["reply"]["text"] if state["reply"] else None