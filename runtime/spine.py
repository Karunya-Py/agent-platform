# This will be the spine of the whole AI system. 
# This is the skeleton that holds everything from tool calls to previous memory. 
# This is the main entry point for the AI system and will be responsible for 
# orchestrating all the different components.

from .memory import Memory
from .nodes import LLMNode, StartNode, ToolNode


class Spine:
    def __init__(self, model, tools=None, memory=None, max_steps=20, nodes=None):
        self.memory = memory if memory is not None else Memory.create()
        self.max_steps = max_steps
        tools = tools or []

        if nodes is not None:
            self.nodes = nodes
        else:
            self.nodes = {
                "start": StartNode("start", next="llm"),
                "llm": LLMNode("llm", model, tools,
                               next=lambda s: "tools" if s["reply"]["tool_calls"] else None),
                "tools": ToolNode("tools", tools, next="llm"),
            }
        self.start = "start"

    def run(self, user_input):
        self.memory.add(user_input, type="user")
        state = {"memory": self.memory, "reply": None}

        current = self.start
        for _ in range(self.max_steps):
            if current not in self.nodes:
                return f"Error: Node '{current}' not found in spine."
            node = self.nodes[current]
            state = node.run(state)
            current = node.route(state)
            if current is None:
                return state["reply"]["text"] if state["reply"] else "No reply generated."

        return "Stopped: step limit reached"