import sys

from runtime.memory import Memory
from runtime.model import Model
from runtime.nodes import LLMNode, StartNode, ToolNode
from runtime.spine import Spine
from runtime.mcp_tools import MCP


server = MCP(sys.executable, args=["-m", "examples.demo_mcp_server"], allow={"add", "echo", "multiply"}, prefix="mcp")
tools = server.tools()

model = Model("qwen3:4b")

nodes = {
    "start": StartNode("start", next="llm"),
    "llm": LLMNode("llm", model, tools=tools,
                   next=lambda s: "tools" if s["reply"]["tool_calls"] else None,
                   system="You are a tool-using agent. Use the tools to answer the user."),
    "tools": ToolNode("tools", tools, next="llm"),
}

spine = Spine(memory=Memory.create(), nodes=nodes)
print(spine.run("What is 12 times 7, plus 5?"))
