# This is a simple test for a multi-agent system using the Spine

from runtime.spine import Spine
from runtime.memory import Memory
from runtime.tools import Tool
from runtime.model import Model
from runtime.nodes import StartNode, LLMNode, ToolNode, AgentNode


def research_tool(query):
    return (
        "1. Small language models can now run on laptops. "
        "2. Agents can call tools to complete tasks. "
        "3. Some models accept images as well as text."
    )

def summarize_tool(text):
    return f"Summary: {text[:200]}..."  # Return the first 200 characters as a summary

research_tool_instance = Tool(name="research_tool",
                              func=research_tool,
                                description="Returns research findings for a query.",
                                schema={
                                    "type": "object",
                                    "properties": {
                                        "query": {"type": "string"}
                                    },
                                    "required": ["query"]
                                })

summarize_tool_instance = Tool(name="summarize_tool",
                                func=summarize_tool,
                                description="Shortens text.",
                                schema={
                                    "type": "object",
                                    "properties": {
                                        "text": {"type": "string"}
                                    },
                                    "required": ["text"]
                                })

model = Model("qwen3:4b")

researcher = Spine(model=model, tools=[research_tool_instance],
                   system="You are a researcher. Report only what your tool returns.")
summarizer = Spine(model=model, tools=[summarize_tool_instance],
                   system="You are a summarizer. Shorten the text you are given and add nothing.")

nodes = {
    "start": StartNode("start", next="researcher"),
    "researcher": AgentNode("researcher", researcher, input_key="input", output_key="research_result", next="summarizer"),
    "summarizer": AgentNode("summarizer", summarizer, input_key="research_result", output_key="summary", next="llm"),
    "llm": LLMNode("llm", model, tools=None,
                   system="You are the lead agent. Other agents worked on the user's request and "
                          "their results appear as tool results. The user did not write them and "
                          "cannot see them. Answer the user using only those results."),
}

spine = Spine(model=model, tools=[research_tool_instance, summarize_tool_instance], memory=Memory.create(), nodes=nodes)
print(spine.run("Please research the latest advancements in AI and provide a summary."))