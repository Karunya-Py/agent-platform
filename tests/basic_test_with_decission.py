# This is to test the new added decission node 

from runtime.spine import Spine
from runtime.memory import Memory
from runtime.tools import Tool
from runtime.model import Model
from runtime.nodes import StartNode, LLMNode, ToolNode, DecisionNode


def get_weather(location):
    # Simulate fetching weather data for the given location
    return f"The weather in {location} is sunny with a high of 25°C."

def to_farenheit(celsius):
    return (celsius * 9/5) + 32

weather_tool = Tool(name="get_weather",
                    func=get_weather,
                    description="Fetches the current weather for a given location.",
                    schema={
                        "type": "object",
                        "properties": {
                            "location": {"type": "string"}
                        },
                        "required": ["location"]
                    })

farenheit_tool = Tool(name="to_farenheit",
                      func=to_farenheit,
                      description="Converts Celsius to Fahrenheit.",
                      schema={
                          "type": "object",
                          "properties": {
                              "celsius": {"type": "number"}
                          },
                          "required": ["celsius"]
                      })


model = Model("qwen3:4b")
tools = [weather_tool, farenheit_tool]
memory = Memory.create()

def needs_tools(state):
    choice = "tools" if state["reply"]["tool_calls"] else None
    print(f"[decision] -> {choice}")
    return choice

nodes = {
    "start": StartNode("start", next="llm"),
    "llm": LLMNode("llm", model, tools, next="check"),
    "check": DecisionNode("check", needs_tools),
    "tools": ToolNode("tools", tools, next="llm"),
}

spine = Spine(model=model, memory=memory, nodes=nodes)
print(spine.run("What's the weather in Hyderabad, in Fahrenheit?"))