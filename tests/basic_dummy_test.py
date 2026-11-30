from runtime.spine import Spine
from runtime.memory import Memory
from runtime.tools import Tool
from runtime.model import Model


def dummy_tool_function():
    return "Dummy tool executed successfully."

def add_two_numbers(a, b):
    return a + b

add_two_numbers_tool = Tool(name="add_two_numbers", 
                            func=add_two_numbers,
                            description="Add two numbers together.",
                            schema=
                            {
                                "type": "object",
                                "properties": {
                                    "a": {"type": "number"},
                                    "b": {"type": "number"}
                                },
                                "required": ["a", "b"]
                            }
)

dummy_tool = Tool(name="dummy_tool", func=dummy_tool_function,
                  description="A dummy tool for testing. Call it when asked to test tools.")

spine = Spine(model=Model("qwen3:4b"), tools=[dummy_tool, add_two_numbers_tool], memory = Memory.load("824e0c22-dbfb-4bb1-9db5-1da345b8b935"))
print(spine.run("Hello, what was the last tool call? and what is 234 + 456? use the tool to calculate the sum."))

