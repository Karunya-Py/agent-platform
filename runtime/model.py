# This is the model class, we will be using ollama as the model provider.
# That means we will be doing local inference with the ollama model.

import logging

import httpx
import ollama

# ollama talks to the server through httpx, which logs every request if logging is on
logging.getLogger("httpx").setLevel(logging.WARNING)


class Model:
    def __init__(self, model_name):
        if ":" not in model_name:
            model_name += ":latest"
        try:
            available = [m.model for m in ollama.list().models]
        except (ConnectionError, httpx.HTTPError):
            raise RuntimeError("Can't reach Ollama. Is it running? Start the app or run `ollama serve`.") from None
        if model_name not in available:
            raise ValueError(f"Model {model_name} not found. Available models: {', '.join(available)}")
        self.model_name = model_name

    def generate(self, memory_entries, tools, system=None):
        messages = [{"role": "system", "content": system}] if system else []
        last_call = None
        for entry in memory_entries:
            if entry["type"] == "user":
                messages.append({"role": "user", "content": entry["content"]})
            elif entry["type"] == "agent_result":
                # Sent as a tool call and its result, so the model knows the
                # user didn't write it.
                r = entry["content"]
                messages.append({"role": "assistant", "content": "", "tool_calls": [
                    {"function": {"name": r["agent"], "arguments": {"task": r["task"]}}}
                ]})
                messages.append({"role": "tool", "tool_name": r["agent"], "content": str(r["result"])})
            elif entry["type"] == "assistant":
                messages.append({"role": "assistant", "content": entry["content"]})
            elif entry["type"] == "tool_call":
                call = entry["content"]
                last_call = call["name"]
                tool_call = {"function": {"name": call["name"], "arguments": call["args"]}}
                # if the model said something before calling the tool, keep it in the same message
                if messages and messages[-1]["role"] == "assistant" and "tool_calls" not in messages[-1]:
                    messages[-1]["tool_calls"] = [tool_call]
                else:
                    messages.append({"role": "assistant", "content": "", "tool_calls": [tool_call]})
            elif entry["type"] == "tool_result":
                messages.append({"role": "tool", "tool_name": last_call, "content": str(entry["content"])})

        tool_specs = [
            {"type": "function", "function": {
                "name": t.name,
                "description": t.description or "",
                "parameters": t.schema,
            }}
            for t in tools
        ]

        response = ollama.chat(model=self.model_name, messages=messages, tools=tool_specs)

        return {
            "text": response.message.content or "",
            "tool_calls": [
                {"name": tc.function.name, "args": dict(tc.function.arguments)}
                for tc in (response.message.tool_calls or [])
            ],
        }
