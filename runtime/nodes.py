# Nodes are the steps the agent can take. Each one reads/updates shared state
# and says which node runs next. `next` being a callable is what allows
# branching and looping (e.g. LLM -> tools -> LLM).

class Node:
    def __init__(self, name, next=None):
        self.name = name
        self.next = next  # None (end), "node_name", or callable(state) -> name

    def run(self, state):
        raise NotImplementedError

    def route(self, state):
        return self.next(state) if callable(self.next) else self.next


class LLMNode(Node):
    def __init__(self, name, model, tools, next=None, system=None):
        super().__init__(name, next)
        self.model = model
        self.tools = list(tools or [])
        self.system = system

    def run(self, state):
        reply = self.model.generate(state["memory"].recent(20), self.tools, self.system)
        state["reply"] = reply
        if not reply["tool_calls"]:
            state["memory"].add(reply["text"], type="assistant")
        return state


class ToolNode(Node):
    def __init__(self, name, tools, next=None):
        super().__init__(name, next)
        self.tools = {t.name: t for t in tools}

    def run(self, state):
        for call in state["reply"]["tool_calls"]:
            state["memory"].add(call, type="tool_call")
            tool = self.tools.get(call["name"])
            result = tool.run(call["args"]) if tool else f"Unknown tool: {call['name']}"
            state["memory"].add(result, type="tool_result")
        return state

class DecisionNode(Node):
    def __init__(self, name, decision_func, next=None):
        super().__init__(name, next or (lambda s: s["decision"]))
        self.decision_func = decision_func

    def run(self, state):
        decision = self.decision_func(state)
        state["decision"] = decision
        return state
    
class StartNode(Node):
    def __init__(self, name, next=None):
        super().__init__(name, next)

    def run(self, state):
        return state
    
class AgentNode(Node):
    def __init__(self, name, spine,input_key,output_key,next=None):
        super().__init__(name, next)
        self.spine = spine
        self.input_key = input_key
        self.output_key = output_key
    
    def run(self, state):
        task = state[self.input_key]
        result = self.spine.run(task)
        state[self.output_key] = result
        state["memory"].add({"agent": self.name, "task": task, "result": result}, type="agent_result")
        return state