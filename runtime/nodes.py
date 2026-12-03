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
        if reply["text"] or not reply["tool_calls"]:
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


class Paused:
    """Returned instead of an answer when a run stops at a PauseNode."""
    def __init__(self, run_id, next_node):
        self.run_id = run_id
        self.next_node = next_node

    def __repr__(self):
        return f"Paused(run_id={self.run_id!r}, next={self.next_node!r})"


class AgentNode(Node):
    def __init__(self, name, spine, input_key, output_key, next=None):
        super().__init__(name, next)
        self.spine = spine
        self.input_key = input_key
        self.output_key = output_key

    def run(self, state):
        task = state[self.input_key]
        inner_run = state.pop("_inner_run", None)
        updates = state.pop("_inner_updates", None)
        if inner_run:
            result = self.spine.resume(inner_run, updates, keep=True)
        else:
            result = self.spine.run(task)
        if isinstance(result, Paused):
            state["_inner_run"] = result.run_id  # the spine pauses the outer run too
            return state
        state[self.output_key] = result
        state["memory"].add({"agent": self.name, "task": task, "result": result}, type="agent_result")
        return state


class PauseNode(Node):
    # This node only sets a flag. The actual pause is handled by the spine.
    def __init__(self, name, next=None):
        super().__init__(name, next)

    def run(self, state):
        state["_pause"] = True
        print(f"[pause] Pausing at node: {self.name}")
        return state
