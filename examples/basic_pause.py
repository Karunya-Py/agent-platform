from runtime.memory import Memory
from runtime.nodes import Node, StartNode, PauseNode
from runtime.spine import Spine, Paused


# marks that it ran, so we can see if it ran before or after the pause
class MarkNode(Node):
    def run(self, state):
        state["after_ran"] = True
        return state


nodes = {
    "start": StartNode("start", next="pause"),
    "pause": PauseNode("pause", next="after"),
    "after": MarkNode("after", next=None),
}
spine = Spine(memory=Memory.create(), nodes=nodes, output_key="after_ran")

result = spine.run("hello")
print(result)                         # Paused(run_id='...', next='after')
assert isinstance(result, Paused)     # it stopped
assert result.next_node == "after"    # and knows where to continue

print(spine.resume(result.run_id))    # True: "after" ran only now
