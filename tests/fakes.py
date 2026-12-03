import pytest


# Fake model for the tests. It plays back the replies we give it,
# and keeps what each generate() call got in `calls`.
class FakeModel:
    def __init__(self, replies):
        self._replies = iter(replies)
        self.calls = []

    def generate(self, memory_entries, tools, system=None):
        self.calls.append({
            "entries": seen(memory_entries),
            "tools": [t.name for t in tools],
            "system": system,
        })
        try:
            return next(self._replies)
        except StopIteration:
            pytest.fail(f"FakeModel ran out of replies on call {len(self.calls)}")


def says(text):
    return {"text": text, "tool_calls": []}


def calls_tool(name, **args):
    return {"text": "", "tool_calls": [{"name": name, "args": args}]}


# memory entries as (type, content), without the timestamps
def seen(entries):
    return [(e["type"], e["content"]) for e in entries]
