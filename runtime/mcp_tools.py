# This is the MCP class, so if you ever want to use a premade tool server you can load it 
# in the form of a MCP object and use it

import asyncio
import os
from contextlib import asynccontextmanager

from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client

from .tools import Tool


class MCP:
    # the server's own logs go to `log`, pass log=sys.stderr to see them
    def __init__(self, command, args=None, env=None, prefix=None, allow=None, log=os.devnull):
        self.command = " ".join([command, *(args or [])])
        self.params = StdioServerParameters(command=command, args=args or [], env=env)
        self.prefix = prefix
        self.allow = set(allow) if allow is not None else None
        self.log = log

    @asynccontextmanager
    async def _client(self):
        if isinstance(self.log, str):
            with open(self.log, "a") as errlog:
                async with Client(stdio_client(self.params, errlog=errlog)) as client:
                    yield client
        else:
            async with Client(stdio_client(self.params, errlog=self.log)) as client:
                yield client

    def tools(self):
        try:
            listed = asyncio.run(self._list_tools())
        except Exception as e:
            raise RuntimeError(f"Could not start the MCP server {self.command!r} ({type(e).__name__}: {e})") from None
        if self.allow is not None:
            unknown = self.allow - {t.name for t in listed}
            if unknown:
                raise ValueError(f"Server has no tools named {sorted(unknown)}")
            listed = [t for t in listed if t.name in self.allow]
        return [self.to_tool(t) for t in listed]

    async def _list_tools(self):
        tools, cursor = [], None
        async with self._client() as client:
            while True:
                page = await client.list_tools(cursor=cursor)
                tools.extend(page.tools)
                cursor = page.next_cursor
                if cursor is None:
                    return tools

    def to_tool(self, mcp_tool):
        original = mcp_tool.name
        def func(**args):
            return self.run(original, args)

        return Tool(
            name=f"{self.prefix}_{original}" if self.prefix else original,
            func=func,
            description=mcp_tool.description or "",
            schema=mcp_tool.input_schema,
        )

    def run(self, name, args=None):
        try:
            result = asyncio.run(self._call_tool(name, args or {}))
        except Exception as e:
            return f"Error from {name}: could not reach the MCP server ({type(e).__name__}: {e})"
        text = self._content_to_text(result.content)
        return f"Error from {name}: {text}" if result.is_error else text

    async def _call_tool(self, name, args):
        async with self._client() as client:
            return await client.call_tool(name, args)

    @staticmethod
    def _content_to_text(content):
        parts = []
        for block in content:
            if block.type == "text":
                parts.append(block.text)
            elif block.type in ("image", "audio"):
                parts.append(f"[{block.type}: {block.mime_type}]")
            elif block.type == "resource_link":
                parts.append(f"[link: {block.name} {block.uri}]")
            elif block.type == "resource":
                parts.append(getattr(block.resource, "text", None) or f"[file: {block.resource.uri}]")
            else:
                parts.append(f"[{block.type}]")
        return "\n".join(parts)
