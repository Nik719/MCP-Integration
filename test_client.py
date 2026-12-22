import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def main():
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(Path(__file__).with_name("filesystem_mcp_server.py"))],
    )
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            print("Available tools:", [t.name for t in tools.tools])

            resources = await session.list_resources()
            print("Available resources:", [str(r.uri) for r in resources.resources])

            templates = await session.list_resource_templates()
            print("Resource templates:", [t.uriTemplate for t in templates.resourceTemplates])

            result = await session.read_resource("config://server")
            print("config://server:", result.contents[0].text)

            result = await session.call_tool("list_files", {"directory": ".", "extension": None})
            print("list_files:", result.content)

            result = await session.call_tool("read_file", {"text_file": "jd_01.txt"})
            print("read_file:", result.content)

            result = await session.call_tool("batch_process", {"filenames": ["jd_01.txt", "missing.txt"]})
            print("batch_process:", result.content)

            result = await session.call_tool("watch_directory", {"directory": "."})
            print("watch_directory:", result.content)

            result = await session.call_tool("read_file", {"text_file": "../README.md"})
            print("read_file outside the sandbox: isError =", result.isError, result.structuredContent)

if __name__ == "__main__":
    asyncio.run(main())
