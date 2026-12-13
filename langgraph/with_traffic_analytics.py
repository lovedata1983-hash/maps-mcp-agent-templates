"""The LangGraph agent with a second MCP server, the TomTom Traffic Analytics MCP Server, for live traffic flow.

Only the Live Traffic tools are loaded, because they work with a normal TomTom API key.
The other Traffic Analytics tools need a TomTom MOVE Portal key (TOMTOM_MOVE_PORTAL_KEY).
Needs Node.js 22.12 or later, since the Traffic Analytics server runs locally with npx.

Run:   python with_traffic_analytics.py
"""

import asyncio
import os
import sys

from agent import build_graph, mcp_server
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

LIVE_TRAFFIC_TOOLS = {"tomtom-traffic-flow-segment", "tomtom-traffic-incidents"}

TASK = (
    "What is the current traffic speed in mph on the road at latitude 34.0480, longitude -118.2620 "
    "in downtown Los Angeles, and how does it compare with the free-flow speed?"
)


async def main():
    client = MultiServerMCPClient(
        {
            "maps": mcp_server(),
            "traffic": {
                "transport": "stdio",
                "command": "npx",
                "args": ["-y", "@tomtom-org/tomtom-traffic-analytics-mcp"],
                "env": {**os.environ, "USE_STDIO": "true"},
            },
        }
    )
    async with client.session("maps") as maps, client.session("traffic") as traffic:
        traffic_tools = [tool for tool in await load_mcp_tools(traffic) if tool.name in LIVE_TRAFFIC_TOOLS]
        agent = build_graph(await load_mcp_tools(maps) + traffic_tools)
        task = " ".join(sys.argv[1:]) or TASK
        print(f"\n### Task: {task}")
        result = await agent.ainvoke({"messages": [("user", task)]}, {"recursion_limit": 20})
        for message in result["messages"]:
            for call in getattr(message, "tool_calls", []):
                print(f"  tool call: {call['name']} {call['args']}")
        print(f"\n### Answer: {result['messages'][-1].content.strip()}")


if __name__ == "__main__":
    asyncio.run(main())
