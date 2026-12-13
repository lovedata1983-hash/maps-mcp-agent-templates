"""An OpenAI Agents SDK agent that uses the TomTom MCP Server as its location tools.

The model can be any OpenAI-compatible chat completions endpoint, set with LLM_BASE_URL.

Run all three example tasks:   python agent.py
Ask your own question:         python agent.py "How far is Pasadena from Santa Monica?"
"""

import asyncio
import os
import sys

from agents import Agent, OpenAIChatCompletionsModel, Runner, set_tracing_disabled
from agents.items import ToolCallItem
from agents.mcp import MCPServerStdio, MCPServerStreamableHttp
from dotenv import find_dotenv, load_dotenv
from openai import AsyncOpenAI

load_dotenv(find_dotenv(usecwd=True))

# Tracing uploads to OpenAI by default. Off, so no OpenAI account is needed.
set_tracing_disabled(True)

TASKS = [
    "Geocode 200 N Spring St, Los Angeles, CA 90012. Give the full address and the latitude and longitude.",
    "Plan a driving route from Union Station (800 N Alameda St, Los Angeles) to LAX airport "
    "with live traffic. Give the distance in miles, the travel time and the traffic delay.",
    "Find up to 5 EV charging stations within 1 mile of latitude 34.0430, longitude -118.2673 "
    "(Crypto.com Arena, Los Angeles). For each give the name, the address and the distance in miles.",
]

INSTRUCTIONS = (
    "You are a location assistant. Use the TomTom tools for every location fact. "
    "Never guess coordinates. Tools take positions as [longitude, latitude]. "
    "Answer in US units: miles and mph. Convert meters and seconds yourself. Keep answers short."
)


def mcp_server():
    """Hosted TomTom MCP server (default) or a local one started with npx."""
    api_key = os.environ["TOMTOM_API_KEY"]
    if os.getenv("TOMTOM_MCP_MODE", "remote") == "local":
        return MCPServerStdio(
            name="tomtom",
            params={
                "command": "npx",
                "args": ["-y", "@tomtom-org/tomtom-mcp@latest"],
                "env": {**os.environ, "TOMTOM_API_KEY": api_key, "MCP_APPS": "false"},
            },
            cache_tools_list=True,
            client_session_timeout_seconds=60,
        )
    return MCPServerStreamableHttp(
        name="tomtom",
        params={
            "url": os.getenv("TOMTOM_MCP_URL", "https://mcp.tomtom.com/maps?apps=false"),
            "headers": {"tomtom-api-key": api_key},
        },
        cache_tools_list=True,
        client_session_timeout_seconds=60,
    )


async def main():
    model = OpenAIChatCompletionsModel(
        model=os.getenv("LLM_MODEL", "Qwen/Qwen3.8-27B"),
        openai_client=AsyncOpenAI(
            base_url=os.getenv("LLM_BASE_URL", "https://router.huggingface.co/v1"),
            api_key=os.getenv("LLM_API_KEY") or os.getenv("HF_TOKEN"),
        ),
    )
    async with mcp_server() as tomtom:
        agent = Agent(name="Location assistant", instructions=INSTRUCTIONS, model=model, mcp_servers=[tomtom])
        for task in sys.argv[1:] or TASKS:
            print(f"\n### Task: {task}")
            result = await Runner.run(agent, task, max_turns=10)
            for item in result.new_items:
                if isinstance(item, ToolCallItem):
                    print(f"  tool call: {item.raw_item.name} {item.raw_item.arguments}")
            print(f"\n### Answer: {result.final_output.strip()}")


if __name__ == "__main__":
    asyncio.run(main())
