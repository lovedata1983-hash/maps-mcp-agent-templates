"""The raw tool-calling loop, with no agent framework: the MCP Python SDK plus an
OpenAI-compatible chat completions client. Read this one to see what the frameworks do for you.

Run all three example tasks:   python agent.py
Ask your own question:         python agent.py "How far is Pasadena from Santa Monica?"
"""

import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager

import httpx2
from dotenv import find_dotenv, load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from openai import AsyncOpenAI

load_dotenv(find_dotenv(usecwd=True))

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

MAX_TURNS = 10


@asynccontextmanager
async def mcp_session():
    """Hosted TomTom MCP server (default) or a local one started with npx."""
    api_key = os.environ["TOMTOM_API_KEY"]
    if os.getenv("TOMTOM_MCP_MODE", "remote") == "local":
        server = StdioServerParameters(
            command="npx",
            args=["-y", "@tomtom-org/tomtom-mcp@latest"],
            env={**os.environ, "TOMTOM_API_KEY": api_key, "MCP_APPS": "false"},
        )
        transport = stdio_client(server)
    else:
        url = os.getenv("TOMTOM_MCP_URL", "https://mcp.tomtom.com/maps?apps=false")
        http = httpx2.AsyncClient(headers={"tomtom-api-key": api_key}, timeout=60)
        transport = streamable_http_client(url, http_client=http)
    async with transport as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        yield session


def to_openai_tool(tool):
    """MCP tool definition -> OpenAI function-calling tool definition."""
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": tool.input_schema,
        },
    }


async def run_task(llm, session, tools, task):
    messages = [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": task}]
    for _ in range(MAX_TURNS):
        response = await llm.chat.completions.create(
            model=os.getenv("LLM_MODEL", "Qwen/Qwen3.8-27B"), messages=messages, tools=tools
        )
        message = response.choices[0].message
        if not message.tool_calls:
            return message.content
        messages.append(message.model_dump(exclude_none=True))
        # Run each tool call on the MCP server and hand the result back to the model.
        for call in message.tool_calls:
            print(f"  tool call: {call.function.name} {call.function.arguments}")
            try:
                result = await session.call_tool(
                    call.function.name, json.loads(call.function.arguments or "{}")
                )
                text = "\n".join(block.text for block in result.content if block.type == "text")
            except Exception as error:  # Let the model see the error and try again.
                text = f"Error: {error}"
            messages.append({"role": "tool", "tool_call_id": call.id, "content": text})
    return f"Stopped after {MAX_TURNS} turns without a final answer."


async def main():
    llm = AsyncOpenAI(
        base_url=os.getenv("LLM_BASE_URL", "https://router.huggingface.co/v1"),
        api_key=os.getenv("LLM_API_KEY") or os.getenv("HF_TOKEN"),
    )
    async with mcp_session() as session:
        tools = [to_openai_tool(tool) for tool in (await session.list_tools()).tools]
        for task in sys.argv[1:] or TASKS:
            print(f"\n### Task: {task}")
            answer = await run_task(llm, session, tools, task)
            print(f"\n### Answer: {answer.strip()}")


if __name__ == "__main__":
    asyncio.run(main())
