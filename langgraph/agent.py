"""A LangGraph agent that uses the TomTom MCP Server as its location tools.

Run all three example tasks:   python agent.py
Ask your own question:         python agent.py "How far is Pasadena from Santa Monica?"
"""

import asyncio
import os
import sys

from dotenv import find_dotenv, load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_openai import ChatOpenAI
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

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


def mcp_server():
    """Hosted TomTom MCP server (default) or a local one started with npx."""
    api_key = os.environ["TOMTOM_API_KEY"]
    if os.getenv("TOMTOM_MCP_MODE", "remote") == "local":
        return {
            "transport": "stdio",
            "command": "npx",
            "args": ["-y", "@tomtom-org/tomtom-mcp@latest"],
            "env": {**os.environ, "TOMTOM_API_KEY": api_key, "MCP_APPS": "false"},
        }
    return {
        "transport": "streamable_http",
        "url": os.getenv("TOMTOM_MCP_URL", "https://mcp.tomtom.com/maps?apps=false"),
        "headers": {"tomtom-api-key": api_key},
    }


def build_graph(tools):
    """Two nodes: the model decides, the tool node runs the tool calls, repeat until done."""
    llm = ChatOpenAI(
        model=os.getenv("LLM_MODEL", "Qwen/Qwen3.8-27B"),
        base_url=os.getenv("LLM_BASE_URL", "https://router.huggingface.co/v1"),
        api_key=os.getenv("LLM_API_KEY") or os.getenv("HF_TOKEN"),
    ).bind_tools(tools)

    def call_model(state: MessagesState):
        return {"messages": [llm.invoke([("system", INSTRUCTIONS), *state["messages"]])]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", call_model)
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition)
    graph.add_edge("tools", "model")
    return graph.compile()


async def main():
    client = MultiServerMCPClient({"tomtom": mcp_server()})
    # One session for the whole run, so a local server is started only once.
    async with client.session("tomtom") as session:
        agent = build_graph(await load_mcp_tools(session))
        for task in sys.argv[1:] or TASKS:
            print(f"\n### Task: {task}")
            result = await agent.ainvoke({"messages": [("user", task)]}, {"recursion_limit": 20})
            for message in result["messages"]:
                for call in getattr(message, "tool_calls", []):
                    print(f"  tool call: {call['name']} {call['args']}")
            print(f"\n### Answer: {result['messages'][-1].content.strip()}")


if __name__ == "__main__":
    asyncio.run(main())
