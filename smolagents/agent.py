"""A smolagents agent that uses the TomTom MCP Server as its location tools.

Run all three example tasks:   python agent.py
Ask your own question:         python agent.py "How far is Pasadena from Santa Monica?"
"""

import os
import sys

from dotenv import find_dotenv, load_dotenv
from mcp import StdioServerParameters
from smolagents import MCPClient, OpenAIModel, ToolCallingAgent

load_dotenv(find_dotenv(usecwd=True))

TASKS = [
    "Geocode 200 N Spring St, Los Angeles, CA 90012. Give the full address and the latitude and longitude.",
    "Plan a driving route from Union Station (800 N Alameda St, Los Angeles) to LAX airport "
    "with live traffic. Give the distance in miles, the travel time and the traffic delay.",
    "Find up to 5 EV charging stations within 1 mile of latitude 34.0430, longitude -118.2673 "
    "(Crypto.com Arena, Los Angeles). For each give the name, the address and the distance in miles.",
]

INSTRUCTIONS = (
    "Use the TomTom tools for every location fact. Never guess coordinates. "
    "Tools take positions as [longitude, latitude]. "
    "Answer in US units: miles and mph. Convert meters and seconds yourself. Keep answers short."
)


def mcp_server():
    """Hosted TomTom MCP server (default) or a local one started with npx."""
    api_key = os.environ["TOMTOM_API_KEY"]
    if os.getenv("TOMTOM_MCP_MODE", "remote") == "local":
        return StdioServerParameters(
            command="npx",
            args=["-y", "@tomtom-org/tomtom-mcp@latest"],
            env={**os.environ, "TOMTOM_API_KEY": api_key, "MCP_APPS": "false"},
        )
    return {
        "url": os.getenv("TOMTOM_MCP_URL", "https://mcp.tomtom.com/maps?apps=false"),
        "transport": "streamable-http",
        "headers": {"tomtom-api-key": api_key},
    }


def fix_mcp_schemas(tools):
    """Work around two gaps in how smolagents 1.26 reads MCP tool schemas.

    1. It marks every argument as required, so models fill in all of them with placeholder
       values that the server rejects. Mark them optional and drop empty ones. The server
       still checks its own required arguments.
    2. For an argument that accepts one of several shapes (JSON schema "anyOf"), it types the
       argument as a string and drops the shapes before the model sees them. Set the real type
       and keep the shapes under "oneOf", which smolagents passes to the model unchanged.
    """
    for tool in tools:
        for spec in tool.inputs.values():
            spec["nullable"] = True
            if "anyOf" in spec:
                types = sorted({variant.get("type", "object") for variant in spec["anyOf"]} - {"null"})
                spec["type"] = types[0] if len(types) == 1 else types
                spec["oneOf"] = spec.pop("anyOf")
        forward = tool.forward
        tool.forward = lambda forward=forward, **kwargs: forward(
            **{key: value for key, value in kwargs.items() if value is not None}
        )
    return tools


def main():
    model = OpenAIModel(
        model_id=os.getenv("LLM_MODEL", "Qwen/Qwen3.8-27B"),
        api_base=os.getenv("LLM_BASE_URL", "https://router.huggingface.co/v1"),
        api_key=os.getenv("LLM_API_KEY") or os.getenv("HF_TOKEN"),
        # Fail instead of hanging when a provider stalls.
        client_kwargs={"timeout": 120},
    )
    tasks = sys.argv[1:] or TASKS
    with MCPClient(mcp_server(), structured_output=False) as tools:
        agent = ToolCallingAgent(
            tools=fix_mcp_schemas(tools),
            model=model,
            instructions=INSTRUCTIONS,
            max_steps=8,
        )
        for task in tasks:
            print(f"\n### Task: {task}")
            print(f"\n### Answer: {agent.run(task)}")


if __name__ == "__main__":
    main()
