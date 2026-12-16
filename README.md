# Maps MCP agent templates: routing, geocoding and traffic tools for AI agents

**How do I give an AI agent maps, routing and geocoding tools?** Connect the agent to a maps MCP (Model Context Protocol) server that offers location tools and let the model call them. This repo has four small starter agents that do this with the official [TomTom MCP Server](https://github.com/tomtom-international/tomtom-maps-mcp): one each for smolagents, LangGraph and the OpenAI Agents SDK plus one plain Python loop with no framework. Each agent can geocode addresses, plan driving routes with live traffic and find places such as EV charging stations. The model is any OpenAI-compatible endpoint that supports tool calling. The default is an open-weight model on Hugging Face Inference Providers.

Every template was run for real against TomTom's hosted server and a local copy of the server. The excerpts below come from those runs. They keep the tool calls and the model's own words but leave out the values TomTom's APIs returned: each returned value is replaced by a short description in angle brackets, such as `<miles>`.

## Who is this for?

Developers who want to give an AI agent maps tools and start from working code. Use it to:

- Let an agent find addresses, places and drive times
- Compare four ways to connect an agent to an MCP server
- Change the model or the provider and keep the rest

## Quick start

You need Python 3.10 or later, a [TomTom API key](#is-there-a-free-tier-get-a-free-tomtom-api-key) and a [Hugging Face access token](https://huggingface.co/settings/tokens) (or a key for any other OpenAI-compatible provider).

```bash
git clone https://github.com/lovedata1983-hash/maps-mcp-agent-templates.git && cd maps-mcp-agent-templates
cp .env.example .env    # then put your TOMTOM_API_KEY and LLM_API_KEY in .env
pip install -r langgraph/requirements.txt
python langgraph/agent.py
```

We suggest a virtual environment per template (`python -m venv .venv && source .venv/bin/activate`), since the templates pin different versions of the `mcp` package.

The script runs three example tasks in Los Angeles. To ask your own question, pass it as an argument:

```bash
python langgraph/agent.py "How long is the drive from Pasadena to Santa Monica right now?"
```

## Which template to pick

| Template | Pick it if | MCP client it uses |
| --- | --- | --- |
| [`langgraph/`](langgraph/agent.py) | You want an explicit graph you can extend with more nodes, memory or human review | `langchain-mcp-adapters` |
| [`openai-agents/`](openai-agents/agent.py) | You like the OpenAI Agents SDK and want to point it at any OpenAI-compatible model | Built-in `MCPServerStreamableHttp` and `MCPServerStdio` |
| [`smolagents/`](smolagents/agent.py) | You work in the Hugging Face ecosystem and want a small agent library | Built-in `MCPClient` |
| [`plain-mcp/`](plain-mcp/agent.py) | You want to see the raw tool-calling loop with no framework or build your own | The MCP Python SDK and the `openai` client |

All four do the same things: connect to the TomTom MCP Server, list its tools, give them to the model and run the same three tasks:

1. Geocode 200 N Spring St, Los Angeles.
2. Plan a driving route from Union Station to LAX with live traffic, in miles and minutes.
3. Find up to 5 EV charging stations within 1 mile of a point near Crypto.com Arena.

The templates do not hardcode tool names. They use whatever tools the server lists, so they keep working when TomTom changes its tool set.

### LangGraph

[`langgraph/agent.py`](langgraph/agent.py) builds a two-node graph: a model node that decides and a `ToolNode` that runs the tool calls, looping until the model answers. It opens one MCP session for the whole run.

```bash
pip install -r langgraph/requirements.txt
python langgraph/agent.py
```

Output from a run on Friday, December 12, 2026 with `Qwen/Qwen3.8-27B`, hosted server:

```text
### Task: Plan a driving route from Union Station (800 N Alameda St, Los Angeles) to LAX airport with live traffic. ...
  tool call: tomtom-geocode {'query': '800 N Alameda St, Los Angeles, CA'}
  tool call: tomtom-geocode {'query': 'Los Angeles International Airport (LAX), Los Angeles, CA'}
  tool call: tomtom-geocode {'query': '1 World Way, Los Angeles, CA 90045, LAX'}
  tool call: tomtom-routing {'locations': [<origin coordinates>, <destination coordinates>], 'traffic': 'live', 'travelMode': 'car'}

### Answer: Route: Union Station → LAX (via <roads on the route>), with live traffic.

- **Distance:** <miles>
- **Travel time:** <minutes>
- **Traffic delay:** <minutes> (<cause of the delay>)
```

[`langgraph/with_traffic_analytics.py`](langgraph/with_traffic_analytics.py) adds a second MCP server. See [Pair it with the TomTom Traffic Analytics MCP Server](#pair-it-with-the-tomtom-traffic-analytics-mcp-server).

### OpenAI Agents SDK

[`openai-agents/agent.py`](openai-agents/agent.py) uses `OpenAIChatCompletionsModel` with an `AsyncOpenAI` client, so it works with any OpenAI-compatible endpoint. Tracing is turned off, so no OpenAI account is needed.

```bash
pip install -r openai-agents/requirements.txt
python openai-agents/agent.py
```

Output from a run on Friday, December 12, 2026 with `Qwen/Qwen3.8-27B`, hosted server:

```text
### Task: Geocode 200 N Spring St, Los Angeles, CA 90012. Give the full address and the latitude and longitude.
  tool call: tomtom-geocode {"query": "200 N Spring St, Los Angeles, CA 90012", "response_detail": "compact"}

### Answer: <full address>
- Latitude, longitude: <coordinates>
```

### smolagents

[`smolagents/agent.py`](smolagents/agent.py) uses a `ToolCallingAgent` with tools from smolagents' `MCPClient`.

```bash
pip install -r smolagents/requirements.txt
python smolagents/agent.py
```

Two things to know:

- `smolagents` 1.26 reaches MCP through `mcpadapt` 0.1.20, which does not work with `mcp` 2.x yet. The requirements file pins `mcp<2`.
- `smolagents` 1.26 marks every MCP tool argument as required and drops argument schemas that allow several shapes (`anyOf`). Models then fill every argument with placeholder values and the server rejects the calls. The template fixes this in `fix_mcp_schemas()`. Without it, most calls failed in our tests.

Output from a run on Friday, December 12, 2026 with `Qwen/Qwen3.8-27B`, hosted server (tool call boxes trimmed):

```text
### Task: Plan a driving route from Union Station (800 N Alameda St, Los Angeles) to LAX airport with live traffic. ...
Calling tool: 'tomtom_geocode' with arguments: {'query': 'Los Angeles International Airport (LAX), Los Angeles, CA', 'countries': ['US']}
Calling tool: 'tomtom_geocode' with arguments: {'query': '800 N Alameda St, Los Angeles, CA', 'countries': ['US']}
Calling tool: 'tomtom_fuzzy_search' with arguments: {'query': 'LAX Los Angeles International Airport', 'countries': ['US'], 'limit': 3}
Calling tool: 'tomtom_routing' with arguments: {'locations': [<origin coordinates>, <destination coordinates>], 'traffic': 'live', 'travelMode': 'car'}

### Answer: Route: Union Station (800 N Alameda St, LA) → LAX, with live traffic.
- Distance: <miles>
- Travel time: <minutes>
- Traffic delay: <minutes>, mostly from <cause of the delay> on <roads on the route>.
```

### Plain MCP loop

[`plain-mcp/agent.py`](plain-mcp/agent.py) is about 100 lines: open an MCP session, turn the MCP tool list into OpenAI function definitions, call the model, run any tool calls on the MCP server, send the results back and repeat. Read it to see what the frameworks do for you.

```bash
pip install -r plain-mcp/requirements.txt
python plain-mcp/agent.py
```

Output from a run on Friday, December 12, 2026 with `Qwen/Qwen3.8-27B`, local server:

```text
### Task: Geocode 200 N Spring St, Los Angeles, CA 90012. Give the full address and the latitude and longitude.
  tool call: tomtom-locate-place {"query": "200 N Spring St, Los Angeles, CA 90012"}

### Answer: **Address:** <full address>

- **Latitude, longitude:** <coordinates>
```

### What we ran

On Friday, December 12, 2026 we ran all three tasks with every template in three setups. All runs finished and called the TomTom tools for their answers.

| Setup | Model | MCP server |
| --- | --- | --- |
| Hosted | `Qwen/Qwen3.8-27B` | `https://mcp.tomtom.com/maps?apps=false`, version 1.6.16 |
| Hosted | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | `https://mcp.tomtom.com/maps?apps=false`, version 1.6.16 |
| Local | `Qwen/Qwen3.8-27B` | `npx @tomtom-org/tomtom-mcp@latest`, version 1.7.0 |

Both models were called through the Hugging Face router at `https://router.huggingface.co/v1`. The package versions are pinned in each template's `requirements.txt`.

The model writes the final answer from the tool results, so check numbers that matter against the tool output. Live traffic changes from minute to minute. The model also sometimes picks a different point for "LAX", so route times differ between runs. In a few runs the model also added details that were not in the tool output, such as the wrong charger level.

## Use the maps MCP server in Claude Desktop, Cursor or VS Code

The same hosted server works in chat and coding tools without these scripts. Add it to the client's MCP settings with your key in the header:

```json
{
  "mcpServers": {
    "tomtom-maps": {
      "url": "https://mcp.tomtom.com/maps",
      "headers": { "tomtom-api-key": "YOUR_TOMTOM_API_KEY" }
    }
  }
}
```

The exact file and field names differ per client. TomTom's README has a guide for each: [TomTom MCP Server integration guides](https://github.com/tomtom-international/tomtom-maps-mcp#integration-guides). Use the templates here when you want the agent in your own code.

## Hosted or local maps MCP server

Set `TOMTOM_MCP_MODE` in `.env`.

| | Remote (default) | Local |
| --- | --- | --- |
| `TOMTOM_MCP_MODE` | `remote` | `local` |
| What runs | TomTom's hosted server at `https://mcp.tomtom.com/maps` | `npx -y @tomtom-org/tomtom-mcp@latest` on your machine, over stdio |
| You install | Nothing | Node.js 22 |
| API key goes in | The `tomtom-api-key` HTTP header | The `TOMTOM_API_KEY` environment variable of the server process |
| Status | Public preview | Open source on npm (version 1.7.0) |

The hosted endpoint is in **public preview**. TomTom's README says the key needs MCP Server access enabled for it.

The templates add `?apps=false` to the hosted URL and set `MCP_APPS=false` for the local server. Both ask for the data tools only. The map tools return an interactive map for chat apps that can show one, which a script cannot.

The hosted server and the npm package may not offer the same tools at the same time. On Friday, December 12, 2026 the hosted server and the npm package used different tool names, such as `tomtom-geocode` and `tomtom-locate-place`. The templates worked with both, because they read the tool list at startup. See the [TomTom MCP Server README](https://github.com/tomtom-international/tomtom-maps-mcp#available-tools) for the current tools.

## Is there a free tier? Get a free TomTom API key

1. Create a free TomTom developer account and sign in. The [TomTom MCP Server docs](https://docs.tomtom.com/tomtom-maps-mcp/documentation/overview?utm_source=github&utm_medium=referral&utm_content=maps-mcp-agent-templates) explain the setup.
2. Open **API & SDK Keys** and create a key.
3. Select the APIs for the key. [TomTom's README](https://github.com/tomtom-international/tomtom-maps-mcp#quick-start) says to select all available APIs. Its troubleshooting section names the products the server uses: Search, Geocoding, Reverse Geocoding, Routing, Traffic and Map Display. For the hosted server the key also needs MCP Server access enabled.

The calls the MCP server makes count against the key's API usage, in hosted and in local mode. New accounts get free requests every month. See [TomTom's pricing page](https://docs.tomtom.com/pricing?utm_source=github&utm_medium=referral&utm_content=maps-mcp-agent-templates) for the current allowances.

## Use another model or provider

The templates read three variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_BASE_URL` | `https://router.huggingface.co/v1` | Any OpenAI-compatible chat completions endpoint |
| `LLM_API_KEY` | (none, falls back to `HF_TOKEN`) | The key for that endpoint |
| `LLM_MODEL` | `Qwen/Qwen3.8-27B` | Model name as the endpoint expects it |

The model must support tool calling. To try the second model we tested:

```bash
LLM_MODEL=deepseek-ai/DeepSeek-V4.1-Flash-1017 python langgraph/agent.py
```

A local server that speaks the OpenAI chat completions API works the same way: point `LLM_BASE_URL` at it.

## Pair it with the TomTom Traffic Analytics MCP Server

TomTom also publishes the [TomTom Traffic Analytics MCP Server](https://github.com/tomtom-international/tomtom-traffic-analytics-mcp). Most of its tools (area analytics, junctions, route monitoring) need a TomTom MOVE Portal key. Its Live Traffic tools, `tomtom-traffic-flow-segment` and `tomtom-traffic-incidents`, use a normal TomTom API key.

[`langgraph/with_traffic_analytics.py`](langgraph/with_traffic_analytics.py) connects to both servers and loads only those Live Traffic tools. It runs the Traffic Analytics server with npx, so it needs Node.js 22.12 or later. Without a MOVE key the server logs an error about `TOMTOM_MOVE_PORTAL_KEY` at startup and then works for the Live Traffic tools.

```bash
cd langgraph && python with_traffic_analytics.py
```

Output from a run on Friday, December 12, 2026 with `Qwen/Qwen3.8-27B`:

```text
### Task: What is the current traffic speed in mph on the road at latitude 34.0480, longitude -118.2620 in downtown Los Angeles, and how does it compare with the free-flow speed?
  tool call: tomtom-traffic-flow-segment {'point': {'latitude': 34.048, 'longitude': -118.262}, 'style': 'absolute', 'zoom': 12, 'unit': 'mph', 'sql_queries': {'segment_info': 'SELECT frc, current_speed, free_flow_speed, current_travel_time, free_flow_travel_time, confidence, road_closure FROM flow_segment'}}

### Answer: On that downtown LA road segment (<road class>):

- **Current speed:** <mph>
- **Free-flow speed:** <mph>
```

## Troubleshooting

**`KeyError: 'TOMTOM_API_KEY'`.** The script did not find your key. Put it in `.env` at the repo root (the scripts search the current folder and its parents) or export it in your shell.

**401 "TomTom rejected the API key as missing or invalid".** TomTom does not know the key. Check for typos and stray spaces in `.env`.

**403 "TomTom refused this request for the API key".** The key is valid but may not make that request. The account may have used its free requests. Its plan may not include that API. Or the key may lack a product. Check the key's products in your TomTom developer account.

**The model answers without calling a tool or calls tools with wrong arguments.** Use a model that supports tool calling. Smaller models are less reliable with tools that take many arguments.

**`ImportError: cannot import name 'streamablehttp_client'`** in the smolagents template. You have `mcp` 2.x installed. Install the template's requirements in their own virtual environment, which pins `mcp<2`.

**`Session termination failed: 404`** at the end of a run against the hosted server. The MCP client asks the server to close the session and the server answers 404. It does not affect the results.

**The local server is slow to start the first time.** `npx` downloads the package on first use. Later runs start faster.

**A run hangs.** Model providers sometimes stall. Stop the run and start it again or try another model.

## Documentation and related resources

- [TomTom Maps MCP server documentation](https://docs.tomtom.com/tomtom-maps-mcp/documentation/overview?utm_source=github&utm_medium=referral&utm_content=maps-mcp-agent-templates)
- [Model Context Protocol documentation](https://modelcontextprotocol.io/docs/getting-started/intro)
- [maps-mcp-agent-eval: test how well your agent uses the tools](https://github.com/lovedata1983-hash/maps-mcp-agent-eval)

## License

[Apache License 2.0](LICENSE). The TomTom MCP servers have their own licenses. Use of TomTom APIs is subject to TomTom's terms.
