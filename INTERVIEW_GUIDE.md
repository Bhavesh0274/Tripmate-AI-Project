# TripMate AI — Interview Deep-Dive Guide

Generated from a full read of every source file in this repository (`app.py`, `backend.py`, `mcp_client.py`, `mcp_client_test.py`, `custom_weather_mcp_server.py`, `tools/flight_tool.py`, `tools/tavily_tool.py`, `test.py`, `templates/index.html`, `static/script.js`, `static/style.css`, `Dockerfile`, `requirements.txt`, `README.md`). Every claim below is either **verified from code** (and cited with `file:line` / function name) or explicitly marked `Inferred:` (a reasonable guess) or `Verify:` (something you must check yourself before the interview — I could not run the live pipeline because there is no `.env` with API keys in this repo).

---

## 1. Executive Summary

**What it is:** A web app (`app.py`, FastAPI) that accepts one natural-language trip request (e.g. *"Plan a complete 7 days Japan trip from Bangladesh under 2 lakhs"*) and returns a single formatted travel plan containing flight guidance, hotel suggestions, weather, and a day-by-day itinerary. Internally it's a 5-node **LangGraph** agent pipeline (`backend.py`) where each node calls out to a real data source — AviationStack (flights), Tavily (hotel web search), OpenWeather (weather) — through the **Model Context Protocol (MCP)**, then a Groq-hosted LLM (`llama-3.3-70b-versatile`) synthesizes the final answer. Conversation state is checkpointed per-`thread_id` in Postgres so a user can continue planning across multiple messages.

**Problem it solves:** trip planning normally means several browser tabs — a flight search site, a hotel site, a weather app, a spreadsheet for the itinerary. This collapses that into one request/response loop.

**60-second spoken pitch:**

> "I built TripMate AI, a multi-agent travel planner. A user types one sentence — like 'plan a 7-day Japan trip from Bangladesh under a budget' — and it's handled by a LangGraph pipeline of five agents: flight, hotel, weather, itinerary, and a final response agent. Each of the first three agents doesn't hit an API directly — it goes through the Model Context Protocol, so the flight agent talks to AviationStack via a local MCP server, the hotel agent talks to Tavily via a hosted MCP endpoint, and the weather agent talks to OpenWeather through a custom MCP server I wrote myself with FastMCP. The itinerary and final-response agents are pure LLM synthesis steps using Groq's llama-3.3-70b. The whole graph is checkpointed to Postgres by thread ID, so conversation state survives across turns and server restarts. It's served through FastAPI with a small vanilla-JS frontend that renders the markdown response and can export it to PDF client-side."

---

## 2. Architecture Overview

**Components, in the order a request touches them:**

1. **Browser** — `templates/index.html` + `static/script.js`. A textarea posts JSON to `/api/travel`.
2. **FastAPI app** — `app.py`. Routes: `GET /`, `POST /api/travel`, `GET /health`, `GET /favicon.ico`.
3. **`run_travel_agent()`** in `backend.py` — builds initial state, invokes the compiled LangGraph graph with a `thread_id` config.
4. **LangGraph `StateGraph`** — 5 nodes wired in a straight line: `flight_agent → hotel_agent → weather_agent → itinerary_agent → final_agent`.
5. **MCP client layer** — `mcp_client.py`, using `langchain_mcp_adapters.client.MultiServerMCPClient`, talking to **three** MCP servers over **two different transports**:
   - `tavily` — remote, `streamable_http`, hosted at `https://mcp.tavily.com/mcp/`.
   - `aviationstack` — local subprocess, `stdio`, launched via `uvx aviationstack-mcp`.
   - `weather` — local subprocess, `stdio`, launched by running `custom_weather_mcp_server.py` (a FastMCP server this project itself owns) with the same Python interpreter.
6. **LLM** — Groq's `llama-3.3-70b-versatile`, invoked directly via `langchain_groq.ChatGroq` (not through MCP — the LLM itself is a plain LangChain chat model call).
7. **Checkpointer** — `langgraph.checkpoint.postgres.PostgresSaver` backed by a single `psycopg` connection to Postgres, persisting graph state per `thread_id`.

```mermaid
flowchart TD
    Browser["Browser<br/>index.html + script.js"] -->|POST /api/travel| FastAPI["FastAPI app.py"]
    FastAPI --> RunAgent["run_travel_agent()<br/>backend.py"]
    RunAgent --> Graph["LangGraph StateGraph<br/>(compiled, checkpointer attached)"]

    subgraph Graph_Nodes["Linear agent pipeline"]
        direction LR
        Flight["flight_agent"] --> Hotel["hotel_agent"] --> Weather["weather_agent"] --> Itin["itinerary_agent"] --> Final["final_agent"]
    end

    Graph --> Flight
    Final --> Response["result dict<br/>(answer, flight/hotel/weather/itinerary text)"]
    Response --> FastAPI
    FastAPI -->|JSON| Browser

    Flight -->|aviation_mcp_call| MCPClient["mcp_client.py<br/>MultiServerMCPClient"]
    Hotel -->|tavily_mcp_search| MCPClient
    Weather -->|weather_mcp_search /<br/>forecast_mcp_search /<br/>extract_destination| MCPClient

    MCPClient -->|stdio subprocess:<br/>uvx aviationstack-mcp| AviationMCP["AviationStack MCP server"]
    MCPClient -->|streamable_http| TavilyMCP["Tavily hosted MCP endpoint"]
    MCPClient -->|stdio subprocess:<br/>python custom_weather_mcp_server.py| WeatherMCP["Custom Weather MCP server<br/>(FastMCP, this repo)"]

    AviationMCP --> AviationAPI["AviationStack REST API"]
    TavilyMCP --> TavilyAPI["Tavily Search API"]
    WeatherMCP --> OWM["OpenWeather API"]

    Flight -.->|llm.invoke| Groq["Groq LLM<br/>llama-3.3-70b-versatile"]
    Weather -.->|extract_destination -> llm.invoke| Groq
    Itin -.->|llm.invoke| Groq
    Final -.->|llm.invoke| Groq

    Graph <-->|checkpoint state per thread_id| Postgres[("PostgreSQL<br/>PostgresSaver")]
```

**Note on the "5 agents" claim:** it is architecturally accurate but the graph is a **straight line, not a branching graph** — there is no conditional routing anywhere in `backend.py` (no `add_conditional_edges`). Every request runs all five nodes in the same fixed order regardless of content. This matters for a "why LangGraph and not a simpler chain" question — see §7.

---

## 3. Tech Stack

| Piece | What it is | Why it's here (grounded / inferred) | What it actually does in this repo |
|---|---|---|---|
| **Python 3.11** (Dockerfile) / 3.10+ (README) | Language | Ecosystem fit for LangChain/LangGraph, which are Python-first | Whole backend |
| **FastAPI** (`app.py`) | ASGI web framework | Async-native, Pydantic validation built in, minimal boilerplate for a JSON API + templated HTML | Serves `/`, `/api/travel`, `/health` |
| **Uvicorn** | ASGI server | Standard pairing with FastAPI | Runs the app (`app.py:114-120`, and `Dockerfile` CMD) |
| **Jinja2** | Templating | Needed to serve `templates/index.html` via `Jinja2Templates` | Renders the single-page frontend |
| **Pydantic** (`BaseModel`) | Data validation | FastAPI's native request-body validation | `TravelRequest` model (`app.py:40-42`) validates `message`/`thread_id` |
| **LangGraph** (`langgraph==1.2.2`) | Graph-based agent orchestration | Gives per-node checkpointing and an explicit state machine instead of an implicit chain | Defines the 5-node pipeline (`backend.py`) |
| **LangChain core** (`langchain==1.3.2`, `langchain_core.messages`) | Message types or plumbing | `HumanMessage`/`AIMessage`/`SystemMessage`/`AnyMessage` used as the state's message schema | `backend.py` state and prompts |
| **langchain-groq** | Groq chat model wrapper | Lets you call Groq's OpenAI-compatible LLM API through LangChain's `ChatGroq` interface | `llm = ChatGroq(model="llama-3.3-70b-versatile", ...)` in both `backend.py` and `mcp_client.py` |
| **Groq / `llama-3.3-70b-versatile`** | The actual LLM | Groq is known for very low-latency inference (custom LPU hardware) — **Inferred:** chosen for speed/cost over GPT-4/Claude, not stated in code | Every `llm.invoke(...)` call: flight reasoning, destination extraction, itinerary synthesis, final formatting |
| **MCP** (`mcp==1.28.1`, `langchain-mcp-adapters==0.3.0`) | Model Context Protocol — a standard for exposing "tools" to an LLM app over a client/server boundary | Decouples *how* a tool is implemented (local Python, remote HTTP, third-party CLI) from *how* the agent calls it | `mcp_client.py`'s `MultiServerMCPClient`; `custom_weather_mcp_server.py` implements one such server |
| **Tavily** | Web search API | Used for hotel research (general web search, not a dedicated hotels API) | `hotel_agent` → `tavily_mcp_search` |
| **AviationStack** | Flight-data REST API | Real flight/airport/airline data | `flight_agent` → `aviation_mcp_call("list_airports"/"list_airlines")`; also (unused live) directly in `tools/flight_tool.py` |
| **OpenWeather** | Weather REST API | Current + forecast weather | `custom_weather_mcp_server.py`'s two tools |
| **PostgreSQL** + **psycopg[binary] 3.3.4** + **langgraph-checkpoint-postgres** | Relational DB + driver + LangGraph's Postgres checkpointer | Durable, queryable persistence for conversation state across restarts, keyed by `thread_id` | `backend.py`'s `PostgresSaver` |
| **`psycopg_pool`** (requirements.txt only) | Connection pool | **Verify:** listed as a dependency but never imported directly anywhere in the code — likely a transitive dependency of `langgraph-checkpoint-postgres`, or unused leftover | Not used |
| **`python-dotenv`** | `.env` loading | Standard local secrets management | `load_dotenv()` at the top of every entry file |
| **`certifi`** | CA bundle | Explicitly forced via `SSL_CERT_FILE`/`REQUESTS_CA_BUNDLE` env vars — **Inferred:** worked around an SSL verification issue (common on Windows / corporate networks) | Set in `backend.py`, `mcp_client.py`, `tools/flight_tool.py`, `mcp_client_test.py` |
| **`nest_asyncio`** | Patches asyncio to allow nested event loops | Needed because sync LangGraph node functions call `asyncio.run()` from inside FastAPI's already-running event loop — see §6 | `nest_asyncio.apply()` in `app.py:15` |
| **`airportsdata`**, **`pycountry`** | Static IATA airport DB / ISO country DB | Back the deterministic location-resolution engine | Used only in `tools/flight_tool.py` — **not on the live request path** (see §5, §7) |
| **`langchain-community`, `langchain-tavily`** (requirements.txt only) | LangChain integration packages | **Verify:** grepped the whole repo — neither is imported anywhere. Likely leftover from an earlier version that called Tavily/AviationStack directly instead of via MCP | Not used |
| **`marked.js`** (CDN, `index.html`) | Markdown → HTML renderer | Renders the LLM's markdown-formatted final answer in the browser | `static/script.js`'s `showResult()` |
| **`html2pdf.js`** (CDN, `index.html`) | Client-side HTML→canvas→PDF | Lets the user download the plan as a PDF without any backend PDF generation | `static/script.js`'s `downloadPDF()` |
| **Docker** | Containerization | `python:3.11-slim` base, installs `requirements.txt`, runs uvicorn on port 8000 | `Dockerfile` |

---

## 4. End-to-End Flow

### How to run it

From `README.md` (verified against `app.py`/`requirements.txt`):

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -r requirements.txt
# create a .env with DATABASE_URL, GROQ_API_KEY, AVIATIONSTACK_API_KEY,
# TAVILY_API_KEY, OPENWEATHER_API_KEY, DEFAULT_ORIGIN_IATA
python app.py
# open http://127.0.0.1:8000/
```

**Verify:** I did not have credentials to actually run this during guide generation — the repo has no `.env`, and no relevant environment variables are set on this machine. Everything below is traced from static code reading, not a live run. Treat runtime behavior claims (rather than code-structure claims) as needing your own confirmation.

### Trace: `POST /api/travel` with `{"message": "Plan a 3-day trip to Tokyo with a budget of $1200"}`

1. **`app.py:56` `travel_planner()`** receives the request, validated into a `TravelRequest` Pydantic model (`message: str`, `thread_id: str | None`).
   ```python
   user_message = request_data.message.strip()
   if not user_message:
       return JSONResponse(status_code=400, content={"success": False, "error": "Message cannot be empty."})
   result = run_travel_agent(user_input=user_message, thread_id=request_data.thread_id)
   ```
2. **`backend.py:364` `run_travel_agent()`** — since no `thread_id` was sent (first message), it generates one: `thread_id = f"user_{uuid.uuid4().hex}"`. It builds the initial `TravelState` dict (all result fields empty strings, `llm_calls: 0`) and calls:
   ```python
   result = travel_graph.invoke({...initial state...}, config={"configurable": {"thread_id": thread_id}})
   ```
   This is a **synchronous, blocking call** — `.invoke()`, not `.ainvoke()` — even though it's being called from inside an `async def` FastAPI route handler.
3. **LangGraph traversal begins** at `START`, entering `flight_agent`:
   - Calls `asyncio.run(aviation_mcp_call("list_airports"))` and `asyncio.run(aviation_mcp_call("list_airlines"))` — **not** a lookup for Tokyo specifically; it fetches the *entire* airport/airline lists.
   - Truncates each to `str(...)[:3000]` characters and drops them into `FLIGHT_AGENT_PROMPT`, then calls `llm.invoke([...])` asking the LLM to infer departure/arrival airports, airlines, duration, fare range, etc. **The actual destination-to-airport mapping is done by the LLM reading truncated raw data, not by a deterministic resolver** (see §5, §7 for why this matters).
   - Wrapped in `try/except`; on any failure, `flight_data` becomes an error string instead of raising.
4. **`hotel_agent`**: builds query `"Best hotels for Plan a 3-day trip to Tokyo..."`, calls `asyncio.run(tavily_mcp_search(query))`, which goes out over `streamable_http` to Tavily's hosted MCP endpoint. No LLM call here — but the node still increments `llm_calls` (a real bug — see §6/§8).
5. **`weather_agent`**: calls `extract_destination(state["user_query"])` (in `mcp_client.py`) which does its own `llm.invoke(prompt)` to pull just the city/country name ("Tokyo") out of the free-text query, then calls `asyncio.run(weather_mcp_search("Tokyo"))` and `asyncio.run(forecast_mcp_search("Tokyo"))`, both routed via `stdio` to the locally-spawned `custom_weather_mcp_server.py` process, which calls OpenWeather's `/weather` and `/forecast` REST endpoints.
6. **`itinerary_agent`**: takes `flight_results` + `hotel_results` + `weather_results` + the original query, builds one big prompt, and calls `llm.invoke(...)` to synthesize a day-by-day itinerary.
7. **`final_agent`**: takes *everything* accumulated so far and calls `llm.invoke(...)` once more with a 7-section format instruction (Trip Summary, Flight Info, Hotel Suggestions, Weather Info, Day-by-Day Itinerary, Estimated Budget, Final Recommendations).
8. **`END`** — LangGraph returns the final state. `run_travel_agent` pulls `result["messages"][-1].content` as `final_answer` and packages the response dict.
9. **Postgres**: at each node transition, `PostgresSaver` persists a checkpoint of the state, keyed by `thread_id`, so a follow-up message with the same `thread_id` can, in principle, continue the conversation. (**Verify:** the graph re-runs *all five nodes* from `START` on every call — there's no partial-resume logic that skips already-computed steps; the checkpointer preserves *message history* across turns, not a "continue from where you left off" execution.)
10. **`app.py`** wraps the result in `{"success": true, "thread_id", "answer", "flight_results", "hotel_results", "itinerary", "llm_calls"}` and returns it as JSON.
11. **Browser** (`static/script.js`): stores the returned `thread_id` in `localStorage`, renders `data.answer` through `marked.parse()` into the result box, and offers Copy / Download-PDF (client-side, via `html2pdf.js`).

**Expected output shape** (from `app.py:74-84`):
```json
{
  "success": true,
  "thread_id": "user_<uuid hex>",
  "answer": "<markdown-formatted final plan>",
  "flight_results": "<text>",
  "hotel_results": "<text>",
  "itinerary": "<text>",
  "llm_calls": 4
}
```

---

## 5. Component-by-Component Deep Dive

### `app.py` — FastAPI entry point

Responsibility: HTTP boundary only. No business logic.

```python
import nest_asyncio
nest_asyncio.apply()
```
This single line is doing real architectural work — see §6 for why it's necessary at all.

```python
@app.post("/api/travel")
async def travel_planner(request_data: TravelRequest):
    try:
        ...
        result = run_travel_agent(user_input=user_message, thread_id=request_data.thread_id)
        return JSONResponse(content={...})
    except Exception as e:
        print("ERROR:", e)
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"success": False, "error": str(e)})
```
Notable: this is the **only** error boundary in the whole request path. Every exception from every one of the 5 graph nodes (except `flight_agent`, which self-guards) bubbles all the way up here and becomes a generic HTTP 500 with `str(e)` — which means raw internal exception text (e.g., a psycopg connection error, or an MCP subprocess failure) can leak to the client. **Verify:** confirm whether this is acceptable for your deployment target, or whether it should be sanitized.

`GET /health` and `GET /favicon.ico` are trivial stubs, included so the app doesn't error on browser favicon requests and so a deploy platform (Render, Railway, etc.) has a health check target.

### `backend.py` — the LangGraph pipeline

**State schema:**
```python
class TravelState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str
    flight_results: str
    hotel_results: str
    itinerary: str
    llm_calls: int
    weather_results: str
```
`messages` is the only field with a **reducer** (`operator.add`) — every node's returned `"messages": [...]` list gets *appended* to the running list rather than overwriting it. Every other field (including `llm_calls`) has no reducer, so a node's return dict either overwrites that field or, if the key is omitted entirely, the field silently keeps its previous value. This distinction is the root cause of the `llm_calls` inconsistency below.

**Five node functions**, each `(state: TravelState) -> dict` (a partial-state update, LangGraph merges it into the running state):

- `flight_agent` (`backend.py:124`) — only node with a `try/except`. Fetches full airport/airline lists via MCP, asks the LLM to reason over them.
- `hotel_agent` (`backend.py:184`) — no LLM call, just `tavily_mcp_search`, but still does `"llm_calls": state.get("llm_calls", 0) + 1`.
- `weather_agent` (`backend.py:204`) — calls `extract_destination` (which itself is an LLM call, defined in `mcp_client.py`, not `backend.py`) plus two MCP weather calls. **Does not return an `llm_calls` key at all.**
- `itinerary_agent` (`backend.py:238`) — one `llm.invoke`, increments `llm_calls`.
- `final_agent` (`backend.py:274`) — one `llm.invoke`, increments `llm_calls`.

**The `llm_calls` counter bug (verified by tracing state, not by running the app):**

| Node | Real LLM calls made | `llm_calls` after this node |
|---|---|---|
| start | — | 0 |
| `flight_agent` | 1 (`llm.invoke` in the try block) | 1 |
| `hotel_agent` | 0 | 2 *(incremented anyway)* |
| `weather_agent` | 1 (`extract_destination`'s `llm.invoke`) | 2 *(field not returned, so it stays 2)* |
| `itinerary_agent` | 1 | 3 |
| `final_agent` | 1 | 4 |

Real total LLM calls = 4. Reported `llm_calls` = 4. **They match — but by accident.** `hotel_agent`'s phantom increment (it makes zero LLM calls) happens to numerically cancel out `weather_agent`'s missing increment (it makes one real LLM call but doesn't report it). If either bug were fixed in isolation, the displayed count would become wrong. This is exactly the kind of subtle "walk me through this counter" trap worth being ready for — see §12, Q "Is `llm_calls` reliable?".

**Graph construction:**
```python
graph.add_edge(START, "flight_agent")
graph.add_edge("flight_agent", "hotel_agent")
graph.add_edge("hotel_agent", "weather_agent")
graph.add_edge("weather_agent", "itinerary_agent")
graph.add_edge("itinerary_agent", "final_agent")
graph.add_edge("final_agent", END)
```
Pure linear chain — no `add_conditional_edges`, no parallel fan-out. LangGraph's branching/parallelism capability is present in the library but **unused** in this code.

**Checkpointer setup** (module import time, not per-request):
```python
_conn = psycopg.connect(DATABASE_URL, autocommit=True, row_factory=dict_row)
checkpointer = PostgresSaver(_conn)
checkpointer.setup()
travel_graph = graph.compile(checkpointer=checkpointer)
```
One global `psycopg` connection, not a pool. `get_database_url()` and the `GROQ_API_KEY` check both `raise` at **import time** if missing — meaning misconfiguration crashes the whole app on startup, not just a single request. That's arguably better than a silent per-request failure (fail-fast).

### `mcp_client.py` — MCP client and helper functions

Defines one `MultiServerMCPClient` with three server configs (shown in §3). Three lazy-init + cache patterns, one per server, all structurally identical:

```python
aviation_tools = {}
async def initialize_aviation_tools():
    global aviation_tools
    if aviation_tools:
        return
    tools = await client.get_tools(server_name="aviationstack")
    aviation_tools = {tool.name: tool for tool in tools}
    if not aviation_tools:
        raise RuntimeError(...)
```
`aviation_tools`, `weather_tool`/`forecast_tool`, and `search_tool` are **module-level globals** — first successful call populates them, every subsequent call in the process reuses them. This is a process-wide singleton cache, not per-request or per-thread. Under concurrent requests, multiple `asyncio` tasks race to populate these on cold start (no lock), then share the same tool objects afterward.

`extract_destination()` (`mcp_client.py:352`) is a plain, non-MCP LLM call — it's the *only* piece of "understand what the user means" logic in the entire flight/weather path; there's no deterministic city/country parser wired into `weather_agent`.

`get_all_tools()` (`mcp_client.py:100`) is the one function with per-server `try/except`, so one broken MCP server doesn't stop the others from listing their tools — but this function is **only called by `test.py`**, a manual diagnostic script, not by the live request path. The live path's `initialize_*` functions raise unguarded.

### `custom_weather_mcp_server.py` — the one MCP server you wrote yourself

```python
mcp = FastMCP("Weather MCP Server")

@mcp.tool()
def get_current_weather(city: str):
    response = requests.get("https://api.openweathermap.org/data/2.5/weather",
                             params={"q": city, "appid": OPENWEATHER_API_KEY, "units": "metric"})
    ...
```
`FastMCP` from the `mcp` package turns a plain Python function into an MCP tool via decorator — the `@mcp.tool()` decorator introspects the function signature (`city: str`) to build the tool's JSON schema automatically, and `mcp.run()` at the bottom starts a stdio server loop that speaks the MCP protocol over stdin/stdout. This is the clearest place in the repo to point to if asked "show me you understand MCP from the server side" — it's ~80 lines, two tools, no client-side complexity at all.

`get_forecast` slices to the first 5 entries (`data["list"][:5]`) — OpenWeather's free-tier forecast endpoint returns 3-hour interval data, so 5 entries ≈ next 15 hours, **not** 5 days. **Verify:** confirm this is the behavior you intended if you're asked "how many days of forecast do you show."

### `tools/flight_tool.py` — the deterministic location-resolution engine (NOT on the live path)

This is the most algorithmically dense file in the repo, and it's the one your resume bullets describe ("location engine mapping 25+ cities and 33 country aliases to IATA codes"). **Important, verified fact:** `backend.py` has these imports commented out:
```python
# from tools.tavily_tool import tavily_search
# from tools.flight_tool import search_flights
```
and nothing else in the repo imports from `tools.flight_tool` or `tools.tavily_tool` (confirmed by grep across the whole repository). **This module is fully built but not called by the live agent graph.** `flight_agent` in `backend.py` uses the cruder MCP-list-everything-and-let-the-LLM-guess approach instead (§4, step 3). This is the single most important thing in this document to internalize before an interview — see §7 and §12 for how to handle it if asked directly.

What the module actually does, for when you're asked to explain it (it's real, well-built code, just disconnected):

**Curated lookup tables** — verified counts (I ran a script against this exact file):
```python
COUNTRY_ALIASES = { "usa": "US", "uk": "GB", "uae": "AE", ... }   # 33 entries
CITY_MAIN_AIRPORT = { "dhaka": "DAC", "tokyo": "NRT", ... }        # 25 entries
COUNTRY_MAIN_AIRPORT = { "BD": "DAC", "IN": "DEL", ... }           # preferred hub per country
```

**`resolve_location_to_iata(location)`** (`tools/flight_tool.py:219`) — a layered fallback resolver:
1. If the raw input is exactly 3 letters and matches a known IATA code, return it immediately (`re.fullmatch(r"[A-Za-z]{3}", raw_location)`).
2. Clean the text (`clean_text`: lowercase, strip punctuation, drop filler words like "flight"/"trip"/"budget").
3. Check `CITY_MAIN_AIRPORT` (curated, O(1) dict lookup).
4. Check `COUNTRY_ALIASES`, then fall back to `pycountry.countries.lookup()`, then to a linear scan of all `pycountry.countries` looking for a substring match, then to a substring scan of `COUNTRY_ALIASES` — get a country code, then call `get_best_airport_for_country()`.
5. `get_best_airport_for_country()` checks a curated preferred-hub map first; if absent, does a **scored linear scan of the entire `airportsdata` database** (7,883 airports — verified by running `airportsdata.load("IATA")` and checking `len()`), scoring airports by whether "international"/"intl"/"capital" appears in the name.
6. Last resort: score every airport in the database by exact/substring city-name match plus "international" bonus, return the highest scorer.

This is a classic **gazetteer-based entity resolution** technique: instead of asking a model to guess, you maintain curated exact-match tables for the common/important cases (cheap, deterministic, 100% accurate for anything in the table) and fall back to fuzzy/heuristic scoring against a large reference database for the long tail. It's the textbook alternative to what `weather_agent`/`flight_agent` actually do (ask an LLM to eyeball the text and its data), and the tradeoffs are the crux of §7 and a strong "why X over Y" answer.

**A real, verified bug in this resolver:** step 1's raw 3-letter IATA check runs *before* the country-alias check. `airportsdata` happens to contain an airport whose IATA code is literally `USA` (a small airport in Colombia — I confirmed by loading `airportsdata.load("IATA")` and checking `"USA" in AIRPORTS`). So `resolve_location_to_iata("USA")` returns `"USA"` (a virtually-unknown regional airport) instead of resolving "USA" as a country alias to a major US hub (`JFK`, per `COUNTRY_MAIN_AIRPORT["US"]`). In practice this is mostly masked because real user queries go through `parse_route()`'s regex sentence-parsing first (e.g. "flights from India to USA"), which extracts `"usa"` as a bare token before word-boundary alias matching kicks in in some paths — but a direct call with the raw string `"USA"` **does** hit the bug. **Verify:** decide whether you'd call this "a known edge case" or "something I'd fix" if it comes up — either answer is fine, but know the mechanism cold.

`parse_route()` (`tools/flight_tool.py:323`) is a regex-based mini natural-language parser: it looks for "from X to Y", "to Y from X", "flights from X", "flights to X" patterns, plus a global-flights keyword list and a fallback "find any two known city/country mentions in the text" pass.

`search_flights()` (`tools/flight_tool.py:469`) is a **direct** (non-MCP) call to the AviationStack REST API using `requests.get`, entirely independent of `mcp_client.py`'s `aviation_mcp_call`. This confirms the project evolved from "call AviationStack directly" to "call AviationStack through an MCP server" — this file is the fossil of the earlier approach.

### `tools/tavily_tool.py` — same story, for Tavily

`tavily_search()` uses the native `tavily.TavilyClient` directly (not MCP, not `langchain-tavily`). Also unused (only referenced in a commented-out import in `backend.py`). Simple: `client.search(query, max_results=5)`, truncates each snippet to 300 characters.

### `mcp_client_test.py` and `test.py` — diagnostic scripts, not a test suite

`mcp_client_test.py` defines **its own separate** `MultiServerMCPClient` (Tavily-only) — a duplicate, older version of the Tavily wiring now in `mcp_client.py`. `test.py` just runs `asyncio.run(get_all_tools())` from the real `mcp_client.py` and prints whatever tool names come back. Neither file contains an `assert` or any pass/fail logic — see §9.

### Frontend — `templates/index.html`, `static/script.js`, `static/style.css`

Single-page app, no framework. Key behaviors:
- `thread_id` persistence is entirely client-side: `localStorage.getItem("travel_thread_id")` (`script.js:1`). There is no cookie, no auth, no server-issued session — anyone with the `thread_id` string can `POST` to `/api/travel` and continue that conversation.
- `showResult()` renders the LLM's markdown answer via `marked.parse(answer)` and injects it with `innerHTML` — **Verify/security note:** this is a direct XSS surface if the LLM ever echoes attacker-controlled HTML/script content back (e.g. via a crafted prompt-injection-style user query), since there's no sanitization step between `marked.parse()` and `innerHTML`. Whether this is exploitable depends on what the LLM can be made to output — worth having an opinion on if asked about security.
- `downloadPDF()` uses `html2pdf.js`, which screenshots the rendered `#pdfContent` div via `html2canvas` and assembles a PDF from the image — this means the "PDF" is image-based, not real selectable text, and any CSS/rendering quirk shows up baked into the PDF.

### `Dockerfile`

`python:3.11-slim` base, installs `build-essential`/`git`/`curl`, copies `requirements.txt` first (so Docker layer caching skips the pip install when only app code changes), then copies the rest and runs uvicorn. Standard, nothing unusual. **Verify:** note the base image is `3.11-slim` while `README.md` says "Python 3.10+" — minor inconsistency, not a bug, but know both numbers.

---

## 6. Core Techniques / Algorithms — Taught from First Principles

### 6.1 LangGraph's `StateGraph`: a shared-state DAG of pure(ish) functions

**First principles:** A `StateGraph` is a directed graph where nodes are functions of the form `f(state) -> partial_state_update`, and edges define execution order. The graph engine (a) starts at `START`, (b) calls each node in turn, (c) merges each node's returned dict into a single shared state object using per-field **reducers**, and (d) checkpoints the state after each step if a checkpointer is attached. A reducer answers "when two updates to the same field arrive, how do they combine?" — the default is "last write wins" (overwrite); `operator.add` (used here for `messages`) means "concatenate."

This is a generalization of a plain sequential chain: a chain is just a `StateGraph` where every node has exactly one incoming and one outgoing edge (which is exactly what this repo's graph is — see the note in §2). The extra power LangGraph offers over a plain chain — conditional edges (`add_conditional_edges`, to route based on state, e.g. skip the flight agent if the query has no travel dates), parallel fan-out/fan-in (multiple nodes reading the same upstream state concurrently, mentioned as a concrete opportunity in §10), and per-node checkpointing (resume from a specific node, not just "the whole conversation") — is **available in the library** but **not exercised in `backend.py`**. Know the difference between "I used LangGraph" and "I used LangGraph's actual differentiating features" — be ready to say honestly that this graph is currently linear, and articulate what you'd change (see §7, §10).

**Where it's used:** `backend.py:326-356`, the whole node/edge wiring described in §5.

### 6.2 Model Context Protocol (MCP): a standard tool-calling boundary

**First principles:** before MCP, if you wanted an LLM app to call a "hotel search" tool, you'd write a Python function, describe its schema by hand (or via a decorator specific to your framework), and that description/implementation was tightly coupled to your codebase. MCP standardizes this: a **server** exposes a set of *tools* (name + JSON schema + implementation) over a defined transport; a **client** connects to any number of servers, calls `list_tools()` to discover what's available, and calls `tools/call` to invoke one, entirely independent of what language/process/machine the server runs on. This is the same "protocol not implementation" idea as REST or LSP — it buys you swappability (you can point at a different weather provider's MCP server without touching your agent code, as long as tool *names* line up) and reuse (a third party publishes an `aviationstack-mcp` package; you consume it with zero integration code of your own beyond a config entry).

**Transports actually used in this repo, all three demonstrated:**
- **`stdio`** — the client spawns a subprocess and talks MCP over its stdin/stdout. Used for `aviationstack` (`uvx aviationstack-mcp`, a published PyPI package) and for `weather` (this repo's own `custom_weather_mcp_server.py`, launched with `sys.executable` so it runs under the same interpreter/venv as the main app).
- **`streamable_http`** — the client makes HTTP requests to a remote, already-running MCP server. Used for `tavily`, pointed at Tavily's own hosted endpoint (`https://mcp.tavily.com/mcp/`), with the API key passed as a query parameter.

**Tradeoff you should be able to state plainly:** MCP adds a real hop — either a subprocess spawn + IPC (stdio) or a network round trip (HTTP) — *on top of* whatever the underlying API call would have cost anyway. For `stdio` servers specifically, cold-start subprocess spawn latency is paid once (cached in the module-level globals in `mcp_client.py`) but that means the **first** request in a fresh process pays extra latency the rest don't. The payoff is decoupling — you could swap AviationStack for a different flight-data MCP server, or swap OpenWeather for a different weather MCP server, by editing config/one file, without touching `backend.py`'s agent logic at all, as long as the new server exposes similarly-named tools.

**Where it's implemented:** server side, `custom_weather_mcp_server.py` (§5); client side, `mcp_client.py`'s `MultiServerMCPClient` config (§5).

### 6.3 Checkpointed conversation state (Postgres-backed)

**First principles:** an LLM has no memory between calls — every invocation is stateless unless you re-supply the prior context. "Persistent conversation" means externally storing a snapshot of state (here: the `TravelState` dict, principally the `messages` list) keyed by some conversation identifier, then reloading + merging it on the next turn. LangGraph's checkpointer abstraction does this automatically at the graph-execution layer: `PostgresSaver` serializes state to Postgres rows keyed by `thread_id` (passed via `config={"configurable": {"thread_id": ...}}`) after each node transition.

**Why Postgres over, say, an in-memory dict or Redis:** durability across process restarts (a redeploy doesn't wipe conversations) and it's already a dependency-light choice for a project this size (no new infra beyond a DB you likely already need). The **cost**: every node transition is now a DB write, and — as noted in §5 — this repo opens exactly **one** `psycopg` connection at import time and reuses it for the life of the process; no pool. Under concurrent requests, that single connection becomes a shared, potentially serializing resource. This is a very fair "what would break under load" answer (§10).

### 6.4 Gazetteer / rule-based entity resolution vs. LLM-based extraction

**First principles:** there are two broad ways to pull a structured entity (like "which city does this text refer to") out of free text. (a) **Rule-based / gazetteer lookup**: maintain a reference table (a gazetteer) of known entities and match against it, with fallback heuristics (fuzzy substring match, scoring) for anything not in the table — fast, deterministic, cheap, 100% explainable, but only as good as the table's coverage and the fallback heuristics. (b) **Model-based extraction**: hand the raw text to an LLM and ask it to output the entity — handles arbitrary phrasing and typos gracefully, but is non-deterministic, costs a model call (latency + money), and can hallucinate or misread.

**This repo actually contains both, and uses only one of them live:**
- `tools/flight_tool.py`'s `resolve_location_to_iata` / `parse_route` = approach (a), unused (§5).
- `mcp_client.py`'s `extract_destination()` = approach (b) — a single `llm.invoke(prompt)` asking the model to "extract only the destination city or country" — this is what `weather_agent` actually calls, live, every request.

Being able to name both approaches, say which one is live, and argue the tradeoff (deterministic-but-needs-a-curated-table vs. flexible-but-nondeterministic-and-slower) is probably the single strongest thing you can demonstrate about this codebase in an interview, because it's a real fork in the road that already exists in your own repo.

### 6.5 `asyncio.run()` inside a running event loop, patched by `nest_asyncio`

**First principles:** Python's `asyncio.run()` creates a *new* event loop, runs your coroutine to completion, and closes the loop — and it explicitly refuses to be called if a loop is *already running* in the current thread (raises `RuntimeError: asyncio.run() cannot be called from a running event loop`). FastAPI/uvicorn routes declared `async def` execute inside uvicorn's already-running event loop. This repo's LangGraph node functions (`flight_agent`, `hotel_agent`, `weather_agent`) are plain **synchronous** functions that internally call `asyncio.run(some_async_mcp_call())` — so when the whole chain is invoked from inside `async def travel_planner(...)`, you get exactly the nested-loop situation `asyncio.run()` is built to reject.

`nest_asyncio.apply()` (`app.py:14-15`) monkey-patches `asyncio` so that a loop *can* be re-entered — `asyncio.run()` (and `loop.run_until_complete()`) will work even when called from inside a loop that's already running, by (conceptually) letting the inner call drive the same underlying loop instead of demanding a fresh one. It's a well-known, widely-used patch for exactly this "sync code calling async code, inside an async framework" mismatch — but it is a global monkey-patch affecting the whole process's asyncio behavior, not a scoped fix.

**The more idiomatic alternative** (this is a genuinely strong "what would you change" answer): make the node functions `async def`, `await` the MCP calls directly instead of wrapping them in `asyncio.run()`, and call `travel_graph.ainvoke(...)` instead of `.invoke(...)` in `run_travel_agent`. That removes the need for `nest_asyncio` entirely and is the pattern LangGraph itself documents for async tool use. **Verify/Inferred:** I can't know why the sync + `asyncio.run()` + `nest_asyncio` path was chosen over native async — a reasonable, honest answer in an interview is "it was the fastest way to bolt async MCP calls onto sync-looking agent functions, and I'd refactor to native async node functions given more time."

### 6.6 Prompt templating with truncated tool output

Every agent that hits the LLM (`FLIGHT_AGENT_PROMPT`, the itinerary prompt, the final prompt) follows the same shape: an f-string/`.format()` template with the user's query and upstream results interpolated in, sent as a `HumanMessage` alongside a `SystemMessage` persona. `flight_agent` truncates its two big data blobs to `[:3000]` characters each — a manual, character-count-based approximation of "keep this within the model's context budget and keep cost down," rather than a token-aware truncation. **Tradeoff:** cheap and simple, but if AviationStack's airport/airline list ordering puts the relevant entry past character 3000, the LLM never sees it and will effectively guess.

---

## 7. Design Decisions & Tradeoffs

| Decision | Alternative(s) | What you gained | What you gave up | When the alternative wins |
|---|---|---|---|---|
| **MCP for Tavily/AviationStack/Weather** instead of calling their SDKs/REST APIs directly | Direct SDK calls (which is literally what `tools/flight_tool.py` and `tools/tavily_tool.py` do — the fossil of the earlier approach) | Provider-agnostic tool interface; swap a provider by editing one config block; reusable third-party MCP servers (`aviationstack-mcp`) need zero integration code | An extra process/network hop per tool call; three different transport mechanisms to reason about and debug; more moving parts to fail (subprocess didn't start, remote endpoint down, schema mismatch) | When you have exactly one fixed provider forever and performance is the only concern, direct SDK calls are simpler and faster — MCP earns its keep when you expect to swap providers or want to reuse someone else's server |
| **Linear `StateGraph`** (5 nodes, one path) instead of a plain function pipeline or a branching graph | A simple Python function chain (`flight(); hotel(); weather(); ...`) would produce identical behavior today, since there's no branching | Per-node checkpointing "for free"; a clear place to later add conditional routing or parallel branches without a rewrite | The current code pays LangGraph's abstraction overhead (state dict merging, reducers, graph compilation) without using any of its unique features yet | The branching graph wins the moment you add real conditional logic — e.g. skip `flight_agent` for a "just weather for Tokyo" query, or fan `flight_agent`/`hotel_agent`/`weather_agent` out in parallel since none of them depend on each other's output today (verified: none of the three reads another's result field — see §10) |
| **Groq (`llama-3.3-70b-versatile`)** as the LLM | GPT-4-class models, Claude, a smaller/local model | **Inferred (not in code):** Groq's LPU-based inference is known for very low per-token latency, which matters when a single request triggers 4 sequential LLM calls | **Inferred:** a 70B open-weight model tuned by Meta/served by Groq is not guaranteed to match GPT-4/Claude-class reasoning on complex multi-constraint tasks like budget-aware itinerary planning; no evaluation/benchmark exists in this repo comparing model choices | A slower-but-stronger model wins if itinerary quality/reasoning correctness turns out to matter more than the sub-second-per-call latency Groq buys you — **Verify:** you'd need to actually compare outputs to defend this |
| **A deterministic location-resolution engine was built (`tools/flight_tool.py`) but never wired into the live pipeline** — instead `flight_agent` hands the LLM a truncated dump of all airports/airlines, and `weather_agent` uses a single LLM call (`extract_destination`) to find the destination | Wire `resolve_location_to_iata`/`parse_route` into `flight_agent` (deterministic route resolution) and/or into `weather_agent` (deterministic city resolution before hitting OpenWeather) | Current approach needed zero query-parsing/integration work per agent — the LLM does all the "understanding" | Current approach is non-deterministic (same query might resolve differently across calls), wastes LLM context tokens on irrelevant airports/airlines, and has no test coverage on the actual decision (which airport did it pick, and why) — versus the built resolver, which is fast, free, deterministic, and (per my own 37-query offline test — §9) accurate | The deterministic resolver wins whenever you need reproducibility, speed, or lower cost — the honest answer in an interview is that this integration is unfinished, and finishing it is the highest-leverage single improvement available in the repo (see §11) |
| **Client-side PDF export** (`html2pdf.js`, screenshot-based) instead of server-side PDF generation | A server-side library (e.g. `reportlab`, `weasyprint`) rendering the markdown answer to a real, text-selectable PDF | No backend dependency, no server load for exports, works offline once the page is loaded | Image-based PDF (not selectable text, larger file size), fragile to CSS/rendering quirks (`html2canvas` limitations), no control over PDF quality server-side | Server-side generation wins if you need accessible/selectable/searchable PDFs, or want consistent output independent of the user's browser/rendering engine |
| **`thread_id` persisted in browser `localStorage`, generated server-side but never authenticated** | A real session/auth system (cookies + server-side session table, or a JWT) | Zero auth complexity, works instantly for a demo/personal project | Anyone who obtains a `thread_id` (e.g., by guessing — it's a `uuid4().hex`, so guessing is infeasible — but also anyone who can read another user's `localStorage`/network traffic, or who is handed the ID) can continue that conversation; no user-level isolation or rate limiting | A real auth layer wins the moment this becomes multi-tenant/production, where conversation privacy or abuse prevention matters |
| **Single global `psycopg` connection**, not a pool, despite `psycopg_pool` being a listed dependency | `psycopg_pool.ConnectionPool`, explicitly recommended by `langgraph-checkpoint-postgres` for concurrent use | Simplicity — one line to open a connection, no pool lifecycle to manage | Under concurrent FastAPI requests, all checkpoint reads/writes serialize through one connection — a real scaling ceiling (§10) | A pool wins as soon as you expect more than a handful of concurrent users |

---

## 8. Edge Cases, Error Handling & Failure Modes

**What the code guards against:**
- Empty/whitespace-only `message` → `app.py` returns HTTP 400 before touching the graph.
- Missing `GROQ_API_KEY` / `DATABASE_URL` → both `raise ValueError` at **import time**, so the whole app refuses to start rather than failing individual requests later (fail-fast, arguably the right call here).
- `flight_agent`'s AviationStack calls are wrapped in `try/except Exception` — any failure there degrades gracefully into an error string in `flight_results` rather than crashing the graph.
- `get_all_tools()` in `mcp_client.py` isolates per-server failures with `try/except` **but this is only used by the manual diagnostic script `test.py`**, not the live request path.
- `tools/flight_tool.py`'s `search_flights()` checks for a missing API key up front and returns a friendly message; wraps the HTTP call in `try/except requests.exceptions.RequestException` and a `ValueError` catch for bad JSON. (Unused live, but well-defended in isolation.)

**What it does not guard against:**
- `hotel_agent`, `weather_agent`, `itinerary_agent`, `final_agent` have **no** error handling at all. If Tavily's MCP endpoint times out, or OpenWeather returns a non-200 (`custom_weather_mcp_server.py`'s `get_current_weather` just returns OpenWeather's raw error dict rather than raising, but `get_forecast` will raise a `KeyError` on `data["list"]` if OpenWeather returned an error payload instead of forecast data — **verified from the code**, since there's no status-code check before indexing), or the LLM call fails/times out — the exception propagates all the way to `app.py`'s generic `except Exception` and becomes an HTTP 500 with the raw exception string exposed to the client.
- No input length limit, no content moderation, no rate limiting on `/api/travel` — a user can send an arbitrarily large or repeated payload.
- `resolve_location_to_iata`'s bare-3-letter-code shortcut bug (§5) — a real, demonstrable incorrect-result case, not just a hypothetical.
- `get_best_airport_for_country()` can return `None` if no candidate airport matches the country code format used in `airportsdata` (e.g., a mismatch between `pycountry`'s alpha-2 codes and however `airportsdata` records `country`) — silently falls through to "no airport filter," which means `search_flights` would return global/unfiltered flight results instead of an explicit "couldn't resolve" message.
- No idle/dead MCP subprocess cleanup logic visible — the stdio-spawned `aviationstack`/`weather` server processes are cached in module globals for the life of the app process; **Verify:** what happens to these subprocesses on app shutdown/restart (not something I can determine from static code alone).
- `messages` list uses `operator.add`, meaning it grows unbounded across a very long-lived `thread_id` conversation — nothing trims or summarizes old messages, so an extremely long-running conversation would eventually push prompt sizes up (this compounds with the itinerary/final-agent prompts, which already stuff several other fields' full text in).

---

## 9. Testing

**What actually exists:** `test.py` and `mcp_client_test.py` are **smoke-test scripts, not a test suite** — no `pytest`, no `unittest`, no `assert` statements anywhere in the repository (verified by reading both files in full — §5). Running `test.py` prints whatever MCP tool names come back; a human has to look at the output and judge whether it looks right. `mcp_client_test.py` additionally duplicates client setup that now differs from the real `mcp_client.py` (Tavily-only, an older/parallel implementation) — running it doesn't actually validate the live code path.

**What this protects:** essentially nothing automatically. It gives you a manual way to check "is MCP wired up at all" during development, but there is no CI, no regression protection, and no coverage of the agent logic, prompts, error paths, or the (unused) `tools/flight_tool.py` resolver.

**What I verified myself, outside the repo, during this conversation (not committed, not part of the codebase — cite carefully if asked):** I wrote a throwaway script exercising `resolve_location_to_iata` against 37 realistic destination strings (curated cities, curated country aliases, pycountry-fallback countries, direct IATA codes, mixed case) and got 37/37 correct, offline, no API keys required. This demonstrates the *resolver itself* is solid — it does **not** demonstrate anything about the live pipeline, since that resolver isn't called from `backend.py`. If asked "did you test this," the honest, accurate answer is: "the deterministic resolver has no committed tests, but I hand-verified its correctness against ~37 cases; the live LLM-based agents have no automated tests at all, just manual smoke scripts."

**Highest-value gap to name unprompted if asked "what would you test first":** unit tests for `tools/flight_tool.py`'s pure functions (`clean_text`, `country_name_to_code`, `resolve_location_to_iata`, `parse_route`) — they're deterministic, side-effect-free (aside from the `AIRPORTS`/`pycountry` static data load), and the easiest thing in the repo to actually assert against.

---

## 10. Performance & Scale

**Verify — no measured numbers exist.** I could not run the live pipeline (no `.env`, no API keys, no reachable Postgres instance in this environment), so there is no real latency/throughput number to report. Everything below is a structural analysis of what the code *does*, which determines the shape of the bottleneck even without a stopwatch.

**Structural latency facts (verified by reading the call graph):**
- The pipeline makes **4 sequential LLM calls** per request (`flight_agent`, `extract_destination` inside `weather_agent`, `itinerary_agent`, `final_agent`) plus **5 external tool calls** (2 AviationStack list calls, 1 Tavily search, 2 OpenWeather calls) — and every one of them runs **strictly one after another**, because the graph is a straight line and every node blocks on `asyncio.run(...)` before returning.
- `flight_agent`, `hotel_agent`, and `weather_agent` **do not read each other's output** — verified: `hotel_agent` only reads `state["user_query"]`; `weather_agent` only reads `state["user_query"]`; only `itinerary_agent` (the 4th node) actually consumes `flight_results`/`hotel_results`/`weather_results` together. This means these three nodes are **independent and could run concurrently** (e.g., via `asyncio.gather`, or LangGraph fan-out from `START` into three parallel branches that join before `itinerary_agent`) — today they're serialized for no data-dependency reason. This is the single biggest, most concrete latency win available, and a great answer to "how would you make this faster."
- `flight_agent` re-fetches the **entire** airport and airline dataset from AviationStack on every single request (`aviation_mcp_call("list_airports")`/`"list_airlines"`), with no caching — this is almost certainly close-to-static reference data that changes rarely, so there's no reason to refetch it per-request. An in-memory TTL cache (or Redis) would cut real network/API work substantially.
- No streaming: the client gets nothing until all 5 nodes finish — for a multi-second-plus pipeline (4 LLM calls + several network calls), the UI just shows a spinner the whole time (`static/script.js`'s `setLoading`), with no incremental "flight info ready, still working on hotels..." feedback, even though the underlying data *is* produced incrementally node-by-node.

**Concurrency / scale ceiling:**
- **Single global Postgres connection** (§5, §7) is the clearest ceiling — under N concurrent requests, all N pipelines' checkpoint writes contend for one connection. `psycopg_pool` is installed but unused; swapping to a `ConnectionPool` is a small, high-value fix.
- Module-level MCP tool caches (`aviation_tools`, `weather_tool`, `search_tool` in `mcp_client.py`) mean the underlying MCP client/subprocess is shared process-wide — fine for read-mostly tool metadata, but **Verify:** whether the underlying `langchain_mcp_adapters` tool objects are safe for concurrent `ainvoke()` calls from multiple simultaneous requests; I could not verify this without running concurrent load.
- No rate limiting/backpressure on `/api/travel` — nothing stops many simultaneous requests from each spinning up their own full 4-LLM-call pipeline.

**What would break first at higher scale (best-supported guess, ranked):** (1) the single DB connection serializing checkpoint I/O, (2) uncapped concurrent LLM/API spend with no request queuing or rate limiting, (3) the redundant full-airport-list refetch per request adding avoidable AviationStack API load.

---

## 11. Limitations & Future Work (honest self-critique)

1. **The deterministic location-resolution engine (`tools/flight_tool.py`) is built but not integrated** — this is the biggest gap between "what the resume says" and "what the running app does." Wiring `resolve_location_to_iata`/`parse_route` into `flight_agent` (and possibly `weather_agent`, replacing/supplementing `extract_destination`) would make flight/weather targeting deterministic, cheaper (fewer/smaller LLM prompts), and testable.
2. **No automated tests** — zero `assert`s in the repo (§9). Start with the pure functions in `tools/flight_tool.py`.
3. **No connection pooling** for Postgres despite the dependency being present (§7, §10).
4. **No parallelism** across the three independent data-gathering agents (§10) — free latency win sitting unused in the current linear graph.
5. **No caching** of near-static reference data (airport/airline lists refetched every request).
6. **No auth, no rate limiting** — `thread_id` is an unauthenticated bearer token for a conversation; fine for a personal/demo project, not production-ready as-is.
7. **The `llm_calls` counter is unreliable as an observability metric** — it's numerically correct today only by coincidence (§5); it should either be computed by actually counting `llm.invoke` calls (e.g., a wrapper/callback) or removed rather than trusted.
8. **No streaming UX** — full pipeline latency before any output reaches the user.
9. **Dependency hygiene** — `langchain-community`, `langchain-tavily`, `psycopg_pool`, and the entire `tools/tavily_tool.py`/`tools/flight_tool.py`/`mcp_client_test.py` files are dead weight relative to the live path; worth pruning or explicitly documenting as "kept for a planned future integration."
10. **Weak error boundaries** — only `flight_agent` degrades gracefully; every other node's failure becomes a raw HTTP 500 with exception text exposed to the client (§8).
11. **XSS surface in the frontend** — `marked.parse(answer)` piped straight into `innerHTML` with no sanitization (§5).
12. **Client-side-only PDF export** produces an image-based, not text-selectable, PDF (§7).

---

## 12. Anticipated Interview Questions

**Architecture / big picture**

- **Q: Walk me through what happens when I submit a travel request.**
  A: Trace §4 verbatim — FastAPI validation → `run_travel_agent` builds initial state and a `thread_id` → LangGraph runs 5 nodes in a fixed line (flight → hotel → weather → itinerary → final) → each of the first three nodes calls out through MCP to a real API, the last two are pure LLM synthesis → Postgres checkpoints state after each step → JSON response back to the browser.
  *Follow-up: "Do flight, hotel, and weather depend on each other?"* → No — verified none of them read each other's state fields; they're serialized today only because the graph is linear, not because of a real data dependency (§10). That's the most concrete performance improvement available.

- **Q: Why LangGraph instead of a plain function pipeline?**
  A: Be honest per §7 — today's graph is linear, so a plain chain would behave identically. What LangGraph adds *right now* is per-node checkpointing to Postgres for free. The real payoff — conditional routing, parallel branches — is available in the library but not yet used here; that's a concrete improvement you can describe, not something you have to pretend is already done.

- **Q: Why MCP instead of just calling the Tavily/AviationStack/OpenWeather SDKs directly?**
  A: §7's MCP row — decoupling and swappability, at the cost of an extra subprocess/network hop. Point out that the repo literally contains the "before" version too (`tools/flight_tool.py`, `tools/tavily_tool.py`, direct REST/SDK calls, now unused) — you can speak concretely to both approaches because you have both in front of you.

**"Why X over Y"**

- **Q: Why Groq / `llama-3.3-70b-versatile` instead of GPT-4 or Claude?**
  A: State plainly this is inferred, not documented in code: Groq's inference speed is the likely draw, especially with 4 sequential LLM calls per request. Be ready to admit you haven't benchmarked output *quality* against a stronger model — that's a fair, honest gap (§7).

- **Q: Why does the flight agent fetch the entire airport list instead of resolving the specific route deterministically?**
  A: This is the trap question — answer it directly, don't dodge. "It doesn't currently use the deterministic resolver I built in `tools/flight_tool.py` — that module exists, is accurate on the cases I tested (37/37 offline), but was never wired into the live `flight_agent`. Today the agent hands the LLM a truncated list of all airports/airlines and asks it to infer the right one, which is simpler to wire up but non-deterministic and wastes context tokens. Integrating the resolver is the highest-leverage fix I'd make next." This is a *much* stronger answer than pretending the resolver is live — interviewers who've read your code (or ask you to open it) will find the commented-out import in 10 seconds.

**Debugging / "what if"**

- **Q: A user says the app hung and never responded. Where do you look first?**
  A: Given no streaming and 4 sequential LLM calls plus several network calls with no timeouts visible in the LLM/Tavily/weather calls (only `search_flights`'s direct `requests.get` in the unused `tools/flight_tool.py` has an explicit `timeout=30` — the *live* MCP calls have no visible timeout wrapping in `mcp_client.py`), the likely culprit is one of the live MCP calls or the Groq call hanging with no timeout to bound it. **Verify:** confirm whether `langchain_mcp_adapters`/`ChatGroq` apply their own default timeouts under the hood — I could not find an explicit one in this repo's code.

- **Q: What happens if two people hit `/api/travel` at the same time?**
  A: Both run the full pipeline concurrently (FastAPI is async, `uvicorn` handles concurrent requests). The shared risk points: the single global Postgres connection (§10) and the module-level MCP tool-object caches in `mcp_client.py` — first request to hit a given server "wins" the lazy-init race, no lock is taken (§5), worth flagging as unverified-under-load rather than claiming it's definitely broken.

- **Q: How would you make this faster?**
  A: In order of leverage: (1) run `flight_agent`/`hotel_agent`/`weather_agent` concurrently since they're independent (§10); (2) cache the airport/airline lists instead of refetching every request; (3) switch `asyncio.run()`-in-sync-nodes to native `async def` nodes + `ainvoke()`, dropping `nest_asyncio` (§6.5); (4) stream partial results to the frontend as each node completes instead of waiting for `final_agent`.

**Scaling**

- **Q: What breaks first if this got 100x traffic?**
  A: §10's ranked list — single DB connection, then unmetered LLM/API spend with no rate limiting, then redundant AviationStack calls.

**Testing / quality**

- **Q: How is this tested?**
  A: Straight answer per §9 — it isn't, formally. `test.py`/`mcp_client_test.py` are manual smoke scripts. You personally hand-verified the location resolver (37/37, offline) but that's not in the repo's test suite and doesn't cover the live LLM-based path. Name the pure functions in `tools/flight_tool.py` as the easiest, highest-value place to add real unit tests.

**Tougher follow-ups an interviewer might chain on:**
- *"If the resolver is more reliable, why not just use it and skip the LLM guesswork for flights entirely?"* → Because the resolver only gets you an IATA code — it doesn't generate the qualitative guidance (`FLIGHT_AGENT_PROMPT` asks for airlines serving the route, typical duration, fare range, booking advice, peak-season warnings) that the current LLM-based step produces. The strongest design combines both: use the resolver for deterministic `dep_iata`/`arr_iata`, then still use the LLM to *reason* about that specific route instead of a truncated global list.
- *"Your `llm_calls` count is right — so is it actually a bug?"* → Walk through §5's table: it's right for the wrong reasons (one omission cancels one phantom increment). If you fixed either bug alone, the total would go visibly wrong, which proves it's not a reliable mechanism, just a fluke — a metric that happens to read correctly today isn't the same as a metric you can trust across future changes.
- *"Could someone read another user's conversation?"* → Yes, in principle, if they obtain the `thread_id` (§7/§8) — it's a random `uuid4().hex` (infeasible to guess), but there's no authentication tying a `thread_id` to a specific user/session beyond "whoever holds the string." Fine for a personal project; call out explicitly as not production-ready for multi-tenant use.

---

## 13. Glossary

- **LangGraph** — a library for building LLM applications as an explicit graph of nodes (functions) and edges (execution order) operating over a shared, mergeable state object, with optional checkpointing.
- **LangChain** — the broader framework LangGraph is built on top of; supplies message types (`HumanMessage`, `AIMessage`, `SystemMessage`), chat-model wrappers, etc.
- **`StateGraph`** — LangGraph's core graph class; you add nodes and edges to it, then `.compile()` it into a runnable graph.
- **Reducer** — a function that defines how a node's partial state update combines with the existing value for a field (default: overwrite; `operator.add` here: append/concatenate — used for the `messages` field).
- **Checkpointer** — a LangGraph component that persists graph state after each node executes, keyed by a conversation/thread identifier, enabling resumability and durability. `PostgresSaver` here backs it with a real database.
- **Thread ID** — the key used to partition/persist a specific conversation's state in the checkpointer; generated client-request-time in this repo as `f"user_{uuid.uuid4().hex}"`.
- **MCP (Model Context Protocol)** — a standardized client/server protocol for exposing "tools" (name, JSON schema, implementation) to an LLM application, independent of transport or implementation language.
- **`stdio` transport (MCP)** — the client spawns the server as a subprocess and communicates over its standard input/output streams.
- **`streamable_http` transport (MCP)** — the client communicates with an already-running, remote MCP server over HTTP.
- **`uvx`** — a tool (from the `uv` Python packaging ecosystem) that runs a Python package's CLI entry point in an ephemeral, isolated environment without a manual install step; used here to launch `aviationstack-mcp`.
- **FastMCP** — a decorator-based helper (from the `mcp` package) for turning plain Python functions into MCP tools with auto-generated schemas, and running an MCP server loop; used in `custom_weather_mcp_server.py`.
- **Groq** — an inference provider known for very low-latency LLM serving via custom hardware (LPUs); here serves `llama-3.3-70b-versatile`.
- **`ChatGroq`** — LangChain's chat-model wrapper for calling Groq's API in the standard LangChain `.invoke()` interface.
- **IATA code** — the 3-letter airport identifier standard (e.g. `NRT` for Tokyo Narita) maintained by the International Air Transport Association; the target format of this project's location-resolution logic.
- **Gazetteer-based resolution** — resolving free-text mentions of named entities (here: places) via lookup against a curated reference list, with fallback fuzzy/heuristic matching for entries not in the list.
- **`pycountry`** — a Python package providing ISO 3166 country data (names, alpha-2/alpha-3 codes); used as a fallback in the location resolver.
- **`airportsdata`** — a Python package providing a static database of world airports keyed by IATA/ICAO code; used as the fallback data source in the location resolver.
- **`TypedDict`** — a Python typing construct describing a dict's expected keys/value types; used for `TravelState`, LangGraph's state schema in this repo.
- **`Annotated[...]`** — Python typing syntax used here to attach a reducer function (`operator.add`) to a specific state field's type.
- **ASGI** — the async server interface standard FastAPI/Uvicorn implement (successor to WSGI, adds native async support).
- **Pydantic `BaseModel`** — the data-validation base class FastAPI uses to parse and validate incoming JSON request bodies (`TravelRequest` here).
- **Event loop (asyncio)** — the core object that schedules and runs coroutines in Python's `asyncio`; only one can normally run per thread at a time, which is the root constraint `nest_asyncio` works around (§6.5).
- **`nest_asyncio`** — a library that monkey-patches `asyncio` to permit reentrant/nested event loops, used here so synchronous LangGraph node functions can call `asyncio.run()` from within FastAPI's already-running loop.
- **`dict_row`** — a `psycopg` row factory that returns each database row as a `dict` instead of a tuple; configured on this project's Postgres connection.
- **`html2pdf.js` / `html2canvas`** — client-side JS libraries that rasterize a DOM element to an image/canvas and assemble it into a PDF entirely in the browser, no server involvement.

---

## Everything I Was Uncertain About or Could Not Verify — Check These Yourself

- **Any real latency/throughput number.** No `.env`, no API keys, no reachable Postgres instance existed in this environment, so nothing in §10 is a measurement — it's all structural inference from the code. Run the app yourself with real keys and time a few requests before an interview.
- **Why Groq specifically was chosen over another LLM provider.** Not stated anywhere in code, comments, or README — I inferred "likely latency," but you should have your own real reason ready.
- **Why the deterministic resolver (`tools/flight_tool.py`) was built and then not wired in.** I can see *that* it's disconnected (verified by grep — no live imports), but not *why* — was it superseded by the MCP approach, built for a future integration that didn't land, or something else? You know this history; I don't.
- **Whether `resolve_location_to_iata`'s "USA" bug has been previously noticed/is a known issue**, or whether I'm the first to trip it. I only verified the mechanism (regex-fullmatch-before-alias-check + a coincidental real airport code `USA` in `airportsdata`), not its history.
- **Behavior of MCP subprocess lifecycle** (the `aviationstack`/`weather` stdio servers) on app shutdown, restart, or crash — not visible from static code.
- **Whether concurrent requests actually cause contention** on the single global Postgres connection or the shared MCP tool-object caches in practice — I reasoned about this structurally (§10) but did not load-test it.
- **Whether `ChatGroq`/`langchain_mcp_adapters` apply any default timeouts** to their calls — I could not find an explicit timeout configured anywhere in the live MCP/LLM call path (only the unused `tools/flight_tool.py`'s direct `requests.get` has one), but the underlying libraries may set their own defaults I can't see from this codebase alone.
- **The actual git history/development narrative.** `git log` shows only two generic commits (`done`, `Create sample.py`) — the real development history (including whatever commits produced `tools/flight_tool.py` before it was superseded) isn't visible from this repository's current commit log, so I could not use it as evidence for anything above.
- **`get_forecast`'s "5 entries" behavior** — I confirmed from OpenWeather's well-known API shape that the free-tier forecast endpoint returns 3-hour intervals, so 5 entries ≈ 15 hours, not 5 days, but I did not call the live API to confirm the exact interval for your specific API plan/tier.
- **Whether `langchain-community`/`langchain-tavily`/`psycopg_pool` are truly fully unused**, versus being pulled in transitively by another dependency for a reason not visible in application code — I verified no direct import exists anywhere in this repo via grep, but could not fully audit every transitive dependency's own requirements.
