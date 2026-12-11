# TripMate AI — Interview Prep

Built from a full read of every source file in this repository: `app.py`, `backend.py`, `mcp_client.py`, `mcp_client_test.py`, `custom_weather_mcp_server.py`, `tools/flight_tool.py`, `tools/tavily_tool.py`, `tools/__init__.py`, `test.py`, `sample.py`, `templates/index.html`, `static/script.js`, `static/style.css`, `Dockerfile`, `.dockerignore`, `requirements.txt`, `README.md`, `LICENSE`. Nothing else was in scope (no notebooks, no config beyond what's listed, no `.env` — there isn't one in this repo).

**A framing note before you read further, so the "quant/algo" angle doesn't feel like a stretch:** this codebase has no quantitative-finance content — no market data, no pricing models, no statistics-heavy modeling. There is no classical ML either (no `scikit-learn`, no training loop, no embeddings, no vector store). What it *does* have that's fair game for a "quant/algo" interviewer: real algorithmic design (a scored heuristic search over a 7,883-row dataset, a regex-based mini natural-language parser, a graph/state-machine execution model) and real complexity/data-structure questions you can be asked to reason about on a whiteboard. Section 5's "quant/algo" questions are framed that way — data structures, algorithms, and complexity — not options pricing. Worth saying this out loud if an interviewer's "quant" expectations are finance-specific; better to set that expectation than to overreach.

---

## 1. Project Overview

### What it does, in plain language

TripMate AI is a web app where someone types one sentence describing a trip — *"Plan a complete 7 days Japan trip from Bangladesh including flights, hotels and sightseeing under 2 lakhs"* — and gets back a single formatted plan covering flight guidance, hotel suggestions, current weather and a short forecast, and a day-by-day itinerary. It's for anyone who'd otherwise open five browser tabs (a flight search site, a hotel site, a weather app, a maps app, a notes doc) to plan a trip; this collapses that into one request/response loop.

Under the hood it's a small multi-agent LLM application: a fixed pipeline of five steps ("agents"), each one either fetching real data from an external API or asking an LLM to reason/write. It's not a single prompt to ChatGPT — it's an orchestrated sequence with its own state, its own persistence layer, and its own tool-calling protocol.

### The end-to-end architecture, walked through for someone who's never seen it

**1. The browser** (`templates/index.html` + `static/script.js`, no framework, just vanilla JS) has a textarea and a "Generate Plan" button. Clicking it calls `sendMessage()`, which does a `fetch()` `POST` to `/api/travel` with `{message, thread_id}` — `thread_id` comes from `localStorage` if this browser has talked to the app before, otherwise it's `null`.

**2. FastAPI** (`app.py`) receives that POST in `travel_planner()`. It validates the body against a Pydantic model (`TravelRequest`), rejects an empty message with HTTP 400, and otherwise calls straight into `run_travel_agent()`.

**3. `run_travel_agent()`** (`backend.py`) is the bridge between the web layer and the agent layer. If there's no `thread_id` yet, it mints one (`f"user_{uuid.uuid4().hex}"`). It builds a starting state dict and calls `travel_graph.invoke(state, config={"configurable": {"thread_id": thread_id}})` — a **synchronous, blocking** call into a **LangGraph** graph.

**4. The LangGraph graph** is five nodes wired in a straight line: `flight_agent → hotel_agent → weather_agent → itinerary_agent → final_agent`. Each node is a plain Python function that takes the current state dict and returns a partial update to merge in. Nothing branches — every request runs all five nodes, in this order, every time.

**5. Three of those nodes call out to real data**, and none of them call the external API directly — they go through the **Model Context Protocol (MCP)**, via `mcp_client.py`'s `MultiServerMCPClient`, which is wired to three separate MCP servers over two different transport mechanisms:
   - **AviationStack** (flight/airport/airline data) — a third-party MCP server (`aviationstack-mcp`, installed and run on the fly via `uvx`) launched as a local subprocess, talked to over its stdin/stdout (`stdio` transport).
   - **Tavily** (general web search, used here for hotel research) — not local at all; it's a *remote*, already-running MCP server Tavily hosts themselves, talked to over plain HTTP (`streamable_http` transport).
   - **Weather** — this project's *own* MCP server, `custom_weather_mcp_server.py`, built with the `FastMCP` decorator helper, also launched as a local subprocess (`stdio`), wrapping the OpenWeather REST API.

**6. Two of those five nodes (plus a helper call inside a third) talk to an LLM** — Groq's `llama-3.3-70b-versatile`, called through `langchain_groq.ChatGroq`, *not* through MCP; the LLM itself is a plain LangChain chat-model call, separate from the tool-calling machinery. The flight agent asks the LLM to reason over a dump of airport/airline data; a helper inside the weather agent (`extract_destination`) asks the LLM to pull a city/country name out of the free-text query; the itinerary agent asks the LLM to synthesize a day plan from everything gathered so far; the final agent asks the LLM to format everything into one polished answer.

**7. After every node, LangGraph checkpoints the whole state to Postgres**, via `PostgresSaver`, keyed by `thread_id`. That's what "persistent conversation" means here — the state (mainly a running list of messages) survives a server restart and can, in principle, carry into a follow-up request that reuses the same `thread_id`.

**8. The graph finishes at `END`**, `run_travel_agent()` pulls out the last message's content as the final answer, and `app.py` packages `{success, thread_id, answer, flight_results, hotel_results, itinerary, llm_calls}` as JSON.

**9. Back in the browser**, `script.js` stores the returned `thread_id`, renders `answer` (markdown) into HTML via `marked.js`, and offers a "Copy" button and a "Download PDF" button — the PDF export happens **entirely client-side** via `html2pdf.js`, which screenshots the rendered result into a PDF; nothing touches the server for that.

That's the whole system. One HTTP endpoint that matters (`/api/travel`), one graph, three real external data sources behind a protocol layer, one LLM doing all the "thinking," one database doing persistence, one static frontend rendering the result.

---

## 2. Deep Technical Walkthrough

### `app.py` — the HTTP boundary

Three real routes: `GET /` (serves the HTML shell via Jinja2), `POST /api/travel` (the only route with real logic), `GET /health` (a static `{"status": "ok"}` stub, presumably for a deploy platform's health check — **Verify:** nothing in the repo actually configures a platform to use it). There's also a no-op `GET /favicon.ico` that just returns an empty JSON body so the browser's automatic favicon request doesn't 404 in the logs.

The one line worth understanding deeply here is right at the top:
```python
import nest_asyncio
nest_asyncio.apply()
```
This exists because of a mismatch elsewhere in the code (explained fully below, under "the async/sync mismatch") — it's a global monkey-patch on Python's `asyncio` module that lets an event loop be re-entered while it's already running. Without it, the app would crash on the first real request.

`travel_planner()` is wrapped in one broad `try/except Exception`, which is the **only** error boundary in the entire request path — everything downstream (LangGraph, MCP, the LLM, Postgres) either handles its own errors or lets them bubble all the way up here, where they become an HTTP 500 with `str(e)` sent straight to the client. That's a real, verifiable design decision (see §3 and §6).

### `backend.py` — the agent pipeline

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
This is a `TypedDict`, not a class with methods — LangGraph treats it as a schema for what fields exist and how updates to each field should be combined. `messages` is the only field annotated with a **reducer** (`operator.add`): every node's returned `messages` list gets **appended** to the running list. Every other field has no reducer, which means LangGraph's default behavior kicks in — a node's return dict either **overwrites** that field, or, if a node's return dict simply omits the key, the field is left untouched from whatever it was before. That second behavior is subtle and it's the root cause of a real counting bug described just below.

**The five node functions**, each `(state) -> partial_update`:

- **`flight_agent`** — the only node wrapped in `try/except`. It calls `aviation_mcp_call("list_airports")` and `aviation_mcp_call("list_airlines")` — not a targeted lookup, the **entire** airport and airline lists AviationStack's MCP server returns — truncates each to the first 3,000 characters (`str(airports)[:3000]`), drops them into a prompt template, and asks the LLM to infer the likely departure/arrival airport, airlines, typical duration, fare range, and booking advice. If anything in that `try` block throws, the node doesn't crash the graph — it just sets `flight_results` to a string like `"Flight information unavailable: {error}"`.
- **`hotel_agent`** — builds the query `f"Best hotels for {user_query}"` and calls `tavily_mcp_search()`. No LLM call in this node. It still does `"llm_calls": state.get("llm_calls", 0) + 1` — a real bug, see below.
- **`weather_agent`** — calls `extract_destination(user_query)` (defined in `mcp_client.py`, itself one LLM call) to pull out a bare city/country name, then calls `weather_mcp_search(city)` and `forecast_mcp_search(city)`. This node does **not** return an `llm_calls` key at all, even though it just made a real LLM call via `extract_destination`.
- **`itinerary_agent`** — one LLM call, feeding in the query plus all three prior results, asking for a "practical, budget-aware" itinerary.
- **`final_agent`** — one more LLM call, feeding in *everything* accumulated so far, asking for a 7-section formatted final answer (Trip Summary, Flight Info, Hotel Suggestions, Weather Info, Day-by-Day Itinerary, Estimated Budget, Final Recommendations).

**The `llm_calls` counter, traced field-by-field (this is exactly the kind of thing you might not remember cold, and it's a great "walk me through this" trap):**

| Node | Real LLM calls made | `llm_calls` value after this node |
|---|---|---|
| (start) | — | 0 |
| `flight_agent` | 1 | 1 |
| `hotel_agent` | 0 | 2 *(incremented anyway — bug)* |
| `weather_agent` | 1 (inside `extract_destination`) | 2 *(field not returned, so it just carries over)* |
| `itinerary_agent` | 1 | 3 |
| `final_agent` | 1 | 4 |

Real total LLM calls made across the whole request: 4. Reported `llm_calls`: 4. **They match, but only by accident** — `hotel_agent`'s phantom increment (it makes zero LLM calls but counts one) happens to numerically cancel out `weather_agent`'s missing increment (it makes one real LLM call but counts zero). Fix either bug in isolation and the total goes visibly wrong. Know this cold — it's a genuinely good "is this metric trustworthy" story.

**Graph wiring:**
```python
graph.add_edge(START, "flight_agent")
graph.add_edge("flight_agent", "hotel_agent")
graph.add_edge("hotel_agent", "weather_agent")
graph.add_edge("weather_agent", "itinerary_agent")
graph.add_edge("itinerary_agent", "final_agent")
graph.add_edge("final_agent", END)
```
Pure linear chain. No `add_conditional_edges` anywhere in the file — LangGraph's branching capability exists in the library and is simply not used here.

**Checkpointer**, set up once at **module import time**, not per-request:
```python
_conn = psycopg.connect(DATABASE_URL, autocommit=True, row_factory=dict_row)
checkpointer = PostgresSaver(_conn)
checkpointer.setup()
travel_graph = graph.compile(checkpointer=checkpointer)
```
One global connection, reused for the life of the process — not a pool, even though `psycopg_pool` sits in `requirements.txt` unused (verified by grep — nowhere imports it). `get_database_url()` and the `GROQ_API_KEY` check both `raise` at import time if missing, so a misconfigured deployment fails fast at startup rather than failing individual requests later.

### `mcp_client.py` — the MCP client layer

One `MultiServerMCPClient` configured with three servers (shown in §1). Three near-identical lazy-init-and-cache patterns — one per server — using **module-level globals**:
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
First successful call in the process populates the cache; every later call — from any request, any user — reuses it. There's no lock guarding the first, cold-start race between concurrent requests.

`extract_destination()` is the **only** "understand the user's free text" logic actually wired into the live weather path — a single `llm.invoke(prompt)` asking the model to "extract only the destination city or country." There's no deterministic parser backing it up.

`get_all_tools()` is the one function here with per-server `try/except` isolation (one broken MCP server doesn't stop the others from listing tools) — but it's **only called by `test.py`**, a manual diagnostic script, not by the live request path.

### `custom_weather_mcp_server.py` — the MCP server this project actually wrote

```python
mcp = FastMCP("Weather MCP Server")

@mcp.tool()
def get_current_weather(city: str):
    response = requests.get("https://api.openweathermap.org/data/2.5/weather",
                             params={"q": city, "appid": OPENWEATHER_API_KEY, "units": "metric"})
    data = response.json()
    if response.status_code != 200:
        return data
    return {"city": data["name"], "temperature_c": data["main"]["temp"], ...}
```
`@mcp.tool()` introspects the function's signature to auto-generate the MCP tool schema; `mcp.run()` at the bottom starts a `stdio` server loop. Two tools total: `get_current_weather` and `get_forecast`. `get_forecast` slices OpenWeather's forecast list to `[:5]` — OpenWeather's free-tier forecast endpoint returns 3-hour interval entries, so this is **roughly the next 15 hours, not 5 days** (a plausible off-by-semantics bug if you meant "5-day forecast"). **Verify** this is the behavior you intended before an interviewer asks "how many days of forecast do you show."

`get_current_weather` also has an inconsistent error contract: on a non-200 response it returns OpenWeather's raw error JSON instead of raising, while `get_forecast` has **no status check at all** and will throw a raw `KeyError` on `data["list"]` if OpenWeather returns an error payload instead of forecast data.

### `tools/flight_tool.py` — the deterministic resolver, disconnected from the live pipeline

This is the densest, most "algorithmic" file in the repo, and — important, verified fact — **it is not called anywhere in the live request path.** `backend.py` has the imports commented out:
```python
# from tools.tavily_tool import tavily_search
# from tools.flight_tool import search_flights
```
and a full-repo grep confirms nothing else imports from `tools.flight_tool` either. It's real, working code — just dead weight relative to what actually runs when a user hits the app.

What it does, since you should be able to explain it whether or not it's wired in:

- **Curated lookup tables**, verified by running the module directly: `COUNTRY_ALIASES` has **33** entries (`"usa" → "US"`, `"uk" → "GB"`, etc.), `CITY_MAIN_AIRPORT` has **25** entries (`"tokyo" → "NRT"`, etc.), and `COUNTRY_MAIN_AIRPORT` maps each supported country code to one preferred hub airport.
- **`resolve_location_to_iata(location)`** — a layered fallback chain: (1) if the raw input is exactly 3 letters and is a real IATA code, return it immediately; (2) clean the text (lowercase, strip punctuation, drop filler words like "trip"/"budget"); (3) check the curated city table; (4) check the curated country-alias table, then fall back to `pycountry.countries.lookup()`, then a linear scan of all ISO country names for a substring match; (5) once a country code is known, `get_best_airport_for_country()` checks a curated preferred-hub map first, and if that's empty, does a **scored linear scan of the entire `airportsdata` database** — verified at **7,883 airports** — scoring candidates by whether "international"/"intl"/"capital" appears in the airport name; (6) last resort, score every airport in the database by exact/substring city-name match.
- **`parse_route(query)`** — a small regex-based natural-language parser looking for "from X to Y," "to Y from X," "flights from X," "flights to X," a list of "all flights / global flights" keywords, and a fallback pass that just looks for any two known city/country names anywhere in the text.
- **`search_flights(query)`** — calls the AviationStack REST API **directly** with `requests.get`, entirely independent of the MCP path — the fossil of an earlier, pre-MCP version of this project.

**A real, verified bug, not hypothetical:** `airportsdata` happens to contain a real airport whose IATA code is literally `USA` (a small airport in Colombia — confirmed by checking `"USA" in AIRPORTS`). Step (1) of `resolve_location_to_iata` — the bare-3-letter-code check — runs **before** the country-alias check, so `resolve_location_to_iata("USA")` returns that obscure airport code instead of resolving "USA" as a country alias to a major US hub. I re-ran a 36-query offline test against this exact function (curated cities, curated aliases, pycountry-fallback countries, direct IATA codes, mixed case) and got **36/36 correct** — the bug only shows up on that specific bare-3-letter-country-abbreviation input, which is why it survives.

### `tools/tavily_tool.py` — same story, smaller

`tavily_search()` calls `tavily.TavilyClient` directly (the native SDK, not MCP, not even the `langchain-tavily` package that's sitting in `requirements.txt`). Grep confirms it's referenced only in a commented-out import in `backend.py`. Truncates each result snippet to 300 characters.

### `mcp_client_test.py` and `test.py` — not a test suite

`mcp_client_test.py` defines its **own separate**, Tavily-only `MultiServerMCPClient` — an older, parallel implementation that has drifted from the real one in `mcp_client.py`. `test.py` just calls `asyncio.run(get_all_tools())` from the real client and prints whatever tool names come back for a human to eyeball. Neither file has a single `assert` (verified by reading both in full).

### `sample.py` and `tools/__init__.py`

Both are empty (`tools/__init__.py` is a zero-byte package marker; `sample.py` is literally one blank line). **Verify:** `sample.py`'s name and its presence as its own commit (`"Create sample.py"` in `git log`) suggests it might be a scratch file that was never cleaned up — nothing in the codebase references it.

### Frontend — `templates/index.html`, `static/script.js`, `static/style.css`

No framework, no build step — plain HTML/CSS/JS served by Jinja2/FastAPI's static file mount. `thread_id` lives entirely in `localStorage` — no cookie, no server session. `marked.parse(answer)` is piped straight into `.innerHTML` with no sanitization step (a real XSS surface if the LLM's output ever contains attacker-influenced markup — see §6). `downloadPDF()` uses `html2pdf.js` + `html2canvas` to rasterize the result div into an image-based PDF entirely in-browser — no backend PDF generation exists.

### `Dockerfile`

`python:3.11-slim`, installs `build-essential`/`git`/`curl`, copies `requirements.txt` first for layer-cache efficiency, then the rest of the app, runs `uvicorn app:app --host 0.0.0.0 --port 8000`. Nothing unusual. **Verify:** the base image says Python 3.11 while `README.md` says "Python 3.10+" — a minor, harmless inconsistency, but know both numbers if asked.

### "Data pipeline" — what actually exists, and what doesn't

Being honest about this one matters for a data-science-flavored interview: **there is no ML training pipeline in this repository.** No dataset, no feature engineering for a model, no train/test split, no evaluation metric, no model artifact. What *does* exist, described accurately:

- **Sources:** three live REST APIs, hit fresh on every single request — AviationStack (flights/airports/airlines), Tavily (general web search, used for hotels), OpenWeather (current + forecast). Nothing is cached or pre-fetched; there's no local copy of "flight data" as a dataset.
- **"Preprocessing":** character-count truncation (`[:3000]`) of raw API responses before they're interpolated into LLM prompts — a blunt approximation of "keep this within budget," not token-aware.
- **"Feature engineering," the closest honest analogue:** the scoring heuristics inside `get_best_airport_for_country()` and `resolve_location_to_iata()` in the *unused* `tools/flight_tool.py` — treating substrings like "international"/"intl"/"capital" in an airport's name as hand-engineered signal features for a ranking function. This is rule-based feature scoring, not learned features.
- **Storage:** Postgres, but for **conversation state** (LangGraph checkpoints), not for any dataset or model output.
- **Assumptions baked in, worth having ready:** character counts approximate token budgets; the gazetteer tables assume English-language city/country names typed in fairly standard forms; `get_forecast`'s `[:5]` assumes a specific OpenWeather response cadence (3-hour intervals); a single `DEFAULT_ORIGIN_IATA` env var is assumed when a query names only a destination; the whole system assumes exactly one active conversation per `thread_id` with no concurrent-write handling for that key.

---

## 3. Design Decisions & Trade-offs

**MCP instead of calling AviationStack/Tavily/OpenWeather SDKs directly.** The repo literally contains both versions — `tools/flight_tool.py` and `tools/tavily_tool.py` are the "direct SDK call" approach, now dead code, superseded by the MCP-based calls in `mcp_client.py`. What you gained: a provider-agnostic tool-calling interface — swap AviationStack for a different flight-data MCP server by editing one config block, no agent-code changes, and you get to consume a third party's published MCP server (`aviationstack-mcp`) with zero integration work. What you gave up: a real extra hop on every call — either a subprocess spawn + stdin/stdout IPC, or a network round trip to a remote endpoint — on top of whatever the underlying API call would've cost anyway, plus three different transport mechanisms to reason about when something breaks. **When the alternative wins:** if you have exactly one provider forever and raw latency is the only thing that matters, direct SDK calls are simpler and faster. MCP earns its keep specifically because you expect to swap providers or want to reuse someone else's server.

**A linear `StateGraph` instead of a plain function pipeline.** Today, `flight_agent(); hotel_agent(); weather_agent(); itinerary_agent(); final_agent()` called as plain sequential Python functions would behave **identically** to what LangGraph does here, because there's no conditional routing anywhere. What you gained by using LangGraph anyway: per-node checkpointing to Postgres, essentially for free, plus a clear place to add branching or parallel fan-out later without a structural rewrite. What you gave up: LangGraph's own abstraction overhead (state-dict merging, reducers, graph compilation) for zero payoff beyond checkpointing, since none of its differentiating features (conditional edges, parallel branches) are actually exercised. **This is honest, not a knock** — it's a completely defensible choice if checkpointing was the actual goal.

**Groq's `llama-3.3-70b-versatile` as the LLM.** Not documented anywhere in code or README *why* — this is an **inferred** reason, not a verified one: Groq's custom inference hardware (LPUs) is known for very low per-token latency, which plausibly matters here because a single request triggers **4 sequential LLM calls**. What's given up, also inferred: no benchmark exists in this repo comparing Groq's model against a GPT-4/Claude-class model on the actual task (multi-constraint, budget-aware itinerary reasoning is not a trivial reasoning task) — so you can state the latency rationale confidently, but you should **not** claim you validated output quality against alternatives, because you didn't.

**The deterministic resolver was built, but the live pipeline doesn't use it.** This is the single biggest, most defensible-if-handled-honestly gap in the project. `flight_agent` hands the LLM a truncated dump of *all* airports/airlines and asks it to guess the right one; `weather_agent` uses one LLM call (`extract_destination`) to find the destination. Meanwhile `tools/flight_tool.py` contains a working, deterministic, gazetteer-based resolver that (per my fresh 36/36 offline test) is accurate on realistic inputs. What the current approach gained: zero query-parsing integration work — the LLM does all the "understanding." What it gave up: determinism (the same query could, in principle, resolve differently across calls), wasted context tokens on irrelevant airports/airlines, and zero test coverage on the actual routing decision. **When the alternative wins:** any time you need reproducibility, lower cost, or testability — which is most of the time for something as structured as "resolve a place name to an airport code." This is exactly the kind of gap a strong engineer names unprompted rather than hopes nobody notices.

**Client-side PDF export instead of server-side generation.** Gained: zero backend dependency, zero server load for exports, works even if the export happens well after the original request. Given up: the PDF is image-based (via `html2canvas` screenshotting the DOM), not real selectable/searchable text, and fragile to whatever CSS/rendering quirks exist in the user's specific browser.

**`thread_id` in `localStorage`, generated server-side, never authenticated.** Gained: zero auth complexity — works instantly, no login flow needed for a personal project. Given up: anyone who obtains a `thread_id` string can continue that conversation; it's a `uuid4().hex` so it's infeasible to *guess*, but there's no cryptographic binding of a thread to a specific user/session beyond "whoever holds the string." **Where this bites:** the moment this becomes multi-tenant or handles anything sensitive.

**One global Postgres connection instead of a pool**, despite `psycopg_pool` sitting right there in `requirements.txt`, unused. Gained: one line of setup code, no pool lifecycle to manage. Given up: under concurrent requests, every checkpoint read/write funnels through the same connection — a real, nameable scaling ceiling (§6).

**Honest shortcuts, stated plainly, not oversold:** character-count truncation instead of token-aware truncation; no caching of near-static reference data (the entire airport/airline list is refetched from AviationStack on every single request); no streaming to the frontend (the UI shows a spinner for the full multi-LLM-call duration, even though results are produced incrementally node-by-node); no automated tests anywhere in the repo.

---

## 4. Verification Check

Going through every technology/library/claim that appears in `requirements.txt` and `README.md` and checking it against what the code actually does:

| Claim | Status | Detail |
|---|---|---|
| FastAPI backend | **Confirmed, live** | `app.py`, all three real routes work as documented |
| LangGraph multi-agent workflow | **Confirmed, live** | `backend.py`'s 5-node `StateGraph`, though it's a straight line, not a branching graph — README doesn't overclaim branching, so this is fine |
| LangChain | **Confirmed, live** | message types (`HumanMessage` etc.) used throughout `backend.py` |
| Groq LLM | **Confirmed, live** | `ChatGroq(model="llama-3.3-70b-versatile")` in both `backend.py` and `mcp_client.py` |
| PostgreSQL persistence | **Confirmed, live** | `PostgresSaver` + a real `psycopg` connection in `backend.py` |
| Tavily API (hotels) | **Confirmed, live** | via MCP, `hotel_agent` → `tavily_mcp_search` |
| AviationStack API (flights) | **Confirmed, live, but only for airport/airline *lists*, not route-specific search** — the README doesn't say "route-specific," so this isn't a false claim, but be ready to describe *what* it actually fetches (§2) if pressed |
| MCP via `langchain-mcp-adapters` and `mcp` | **Confirmed, live** | all three servers, two transports, exactly as `README.md` describes |
| "Weather lookup via a custom MCP tool" (README) | **Confirmed, live and accurate** | `custom_weather_mcp_server.py` is genuinely this project's own code, built with `FastMCP` |
| `airportsdata`, `pycountry` (requirements.txt) | **Installed, but NOT on the live path** | only used inside `tools/flight_tool.py`, which nothing imports (§2, §3) — if this shows up on a resume/CV bullet as "built a location-resolution engine," be ready to say plainly that it's built but not wired into the running app |
| `langchain-community`, `langchain-tavily` (requirements.txt) | **Listed, never imported anywhere** | grepped the whole repo — zero references. Likely a leftover from an earlier iteration before the MCP-based Tavily integration replaced direct SDK/LangChain-Tavily usage |
| `psycopg_pool` (requirements.txt) | **Listed, never imported directly** | `backend.py` uses raw `psycopg.connect()`, not a pool — this dependency is either a transitive pull-in from `langgraph-checkpoint-postgres` or simply unused |
| "Conversation state persistence using PostgreSQL" (README) | **True, but with a caveat** | state persists, but the graph re-runs *all five nodes* from `START` on every call — there's no partial-resume logic; don't imply "it picks up mid-pipeline," because it doesn't |
| MIT LICENSE | **Confirmed present, but copyright holder is listed as "BAPPY AHMED," 2026** — not your name. **Flag this explicitly before presenting this repo as fully your own work in an interview context** — this is very likely a leftover from a template/starter repo (a well-known open-source pattern for LangGraph+MCP travel-agent boilerplate) that this project was built on top of or bootstrapped from. Know the real story here — I can't reconstruct it from the code alone; this is squarely a "you should know, I can't verify" item. |
| Python "3.10+" (README) vs. Python 3.11 (Dockerfile) | **Minor inconsistency, both harmless** | know both numbers |
| Any claim of automated testing, CI, or test coverage | **Not made in the README, and correctly so** | there are zero `assert` statements anywhere in the repo — `test.py`/`mcp_client_test.py` are manual smoke scripts, not a test suite |
| Any claim about RAG, embeddings, or a vector database | **Not made anywhere in this repo** — correctly so; there is none | good, nothing to defend here, but also nothing to claim if you're tempted to round this project up to sound more ML-heavy than it is |

**Bottom line for CV-writing purposes:** the safe, fully-defensible claims are "built a multi-agent LangGraph pipeline," "integrated three external APIs via MCP across two transport types," "built a custom MCP server," and "used PostgreSQL for checkpointed conversation state." The claim to be careful with is anything implying the deterministic city/airport resolver is *live* — it's real, tested (by me, offline, just now — 36/36), well-built code, but it is not called by the running app.

---

## 5. Interview Question Bank + Spoken Answers

*(30 questions. Answered exactly how you'd say them out loud — first person, conversational, not written documentation. Read them aloud once before the interview; that's the point.)*

### Walk-me-through-the-project

**Q1: Can you walk me through this project?**
"Yeah, so this is TripMate AI — it's a multi-agent travel planner. Basically you type one sentence, like 'plan me a week in Japan from Bangladesh under a budget,' and it hands that off to a pipeline built with LangGraph — five steps, or 'agents,' that run in order: flight, hotel, weather, itinerary, and a final response step. The first three don't call their APIs directly, they go through something called MCP — Model Context Protocol — so my flight agent talks to AviationStack through a locally-spawned MCP server, my hotel agent talks to Tavily through a remote MCP endpoint they host, and weather goes through an MCP server I actually wrote myself. The itinerary and final steps are just LLM calls — I'm using Groq's llama-3.3-70b for speed. Everything's checkpointed to Postgres by a thread ID so a conversation can persist, and it's all served through FastAPI with a plain HTML/JS frontend."

**Q2: What problem does this actually solve, and who's it for?**
"Honestly, it's the classic 'I have twelve tabs open trying to plan a trip' problem — one for flights, one for hotels, a weather site, maybe a spreadsheet for the itinerary. This just collapses that into one request. It's built for casual travelers doing that kind of ad hoc planning, not for, like, a travel agency's booking system — there's no actual booking or payment flow, it's purely research and planning."

**Q3: If I opened this codebase cold, where would you tell me to start reading?**
"I'd say start at `backend.py` — that's where the actual graph is defined, the five nodes and the state they share. Then `mcp_client.py` to see how those nodes actually reach the outside world. `app.py` is basically just the HTTP wrapper around all of that, so it's thin on purpose."

### Deep technical / algorithm

**Q4: How does LangGraph's state management actually work under the hood?**
"So a `StateGraph` is built around a shared state object — in my case a `TypedDict` with fields like the message history, flight results, hotel results, and so on. Every node is just a function that takes that state and returns a partial update. What makes it interesting is each field can have a 'reducer' — that's the rule for how a new update combines with what's already there. By default it's just overwrite, but I annotated my `messages` field with `operator.add`, so instead of replacing the message list every time, it appends to it. That's what lets the conversation actually accumulate instead of losing history at every step."

**Q5: Is your graph actually using branching or parallelism, or is it linear?**
"Honestly, right now it's a straight line — flight, then hotel, then weather, then itinerary, then final, no conditionals. I didn't use `add_conditional_edges` anywhere. So today, a plain sequential function chain would behave identically. What LangGraph is actually buying me right now is the per-node checkpointing to Postgres — that's real and it's free. But I'd say the honest answer is I'm not using LangGraph's differentiating features yet, and that's the most obvious next step — branch or parallelize where the data doesn't actually depend on the previous step."

**Q6: Explain the location-resolution algorithm you built — walk me through it like I've never seen it.**
"So this is in a file called `flight_tool.py`, and it's basically a layered fallback resolver — I think of it as a gazetteer lookup with graceful degradation. First, if what I'm given is literally three letters and it's a real airport code, I just return it. Otherwise I clean the text — lowercase, strip punctuation, drop filler words like 'trip' or 'budget.' Then I check a curated dictionary of major cities — that's an O(1) lookup for maybe the 25 most common destinations. If that misses, I try to resolve it as a country — either through a curated alias table or through the `pycountry` library, which has the full ISO list. Once I have a country code, I either use a preferred hub I've hardcoded, or, if I don't have one, I do a scored linear scan across the entire airport database — I'm checking things like whether the word 'international' shows up in the airport name — and take the highest scorer. So it's deterministic, no LLM involved, and it degrades gracefully from 'exact match' all the way down to 'best guess from a big database.'"

**Q7: What's the time complexity of that resolver in the worst case?**
"In the best case — a curated city hit — it's O(1). Worst case, when it falls all the way through to scanning the full airport database, it's O(n) where n is the number of airports, which is about 7,900 in the dataset I'm using — and there's actually a second O(n) scan happening at the country-detection step too, since I loop over every ISO country name to check for a substring match if the direct lookup misses. So worst case it's a couple of linear passes over a few-thousand-row static table, which in practice is fast — it's not iterating that at request-serving scale with high QPS, it's a local in-memory dict."

**Q8: Is that resolver actually being used by the app right now?**
"No — and I want to be upfront about that rather than have you find it. It's fully built and I've tested it — I actually just reran a 36-case offline test against it and got 36 out of 36 correct — but it's not wired into the live pipeline. My actual `flight_agent` function does something cruder: it pulls the full airport and airline list from AviationStack and just asks the LLM to figure out the right one from a truncated chunk of that data. Wiring the deterministic resolver in is honestly the single highest-value improvement I'd make to this project."

**Q9: Why does the live version use an LLM to guess instead of your deterministic resolver, then?**
"Honestly, the LLM path was just less integration work — it doesn't require me to parse the query into origin/destination first, the model does that reasoning itself. The trade-off is it's non-deterministic and it's burning context tokens on airports that have nothing to do with the query. The resolver is the better long-term answer, I just hadn't finished plugging it in."

**Q10: What is MCP, actually, at a technical level?**
"It's the Model Context Protocol — think of it like a standard client-server contract for exposing tools to an LLM app. Instead of me hand-writing a function and a schema for 'search Tavily' baked into my own code, an MCP server declares its tools — name, JSON schema, implementation — and any MCP client can discover them with a `list_tools` call and invoke them with a `tools/call`. It's transport-agnostic, so in my project I'm actually using two different transports — `stdio`, where I spawn a subprocess and talk over its stdin and stdout, for AviationStack and my own weather server, and `streamable_http`, where I just make HTTP requests to Tavily's already-running hosted endpoint. The point is the agent code doesn't care which — it calls the same kind of interface either way."

**Q11: What's actually happening under the hood when your weather agent calls the custom MCP server?**
"So `mcp_client.py` spawns `custom_weather_mcp_server.py` as a subprocess, using the same Python interpreter that's running the main app. That server uses a library called `FastMCP` — I decorate a couple of plain functions with `@mcp.tool()`, and it introspects the function signature to build the JSON schema automatically, then `mcp.run()` starts a loop that reads MCP protocol messages off stdin and writes responses to stdout. On the client side, I cache the tool handles in a module-level variable the first time I connect, so I'm not respawning that subprocess on every single request."

**Q12: What's the actual underlying model architecture for the LLM you're using, and why does that matter here?**
"Llama-3.3-70b, served by Groq, is a transformer-based autoregressive language model — so it's predicting the next token conditioned on everything before it, using self-attention to weigh which earlier tokens matter for the current prediction. Why it matters practically for this project: it means every one of my prompts — like the flight agent's prompt with the truncated airport list — is bounded by a context window, and generation is inherently sequential per call, which is part of why I'm truncating that data to 3,000 characters rather than dumping the whole thing in. And Groq specifically runs on custom inference hardware — LPUs — which is known for very low per-token latency, which matters a lot here since one user request triggers four sequential LLM calls."

**Q13: Why truncate to exactly 3,000 characters instead of counting tokens?**
"Honestly, it's a blunt approximation — characters are cheap and easy to slice in Python, and roughly four characters per token is a common rule of thumb, so 3,000 characters is a rough stand-in for something like 750 tokens. It's not exact, and if the truly relevant airport happens to sit past that cutoff in AviationStack's response ordering, the model just never sees it. A token-aware truncation using the actual tokenizer would be the more correct version of this."

**Q14: Why Postgres for state instead of something like Redis or just an in-memory dict?**
"Durability, mainly. If I used an in-memory dict, a server restart wipes every conversation. Redis would work and would probably be faster for this specific access pattern, but Postgres was the simpler call because I didn't want to stand up a second piece of infrastructure just for this, and LangGraph ships a Postgres checkpointer implementation out of the box, so it was the path of least resistance."

### Trade-off and scaling

**Q15: What breaks first if this got 10x the traffic?**
"The clearest one is that I open a single Postgres connection at startup and just reuse it for the life of the process — it's not a connection pool, even though I actually have `psycopg_pool` sitting in my requirements file unused. Under real concurrent load, every request's checkpoint writes are funneling through that one connection, so that's my first bottleneck. Second thing — there's no rate limiting on the endpoint at all, so more traffic just means more simultaneous four-LLM-call pipelines with no queueing. And third, I'm refetching the entire AviationStack airport and airline list on every single request instead of caching it, which is wasted API load that scales linearly with traffic for basically static data."

**Q16: How would you actually productionize this?**
"A few concrete things: swap that single connection for a real connection pool, since the library for it is already a dependency. Add caching — even a basic in-memory TTL cache — for the airport and airline lists, since those don't change request to request. Add authentication so a thread ID isn't just an unauthenticated bearer token for a conversation. Add rate limiting on the API route. And I'd want proper structured logging instead of the `print()` statements I've got right now for debugging."

**Q17: You said flight, hotel, and weather run sequentially — could they run in parallel?**
"Yeah, and this is actually the biggest concrete speed win sitting on the table. I checked — none of those three nodes read each other's output. Hotel only reads the original query, weather only reads the original query, flight only reads the original query. The only node that actually needs all three results together is the itinerary step, which comes after. So there's no real data dependency forcing them to be sequential — I could fan them out concurrently, either with `asyncio.gather` or by restructuring the graph into parallel branches that join before the itinerary step, and that would cut the wall-clock time down to roughly the slowest of the three instead of the sum of all three."

**Q18: Why is the graph invoked synchronously instead of using the async version?**
"That's actually tied to a slightly awkward part of the code — my node functions are synchronous, but internally they call `asyncio.run()` to reach the async MCP client. Normally `asyncio.run()` can't be called from inside an event loop that's already running, and since FastAPI routes are async and already running inside uvicorn's event loop, that would just crash. I'm getting around it with a library called `nest_asyncio` that patches `asyncio` to allow a loop to be re-entered. It works, but it's not the clean way to do it — the more idiomatic fix would be making my node functions properly `async def`, awaiting the MCP calls directly, and calling the graph's `.ainvoke()` instead of `.invoke()`. That would let me drop the `nest_asyncio` patch entirely."

**Q19: What's the actual latency of a request end to end?**
"I don't have a real measured number for you, honestly — I never had live API keys wired up in the environment where I did this deep pass on the codebase, so I can't quote you a benchmark. What I can tell you structurally is that it's four sequential LLM calls plus about five external API calls, all one after another with nothing running in parallel — so it's additive, not the max of anything. That's exactly why the parallelization point in the last question is the first place I'd look to actually cut real latency."

### Debugging / failure modes

**Q20: What happens if the AviationStack MCP server fails to start?**
"My flight agent's whole body is wrapped in a `try/except`, so it doesn't take down the graph — it just sets the flight results to a string saying flight info is unavailable, and the rest of the pipeline keeps going. That's actually the one node in the whole graph that's defensive like that."

**Q21: What happens if the hotel or weather step fails instead?**
"Those don't have any error handling at all, honestly — if Tavily's MCP call times out, or OpenWeather comes back with something unexpected, that exception just propagates all the way up to the one `try/except` I've got in the FastAPI route handler, and the whole request fails with a 500, even though flight info might have succeeded just fine. That's an inconsistency I'd fix — either give every node the same defensive wrapping the flight agent has, or handle failures at a higher level so a partial result can still come back to the user."

**Q22: How did you validate that this actually works?**
"For the deterministic resolver specifically, I wrote an offline test script — no API keys needed since it's pure lookup logic — and ran it against 36 realistic queries: curated cities, country names, direct IATA codes, mixed case. Got 36 out of 36 correct. For the live LLM-driven pipeline, I'll be honest, there's no automated test suite — what exists is a couple of manual scripts that just print out whatever MCP tools connected successfully, and you eyeball the output. So validation on the live path has really been manual, hands-on testing through the UI, not automated."

**Q23: If a user says the app just hung, where do you look first?**
"Given there's no streaming — the frontend just shows a spinner until the whole pipeline finishes — and I don't see explicit timeouts set on the live MCP calls or the Groq calls in my code, my first guess would be one of those hanging with nothing to bound it. I'd check whether the underlying LangChain or MCP adapter libraries apply their own default timeouts, because I don't set one explicitly myself anywhere except in the unused direct-API version in `flight_tool.py`, which does have a 30-second timeout on its `requests.get` call."

**Q24: What happens if two users hit the API at the exact same time?**
"Both requests run concurrently since FastAPI and uvicorn handle that fine. Where it could get interesting is the shared state — I've got module-level caches for the MCP tool handles that get populated lazily on first use, with no lock around that initialization, so if two cold requests raced to populate that cache at the exact same instant, I honestly haven't verified that's completely safe. And they'd both be sharing that one global Postgres connection I mentioned earlier."

### Curveball

**Q25: What's the weakest part of this project?**
"Honestly, the gap between the deterministic location resolver I built and what the live pipeline actually uses. I put real work into `flight_tool.py` — it's accurate, it's fast, it's testable — and then the actual running app doesn't use it. If someone read the code carefully, they'd notice that immediately, so I'd rather say it myself: that's the thing I'd fix first, and it's also the best evidence that I can look at my own code honestly instead of just defending whatever's there."

**Q26: What would you do differently if you started this over today?**
"A few things. I'd make the agent functions natively async from the start instead of bolting on `asyncio.run()` plus a monkey-patch to make it work. I'd write the location resolver first and actually wire it in before building the LLM-guessing fallback around it. And I'd add at least a thin layer of tests up front — even just for the pure functions — instead of ending up with zero automated coverage."

**Q27: If I told you this had to run reliably in production tomorrow, what's the one thing you'd fix first?**
"The single global database connection, without question — that's the clearest hard failure point under any real concurrent load, and the fix is small since the pooling library is already a listed dependency, it's just not being used."

**Q28: Your resume — or this repo — might suggest you built a location-resolution engine. Defend that claim.**
"I did build it, and I stand behind the code — it's a real, deterministic, tested resolver, 36 for 36 on my own offline test. What I'd correct if someone assumed it was live: it's not currently called by the running app. The flight agent uses a different, LLM-based approach instead. I'd rather say that clearly than have someone open the file, see the commented-out import, and wonder why I didn't mention it."

### Behavioral / STAR

**Q29: Tell me about a time you found a bug in your own code that you could have just left alone.**
"So while I was documenting this project in depth — basically doing a full line-by-line pass to prepare for interviews — I traced through my `llm_calls` counter, which is a field I return in the API response to show how many LLM calls a request used. It read '4,' which looked correct. But when I actually traced it node by node, I found my hotel agent increments that counter even though it makes zero LLM calls, and my weather agent makes a real LLM call but never increments the counter at all. Those two bugs happened to cancel out, so the number I was showing users was accidentally right. I could have just left it — it 'worked.' But I flagged it in my own documentation instead, because a metric that's only correct by coincidence isn't something I'd want to rely on if I ever touched either of those two functions again. The lesson for me was that a value looking right in the current output isn't the same as the logic producing it being sound."

**Q30: Tell me about a decision you made on this project that you'd defend even though it added complexity.**
"Choosing MCP over just calling the APIs directly, honestly. It's objectively more moving parts — three different server processes and connection types instead of just three SDK calls — and for a solo personal project, you could argue that's over-engineering. But I wanted hands-on experience with a protocol that's becoming a real standard for how LLM apps expose tools, not just get something working the fastest way possible. I can point to the fact that my project actually has the 'before' version too — `flight_tool.py` and `tavily_tool.py` are the direct-call approach I started with — so I can speak concretely to both sides of that decision instead of just asserting MCP was 'better' in the abstract."

---

## 6. Weak Points, Honestly

**The built-but-unused location resolver.** `tools/flight_tool.py` is real, tested, deterministic, and simply not wired into `backend.py`. This is the single most likely thing to get picked apart if an interviewer reads the code closely — the commented-out import is right there. **How to answer:** say it plainly, exactly as in Q8/Q9/Q28 above. Don't wait to be caught; name it first.

**No automated tests, anywhere.** Zero `assert` statements in the whole repository. `test.py` and `mcp_client_test.py` are manual, print-and-eyeball scripts. **How to answer:** "There's no test suite yet — what exists is manual smoke testing. If I were prioritizing what to add first, it'd be unit tests for the pure functions in the resolver, since they're deterministic and need zero mocking."

**Weak, inconsistent error handling.** Only `flight_agent` degrades gracefully; every other node's failure becomes a raw HTTP 500 with the internal exception string exposed to the client. **How to answer:** "It's inconsistent by omission, not by design — I'd standardize on either wrapping every node the way I wrapped the flight one, or catching failures once at a higher level so a partial result can still come back."

**A metric (`llm_calls`) that's only correct by coincidence.** Covered fully in §2 and Q22/Q29. **How to answer:** exactly as demonstrated in the STAR answer — own it as something you found while documenting your own work, not something an interviewer caught you on.

**Single global, unpooled database connection.** A real scaling ceiling, with the fix (a library already listed as a dependency) sitting right there unused. **How to answer:** "It's the first thing on my list to fix for production — simple, known fix, just hasn't happened yet."

**No caching of near-static reference data.** The full airport/airline list gets refetched from AviationStack on every request. **How to answer:** "That's wasted API load for data that barely changes — a basic TTL cache would fix it, I just hadn't gotten to it."

**No streaming to the frontend.** A multi-second, four-LLM-call pipeline, and the UI shows nothing but a spinner the whole time even though results are produced incrementally. **How to answer:** "The backend produces results incrementally, node by node, but I'm not streaming any of that to the client yet — that's a UX gap, not a backend limitation."

**A real, demonstrable bug in the unused resolver** (the bare "USA" input resolving to the wrong airport because a 3-letter-code check runs before the alias check). **How to answer:** "I found that myself while stress-testing the resolver — it's a genuine edge case, and it's exactly why I'd want real unit tests around this before ever wiring it into the live path."

**Unauthenticated `thread_id`.** Anyone holding the string can continue that conversation; there's no login, no session binding. **How to answer:** "Totally fine for a personal project, not something I'd ship multi-tenant without adding real auth first — I'd say that unprompted if it came up."

**XSS surface in the frontend.** The LLM's markdown output goes straight into `innerHTML` via `marked.parse()` with no sanitization step. **How to answer:** "That's a real gap — I'd add a sanitizer like DOMPurify between the markdown render and the DOM insertion before I'd call this production-safe."

**Dependency hygiene.** `langchain-community`, `langchain-tavily`, and `psycopg_pool` are all listed in `requirements.txt` and never used; `tools/tavily_tool.py`, `tools/flight_tool.py`, and `mcp_client_test.py` are effectively dead files relative to the live path. **How to answer:** "Some of that's leftover from an earlier iteration of the project before I moved to the MCP-based approach — worth a cleanup pass, and I'd rather say that than pretend every listed dependency is load-bearing."

**The LICENSE file's copyright name doesn't match you.** It's real, it's in the repo, and it's the kind of thing that looks bad if you're not ready for it. **How to answer:** be honest about what you actually know — if this came from a template or a starter repo, say so plainly; if you're not sure, say that too, rather than guessing in the room.

---

## Things I Could Not Verify — Check These Yourself Before the Interview

- **Any real, measured latency or throughput number.** Everything about performance in this document is structural reasoning from reading the code, not a benchmark — there's no `.env` and no reachable Postgres/API credentials in the environment this was written in.
- **Why Groq specifically was chosen.** Not stated anywhere in code, comments, or the README — the latency rationale given throughout this document is a reasonable inference, not something you can cite as documented fact.
- **Why the deterministic resolver was built and then not wired in.** I can confirm *that* it's disconnected; I can't reconstruct *why* from the code alone — that's real project history only you have.
- **The story behind the LICENSE file's "BAPPY AHMED" copyright line.** Flagged above as something to have a real, honest answer for.
- **Whether `sample.py`'s presence (and its own dedicated commit) means anything**, or whether it's simply a forgotten scratch file.
- **Whether concurrent requests actually cause contention** on the single Postgres connection or the module-level MCP tool caches in practice — reasoned about structurally, never load-tested.
- **Whether `ChatGroq` or `langchain-mcp-adapters` apply their own default timeouts** under the hood — no explicit timeout is set anywhere in the live call path in this codebase, but the underlying libraries may have defaults not visible from here.
- **The real git development history.** `git log` shows only two generic commits ("done," "Create sample.py") — there's no way to reconstruct the actual build timeline or decision history from this repository's commit log alone.
