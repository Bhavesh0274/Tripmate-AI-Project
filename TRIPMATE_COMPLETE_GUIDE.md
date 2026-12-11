# TripMate AI: The Complete Project Guide

### A placement preparation guide to the project: what it does, how it works, every important concept, and why it was built this way

---

## How to read this guide

This guide assumes you have never seen this project before. It is written so that after one careful read you can:

1. Explain what the project does in 30 seconds and in 3 minutes.
2. Follow one user request from the browser, through every file and every function, back to the screen.
3. Explain every important keyword (LLM, agent, LangGraph, MCP, checkpointer, reducer, event loop, and so on): what it means in general, and how this project uses it.
4. Defend every design choice, and admit the weak points honestly before an interviewer finds them.

The parts build on each other:

- **Part 1**: The project in plain words
- **Part 2**: The concepts you need before reading the code
- **Part 3**: The complete flow of one request, step by step
- **Part 4**: Each file and what it is responsible for
- **Part 5**: State and memory: what the project actually remembers
- **Part 6**: MCP in this project, in detail
- **Part 7**: Design decisions and trade-offs
- **Part 8**: Honest limitations, and how you would fix them
- **Part 9**: Interview questions with model answers
- **Part 10**: Glossary for quick revision
- **Part 11**: Last-minute revision sheet

If you are short on time, read Parts 1, 3, 7 and 11.

---

# PART 1: The Project in Plain Words

## 1.1 The problem

Planning a trip usually means juggling several websites: one for flights, one for hotels, a weather app, and a notes app or spreadsheet for the day-by-day plan. You copy information from one place to another and put the plan together yourself.

## 1.2 What TripMate AI does

The user types **one sentence** into a web page, for example:

> "Plan a complete 7 days Japan trip from Bangladesh including flights, hotels and sightseeing under 2 lakhs."

The app returns **one formatted travel plan** with seven sections:

1. Trip Summary
2. Flight Information
3. Hotel Suggestions
4. Weather Information
5. Day-by-Day Itinerary
6. Estimated Budget
7. Final Recommendations

The user can copy the plan or download it as a PDF.

## 1.3 How it does it, in one paragraph

The request goes to a **FastAPI** backend. The backend runs a **LangGraph** workflow made of five steps, called "agents", that run one after another. The **flight agent** gets airport and airline data from AviationStack. The **hotel agent** searches the web for hotels using Tavily. The **weather agent** gets the current weather and forecast from OpenWeather. The project does not call these three services directly. It reaches them through **MCP (Model Context Protocol)**, a standard way to connect AI applications to tools. The **itinerary agent** gives all this collected data to an **LLM** (Llama 3.3 70B, running on **Groq**) to write a day-by-day plan. The **final agent** uses the LLM again to turn everything into the seven-section answer. The workflow's state is saved in **PostgreSQL** under a **thread ID**, so a conversation is not lost when the server restarts.

## 1.4 The 30-second pitch (memorise this)

> "TripMate AI is a multi-agent travel planner. The user types one sentence, like 'plan a 7-day Japan trip under 2 lakhs', and a LangGraph pipeline of five agents handles it: flights, hotels, weather, itinerary, and a final formatter. The data-gathering agents get real data through the Model Context Protocol. AviationStack and my own weather server run as local MCP servers, and Tavily runs as a remote one. A Groq-hosted Llama 3.3 model then turns that data into the plan. The state is checkpointed in PostgreSQL by thread ID, and the whole thing is served through FastAPI with a simple JavaScript frontend."

## 1.5 The 3-minute explanation (structure to follow)

When asked "walk me through your project", cover these points in this order:

1. **Problem**: trip planning is fragmented across many sites.
2. **User experience**: one sentence in, one structured plan out, downloadable as a PDF.
3. **Architecture in layers**: frontend, then FastAPI, then the LangGraph pipeline, then MCP tools and the LLM, with PostgreSQL for state.
4. **The pipeline**: name the five agents and say what each one adds.
5. **The interesting part, MCP**: three servers over two transports, and one of them is a server I wrote myself.
6. **Persistence**: Postgres checkpointer keyed by thread ID.
7. **One honest trade-off**: for example, the agents run one after another even though three of them are independent, so the latency adds up, and I would run those three in parallel.

Ending on a trade-off you already know about shows maturity. It also leads the interviewer towards questions you have prepared for.

---

# PART 2: Concepts You Must Understand Before the Code

Each concept is explained in general terms first, then under **"In this project"** you see exactly how it is used here.

---

## 2.1 LLM (Large Language Model)

**What it is:** An LLM is a neural network (a Transformer) trained on huge amounts of text to predict the next token. If you give it text (the *prompt*), it generates a continuation. Because it learned from so much text, that continuation can be an answer, a summary, a plan, or code.

**What it is good at:** writing, summarising, reformatting, reasoning over text you give it.

**What it is bad at:** knowing **live facts**. It does not know today's weather, today's flights, or current hotel prices. Its knowledge stops at its training cutoff. When it doesn't know something, it may confidently make it up. This is called **hallucination**.

**In this project:** The LLM is **Llama 3.3 70B Versatile** ("70B" means about 70 billion parameters), a Meta open-weights model, served by **Groq**. It is used for four jobs in each request:

1. Turning raw airport and airline data into flight guidance (flight agent).
2. Extracting the destination city from the user's sentence (weather agent, through `extract_destination`).
3. Writing the itinerary (itinerary agent).
4. Writing the final formatted answer (final agent).

The project's main idea is: **let the LLM do the writing, but feed it real data from tools so it is not relying only on memory.**

---

## 2.2 Groq

**What it is:** Groq is a company that runs open models (like Llama) on custom hardware called an **LPU (Language Processing Unit)**, which is built for very fast inference. You call it through an API, the same way you would call OpenAI.

**Why it is used here:** This pipeline makes **four LLM calls in sequence** for every request. With a slow provider, the waiting time would add up quickly. Groq's speed keeps total latency acceptable. Groq also has a free tier, which suits a student project.

**Keyword: Inference.** Inference means running a trained model to get an output. Training is when the model learns; inference is when it is used.

**In code:** `ChatGroq(model="llama-3.3-70b-versatile", api_key=GROQ_API_KEY)` from the `langchain_groq` package.

---

## 2.3 Prompt, System Prompt, Prompt Template

**Prompt:** the input text you send to an LLM.

**System message / system prompt:** a special first message that sets the model's role and behaviour, for example "You are an expert travel planner." The model treats it as background instruction.

**Human message / user message:** the actual request.

**AI message:** the model's reply.

**Prompt template:** a prompt with placeholders like `{query}` that you fill in with real data at runtime.

**In this project:** Every agent builds a prompt by putting data into a template. For example, `FLIGHT_AGENT_PROMPT` in `backend.py` has `{query}`, `{airport_data}` and `{airline_data}` placeholders, filled using Python's `.format()`. Each LLM call sends a list of two messages: `[SystemMessage(...), HumanMessage(...)]`.

This is a simple, readable form of **prompt engineering**: telling the model exactly which sections to produce ("1. Likely departure airport, 2. Likely arrival airport...") so the output has a predictable structure.

---

## 2.4 Tokens and the Context Window

**Token:** LLMs don't read characters or words. They read *tokens*, which are word pieces. Roughly, 1 token is about 4 English characters.

**Context window:** the maximum number of tokens a model can take in at once (prompt plus output). Anything beyond it is rejected or cut off. More tokens also means slower responses and higher cost.

**In this project:** The airport and airline lists from AviationStack can be very large. The flight agent therefore cuts each one to **3,000 characters** with `str(airports)[:3000]`. This is called **truncation**, and it keeps the prompt small enough.

**Trade-off:** Truncation is crude. It keeps the *first* 3,000 characters, which may not include the airports the user cares about. A better approach is to *filter* for relevant data (for example, only airports in the destination country) instead of cutting blindly. Note also that the hotel results are **not** truncated, so a long search result goes into the itinerary and final prompts in full.

---

## 2.5 Hallucination and Grounding

**Hallucination:** an LLM producing confident but false information.

**Grounding:** giving the LLM real, retrieved data in the prompt so its answer is based on facts instead of memory. This is the core idea behind **RAG (Retrieval-Augmented Generation)**: retrieve relevant information first, then generate the answer using it.

**In this project:** The hotel and weather sections are grounded, because real Tavily search results and real OpenWeather data are put into the prompts. This is a RAG-like pattern, with web search and APIs as the retrieval step instead of a vector database.

**Be honest about this in interviews:** The flight section is only *partly* grounded. The flight agent fetches general airport and airline lists, not the specific route. The **airfare range and flight duration are the LLM's estimates.** AviationStack does not provide ticket prices at all. The final prompt even tells the model to say this: *"Mention that live flight API may not provide ticket prices if pricing is unavailable."*

---

## 2.6 Agent vs. Workflow vs. Multi-Agent System

This is the most important conceptual distinction for interviews, because interviewers like to ask: *"Is this really an agent?"*

**Workflow (pipeline):** a fixed sequence of steps written by the developer. Step A always runs, then step B, then step C. The code decides what happens.

**Agent (in the strict sense):** an LLM that **decides for itself** what to do next, such as which tool to call, with which arguments, and when to stop. The common pattern is **ReAct (Reason + Act)**: the model thinks, chooses a tool, sees the result, thinks again, and repeats until it is done. The LLM decides the control flow.

**Multi-agent system:** several specialised agents, each with its own role, prompt and tools, working together and passing results to each other.

**In this project:** The README calls it a "multi-agent travel planner", and each step is a specialised role with its own prompt and data source. Technically, though, it is a **fixed, linear workflow**. The order is hardcoded, and the LLM never chooses which tool to call. The tools are called by Python code, not by the model.

**How to say this in an interview (strong answer):**

> "Each node is a specialised agent with its own role and data source, but the control flow is deterministic. It's what Anthropic calls a workflow rather than an autonomous agent. I chose that on purpose: for trip planning, the steps are always the same (flights, hotels, weather, then plan), so a fixed pipeline is cheaper, faster, more predictable and easier to debug than letting an LLM decide which tool to call each time. If I needed dynamic behaviour, like skipping flights when the user only asks about hotels, I would add a router node with conditional edges, or turn the data-gathering step into a tool-calling ReAct agent."

This answer shows you know the difference and made a deliberate choice.

---

## 2.7 Tool Calling / Function Calling

**What it is:** a way to let an LLM use external functions. You describe a tool to the model (its name, what it does, its input schema). When the model decides it needs the tool, it outputs a structured request like `{"tool": "get_weather", "args": {"city": "Tokyo"}}`. Your code runs the tool and gives the result back to the model.

**In this project:** MCP tools are loaded as LangChain tool objects, which could be given to an LLM for tool calling. But this project **calls them directly from Python** (`await tool.ainvoke({"city": city})`), so the LLM never sees the tool list. This connects to the workflow-vs-agent point above.

---

## 2.8 LangChain

**What it is:** a Python framework that gives common building blocks for LLM apps: a standard interface for chat models (so OpenAI, Groq, Anthropic and others all work the same way), message classes, prompt templates, tools, and connectors.

**What this project uses from it:**

- `ChatGroq`: the Groq chat model wrapper (from `langchain_groq`).
- `SystemMessage`, `HumanMessage`, `AIMessage`, `AnyMessage`: standard message types (from `langchain_core.messages`).
- `.invoke()` and `.ainvoke()`: the standard methods for running a model or tool synchronously or asynchronously.
- LangChain's **tool** abstraction: MCP tools are turned into LangChain tools by `langchain-mcp-adapters`.

**Keyword: Runnable / `.invoke()`.** In LangChain, almost everything (models, tools, compiled graphs) is a "Runnable" that you run with `.invoke(input)`. That is why you see `llm.invoke(...)`, `tool.ainvoke(...)` and `travel_graph.invoke(...)`: they all use the same interface.

---

## 2.9 LangGraph

**What it is:** a library from the LangChain team for building LLM applications as **graphs**. Each step is a **node**, the connections between steps are **edges**, and all nodes read from and write to a shared **state**. It is designed for multi-step and multi-agent workflows, and it adds features like persistence (checkpointing), loops, conditional branching, and human-in-the-loop.

**Why use a graph instead of calling five functions in a row?** In this project the graph is linear, so plain function calls *would* work. LangGraph adds:

1. **Automatic checkpointing**: state is saved after every node, under a thread ID, without extra code.
2. **A standard state model** with reducers (explained below).
3. **Easy extension**: adding parallel branches, conditional routing, retries, or human approval later is a small change, not a rewrite.

### The LangGraph keywords, one by one

**State:** a shared dictionary that flows through the graph. Every node receives the current state and returns **only the keys it wants to update**. LangGraph merges those updates into the state.

In this project, the state is defined as a `TypedDict`:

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

What each field holds:

- `messages`: the chat history (human and AI messages). The final answer is the last message.
- `user_query`: the original sentence the user typed.
- `flight_results`, `hotel_results`, `weather_results`: what each data agent collected, stored as text.
- `itinerary`: the itinerary agent's output.
- `llm_calls`: a counter meant to track how many LLM calls were made.

**TypedDict:** a Python type hint for a dictionary with fixed keys and value types. It documents the shape of the state. Python does not enforce it at runtime.

**Reducer:** a function that tells LangGraph *how to merge* a node's update into the existing value. By default, a new value **overwrites** the old one. You can attach a reducer with `Annotated[type, reducer_function]`.

In this project, `messages: Annotated[list[AnyMessage], operator.add]` means: when a node returns `{"messages": [new_msg]}`, **append** it to the existing list (because `operator.add` on two lists joins them) instead of replacing the list. Every other field uses the default overwrite behaviour.

**This is a common interview question:** *"What does `Annotated[list, operator.add]` do?"* Answer: it attaches a reducer, so message updates are appended instead of overwritten. Without it, each agent's message would replace the previous one and the history would be lost.

**Node:** a Python function `def node(state) -> dict` that does one job and returns state updates. This project has five nodes: `flight_agent`, `hotel_agent`, `weather_agent`, `itinerary_agent`, `final_agent`.

**Edge:** a fixed connection that means "after node A, run node B". It is added with `graph.add_edge("A", "B")`.

**START and END:** special built-in markers for the graph's entry and exit. `add_edge(START, "flight_agent")` makes the flight agent run first. `add_edge("final_agent", END)` makes the graph stop after the final agent.

**Conditional edge (not used here, but know it):** `add_conditional_edges(node, router_fn)` lets a function choose the next node based on the state. This is how you would add branching or loops.

**StateGraph:** the builder class. `StateGraph(TravelState)` creates a graph whose state has the shape of `TravelState`.

**Compile:** `graph.compile(checkpointer=...)` checks the graph and turns it into a runnable object (`travel_graph`). You can't run a graph before compiling it.

**Invoke:** `travel_graph.invoke(initial_state, config)` runs the whole graph from START to END and returns the final state.

**Checkpointer:** a component that **saves the full state after every step** to a storage backend (memory, SQLite, Postgres...). This allows memory across requests, recovery after a crash, "time travel" debugging, and pausing for human input.

**Thread ID:** the key the checkpointer uses to separate conversations. Two users with different thread IDs have completely separate state histories. It is passed in the config as `{"configurable": {"thread_id": "..."}}`.

**Super-step (advanced keyword):** one "tick" of the graph in which all nodes that are ready run. In a linear graph, each super-step runs one node. LangGraph checkpoints after each super-step.

---

## 2.10 MCP (Model Context Protocol)

This is the most "modern" part of the project, so understand it well.

**The problem MCP solves:** Every AI app needs to connect to tools (search, databases, APIs, files). Without a standard, each app writes its own custom connector for each tool. With M apps and N tools, that means M × N custom integrations.

**What MCP is:** an **open protocol**, introduced by Anthropic in November 2024, that standardises how AI applications connect to tools and data sources. It is often called "USB-C for AI": any MCP-compatible app can use any MCP server. The M × N problem becomes M + N.

### MCP keywords

**MCP Host:** the AI application the user interacts with (for example Claude Desktop, an IDE, or **this TripMate backend**).

**MCP Client:** the component inside the host that keeps a connection to one MCP server and speaks the protocol. Here this is `MultiServerMCPClient` from `langchain-mcp-adapters`, which manages connections to several servers.

**MCP Server:** a program that exposes capabilities through the protocol. It wraps a real service, such as the OpenWeather API, and presents it in the standard MCP format.

**The three things a server can expose (primitives):**

- **Tools**: functions the AI can call (for example `get_current_weather(city)`). *This project uses only tools.*
- **Resources**: read-only data the AI can load as context (files, documents, records).
- **Prompts**: reusable prompt templates the server offers.

**Message format:** MCP messages are **JSON-RPC 2.0**, a simple standard for remote procedure calls in JSON: `{"jsonrpc": "2.0", "method": "tools/call", "params": {...}, "id": 1}`. Important methods include `initialize` (the handshake), `tools/list` (discover the available tools) and `tools/call` (run a tool).

**Transport:** *how* the JSON-RPC messages physically travel. There are two main transports, and **this project uses both**:

1. **stdio (standard input/output):** The client starts the server as a **local child process** and talks to it by writing to its stdin and reading from its stdout. No network or ports are involved. It is simple and secure, but the server has to run on the same machine.
   - Used here for **AviationStack** (`uvx aviationstack-mcp`) and the **custom weather server** (`python custom_weather_mcp_server.py`).

2. **Streamable HTTP:** The client talks to a **remote server over HTTP**. The server can be hosted anywhere and shared by many clients. It replaced the older "HTTP + SSE" transport.
   - Used here for **Tavily** (`https://mcp.tavily.com/mcp/`).

**Tool discovery:** The client does not need to know a server's tools in advance. It asks `tools/list`, and the server replies with each tool's name, description and **JSON Schema** for its inputs. That is what `client.get_tools(server_name=...)` does. The project then picks tools by name from the returned list.

**FastMCP:** a high-level Python framework (part of the official `mcp` SDK) for writing MCP servers quickly. You put the `@mcp.tool()` decorator on a normal Python function, and FastMCP:

- reads the function's name, docstring and type hints,
- builds the tool's JSON input schema from the type hints (`city: str` becomes `{"city": {"type": "string"}}`),
- handles all the JSON-RPC protocol work.

`mcp.run()` starts the server, using the stdio transport by default.

**`uvx`:** a command from the `uv` Python package manager that downloads and runs a Python tool in a temporary isolated environment, similar to `npx` in Node.js. `uvx aviationstack-mcp` runs the community AviationStack MCP server without installing it permanently.

**langchain-mcp-adapters:** the bridge library. It connects to MCP servers and **converts MCP tools into LangChain tool objects**, so you can call them with `.ainvoke()` like any other LangChain tool, or give them to a LangChain/LangGraph agent.

**In this project:** three MCP servers, over two transports:

| Server | Transport | Who wrote it | Real API behind it | Tools used |
|---|---|---|---|---|
| Tavily | Streamable HTTP (remote) | Tavily (hosted) | Tavily Search API | `tavily_search` |
| AviationStack | stdio (local, via `uvx`) | Community package | AviationStack API | `list_airports`, `list_airlines` |
| Weather | stdio (local, via Python) | **This project** | OpenWeather API | `get_current_weather`, `get_forecast` |

**Why use MCP instead of calling the APIs directly?** See Part 7. The short answer is **standardisation and decoupling**. The agents don't know or care how each API works. They call a standard tool interface, and a server can be swapped, upgraded or reused by another AI app without changing the agent code. The repo shows this evolution: the `tools/` folder contains the **older direct-API versions** (`flight_tool.py` and `tavily_tool.py`), and their imports are commented out in `backend.py` and replaced by the MCP calls.

---

## 2.11 The External APIs

**AviationStack:** a REST API for aviation data: real-time flight status, airports, airlines, routes. It gives **status and schedule data, not ticket prices**. Prices need a booking API such as Amadeus or Skyscanner. The code itself notes this in `tools/flight_tool.py`.

**Tavily:** a **search engine built for LLMs and AI agents**. Unlike a normal search API that returns links, Tavily returns cleaned, relevant text content ready to put into a prompt. It is used here to find hotel information.

**OpenWeather (OpenWeatherMap):** a weather API. This project uses two endpoints:

- `/data/2.5/weather`: current weather for a city.
- `/data/2.5/forecast`: a 5-day forecast in **3-hour steps**. The server returns only the **first 5 entries**, which is about the next 15 hours, not the trip dates.

**IATA code:** a three-letter airport code assigned by the International Air Transport Association (DAC = Dhaka, NRT = Tokyo Narita, DEL = Delhi). The old `flight_tool.py` turns place names into IATA codes.

---

## 2.12 Synchronous vs. Asynchronous Code, and the Event Loop

You need this to understand one of the trickiest lines in the project, `nest_asyncio.apply()`.

**Synchronous (blocking) code:** each line waits for the previous one to finish. If you call an API that takes 3 seconds, the program does nothing else for those 3 seconds.

**Asynchronous code:** while one task is waiting (for example on a network response), the program can work on other tasks. Python does this with `async def` functions (called **coroutines**) and `await`.

**Event loop:** the scheduler that runs async code. It keeps a list of tasks, runs one until it hits an `await` on something slow, switches to another task, and comes back when the slow thing is ready. There is **one event loop per thread**.

**`asyncio.run(coro)`:** creates a new event loop, runs the coroutine to completion, then closes the loop. It is the normal way to call async code *from synchronous code*. **Rule:** it raises an error if an event loop is already running in that thread.

**Why this matters here:**

- The MCP helper functions (`aviation_mcp_call`, `tavily_mcp_search`, ...) are **async**, because the MCP client library is async.
- The LangGraph nodes are **sync** functions, so they call the async helpers with `asyncio.run(...)`.
- But the FastAPI route `travel_planner` is `async def`, which means it **already runs inside FastAPI's event loop**. So when a node calls `asyncio.run(...)`, a loop is already running, and Python would normally raise *"asyncio.run() cannot be called from a running event loop"*.

**`nest_asyncio`:** a small library that **patches asyncio to allow nested event loops**, so `asyncio.run()` works even inside a running loop. `app.py` calls `nest_asyncio.apply()` at startup for exactly this reason. The comment says: *"This is to allow nested event loops for async calls in FastAPI."*

**The hidden cost (a good thing to bring up yourself):** `run_travel_agent` is a *blocking* function called directly inside an `async def` route. While one trip is being planned, which takes several seconds, **the event loop is blocked**. The server can't handle any other request in that time, not even `/health`. In practice, the server handles one trip request at a time. The clean fix:

- either make the route a plain `def` (FastAPI then runs it in a thread pool, so the event loop stays free),
- or make the whole pipeline async: async nodes, `await travel_graph.ainvoke(...)`, and the async Postgres checkpointer. This also removes the need for `nest_asyncio`.

---

## 2.13 The Web Stack

**FastAPI:** a modern Python web framework for building APIs. It is fast, supports async natively, and uses Python type hints to validate requests and generate API docs automatically (available at `/docs`).

**ASGI and Uvicorn:** ASGI (Asynchronous Server Gateway Interface) is the standard interface between async Python web apps and web servers. **Uvicorn** is an ASGI server: it listens on a port, receives HTTP requests and passes them to FastAPI. `uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)` starts it. `reload=True` restarts the server automatically when code changes, which is meant for development only.

**Pydantic and BaseModel:** Pydantic validates data using type hints. `TravelRequest(BaseModel)` says the request body must contain `message: str` and may contain `thread_id: str | None`. If the body is wrong, for example `message` is missing, FastAPI automatically returns **HTTP 422 Unprocessable Entity** before your code runs.

**Routes / endpoints:**

- `GET /`: returns the HTML page.
- `POST /api/travel`: the main endpoint. Takes the trip request and returns the plan as JSON.
- `GET /health`: a **health check** that returns `{"status": "ok"}`. Load balancers and hosting platforms (like Render) call it to check that the service is alive.
- `GET /favicon.ico`: returns an empty response so the browser's automatic favicon request doesn't fill the logs with 404 errors.

**Jinja2 / templates:** Jinja2 is a templating engine that renders HTML files and can fill in variables. Here, `index.html` is served with an empty context, so it is effectively a static page.

**StaticFiles / mount:** `app.mount("/static", StaticFiles(...))` serves the CSS and JS files directly from the `static/` folder.

**HTTP status codes used:** **200** (success), **400** (bad request: the message was empty after `.strip()`), **422** (validation error from Pydantic), **500** (internal server error: any exception during planning).

**REST and JSON:** The frontend and backend talk using JSON over HTTP, which is the common REST style.

---

## 2.14 PostgreSQL and the Checkpointer Connection

**PostgreSQL:** a popular open-source relational database.

**psycopg (version 3):** the standard Python driver for PostgreSQL.

**In this project:**

```python
_conn = psycopg.connect(DATABASE_URL, autocommit=True, row_factory=dict_row)
checkpointer = PostgresSaver(_conn)
checkpointer.setup()
```

- **`autocommit=True`:** each SQL statement is saved immediately, without an explicit `commit()`. `PostgresSaver` requires this. Without it, the checkpoint writes would stay in an open transaction and never be saved.
- **`row_factory=dict_row`:** query results come back as dictionaries (`row["column"]`) instead of tuples. `PostgresSaver` also expects this.
- **`checkpointer.setup()`:** creates the checkpoint tables in the database if they don't exist yet. It is safe to run on every startup.
- **`sslmode=require`:** `get_database_url()` adds this to the URL if it is missing, forcing an **encrypted (TLS) connection**. Cloud-hosted Postgres, such as Render (mentioned in the error message), requires it.

**Why Postgres instead of in-memory storage?** With LangGraph's `MemorySaver`, all state disappears when the server restarts, and it can't be shared between several server instances. Postgres keeps state **durable** across restarts and deployments, and lets several app instances share one state store.

---

## 2.15 Supporting Keywords

**Environment variables and `.env` / python-dotenv:** Secrets (API keys, the database URL) are not written in the code. They are stored in a `.env` file, which is git-ignored, and loaded into `os.environ` by `load_dotenv()`. The code reads them with `os.getenv("GROQ_API_KEY")`. This follows the **12-factor app** principle: keep configuration separate from code.

**Fail-fast validation:** `backend.py` raises a `ValueError` at import time if `GROQ_API_KEY` or `DATABASE_URL` is missing. The app refuses to start, instead of failing later in a confusing way.

**certifi and SSL certificates:** HTTPS needs a set of trusted root certificates to check servers. On some systems (especially Windows and macOS Python installs) that set is missing or outdated, which causes `SSL: CERTIFICATE_VERIFY_FAILED` errors. `certifi` ships an up-to-date set. Setting `SSL_CERT_FILE` and `REQUESTS_CA_BUNDLE` to `certifi.where()` makes every library use it.

**Lazy initialisation and caching (singleton pattern):** In `mcp_client.py`, tools are loaded **only on first use** and saved in module-level global variables (`search_tool`, `aviation_tools`, `weather_tool`, `forecast_tool`). Each `initialize_*` function returns early if the tools are already loaded. This avoids repeating tool discovery on every request.

**Graceful degradation / fault isolation:** When part of a system fails, the rest keeps working at reduced quality. In this project:
- The flight agent wraps its work in `try/except`. If AviationStack fails, it stores *"Flight information unavailable: ..."* and the pipeline continues.
- `mcp_client.py` initialises **each MCP server separately**. The docstring explains that earlier, all servers were initialised together, so *"an AviationStack or Weather failure also caused Tavily hotel search to fail."* Separating them isolates failures.
- **However**, the hotel and weather agents have **no** `try/except`, so a failure there makes the whole request return a 500 error. See Part 8.

**UUID:** a Universally Unique Identifier. `uuid.uuid4().hex` produces a random 32-character hex string. It is used to create new thread IDs like `user_3f9a...`. The chance of two being the same is practically zero.

**Docker:** packages the app and its dependencies into a **container image** that runs the same way everywhere. The `Dockerfile` starts from `python:3.11-slim`, installs the requirements, copies the code, exposes port 8000, and runs `uvicorn app:app --host 0.0.0.0 --port 8000`. `0.0.0.0` means "accept connections from outside the container". `127.0.0.1` would only accept connections from inside it.

**Frontend keywords:**
- **`fetch`**: the browser API for sending HTTP requests from JavaScript.
- **`localStorage`**: browser storage that survives page reloads. The thread ID is saved here so that later requests continue the same conversation.
- **marked.js**: a library that turns Markdown (which the LLM outputs: `##` headings, `**bold**`, lists) into HTML for display.
- **html2pdf.js**: turns an HTML element into a downloadable PDF **in the browser** (it uses html2canvas plus jsPDF). No server work is needed.
- **CDN**: a Content Delivery Network. Both libraries are loaded from public CDNs (jsDelivr, cdnjs) instead of being bundled with the app.

---

# PART 3: The Complete Flow of One Request, Step by Step

This is the core of the guide. Follow one request from start to finish.

**Example input:** *"Plan a 5 days Dubai trip from Dhaka with flights, hotels and sightseeing."*

---

### Step 0: Server startup (happens once, before any request)

When you run `python app.py`:

1. `app.py` imports `backend.py`, which in turn imports `mcp_client.py`. **Importing runs the module-level code**, so a lot happens here:
   - **`mcp_client.py`** loads `.env`, sets the certifi SSL paths, reads the four API keys, works out the path to `custom_weather_mcp_server.py`, creates its own `ChatGroq` LLM instance (used only for `extract_destination`), and creates the `MultiServerMCPClient` with the configuration for all three servers. **No server is contacted yet.** The connections are lazy.
   - **`backend.py`** loads `.env`, checks that `GROQ_API_KEY` exists (or crashes), creates the main `ChatGroq` LLM, defines `TravelState` and the five node functions, builds the `StateGraph` with its nodes and edges, **connects to PostgreSQL**, creates the `PostgresSaver` checkpointer, runs `setup()` to create the tables, and compiles the graph into `travel_graph`.
2. `app.py` calls `nest_asyncio.apply()`, creates the FastAPI app, mounts `/static`, sets up Jinja2, and defines the routes.
3. Uvicorn starts listening on `127.0.0.1:8000`.

**Key point:** if Postgres is unreachable or a key is missing, the app **fails at startup**, not on the first request.

---

### Step 1: The user opens the page

The browser sends `GET /`. FastAPI's `home()` returns `index.html` through Jinja2. The browser then loads `style.css` and `script.js` from `/static`, and `marked` and `html2pdf` from CDNs.

When `script.js` loads, it reads `localStorage.getItem("travel_thread_id")`. On a first visit this is `null`. On later visits it holds the previous thread ID.

---

### Step 2: The user submits the request

The user types the sentence (or clicks a quick-prompt button like "Dubai Trip", which fills the textarea through `setPrompt()`). They then click **Generate Plan** or press **Ctrl+Enter**.

`sendMessage()` in `script.js`:

1. Clears old errors, reads and trims the textarea, and shows an error if it is empty (**client-side validation**).
2. Shows a loading spinner and disables the button (`setLoading(true)`) to prevent double submission.
3. Sends:
   ```
   POST /api/travel
   Content-Type: application/json
   {"message": "Plan a 5 days Dubai trip from Dhaka...", "thread_id": null}
   ```

---

### Step 3: FastAPI receives and validates the request

1. **Pydantic** parses the JSON into a `TravelRequest`. A wrong shape is rejected with an automatic **422**.
2. `travel_planner()` strips the message. If it is empty, it returns **400** with `{"success": false, "error": "Message cannot be empty."}` (**server-side validation**, because you never trust the client).
3. It calls `run_travel_agent(user_input=..., thread_id=None)`.

---

### Step 4: `run_travel_agent()` prepares and starts the graph

In `backend.py`:

1. **Thread ID:** there is none, so it creates one: `"user_" + uuid4().hex`.
2. **Config:** `{"configurable": {"thread_id": thread_id}}`. This tells the checkpointer which conversation this run belongs to.
3. **Initial state:**
   ```python
   {
     "messages": [HumanMessage(content=user_input)],
     "user_query": user_input,
     "flight_results": "", "hotel_results": "", "weather_results": "",
     "itinerary": "", "llm_calls": 0
   }
   ```
4. Calls `travel_graph.invoke(initial_state, config=config)`.

LangGraph now loads any existing checkpoint for this thread (none on the first request), merges in the input, and starts at `START`.

---

### Step 5: Node 1, `flight_agent`

**Job:** produce flight guidance.

1. Reads `state["user_query"]`.
2. Calls `asyncio.run(aviation_mcp_call("list_airports"))`:
   - `aviation_mcp_call` calls `initialize_aviation_tools()`. On the first call, this runs `client.get_tools(server_name="aviationstack")`, which **starts `uvx aviationstack-mcp` as a child process**, does the MCP handshake (`initialize`), asks `tools/list`, and caches all the tools in the `aviation_tools` dictionary by name.
   - It looks up the `list_airports` tool and calls `await tool.ainvoke({})` with **no arguments**. The MCP server calls the AviationStack API and returns the data.
3. Does the same for `list_airlines`.
4. Prints both results to the console (for debugging).
5. Fills `FLIGHT_AGENT_PROMPT` with the query and the **first 3,000 characters** of each result.
6. Calls the LLM: `llm.invoke([SystemMessage("You are an expert travel flight planner."), HumanMessage(prompt)])`. The model writes the likely departure and arrival airports, airlines, typical duration, an estimated fare range, a peak-season warning and booking advice.
7. **If anything fails** (the MCP server doesn't start, the API errors, the LLM errors), the `except` block sets `flight_data = "Flight information unavailable: <error>"`. The pipeline **does not stop**.
8. **Returns:** `{"flight_results": flight_data, "messages": [AIMessage("Flight recommendations generated")], "llm_calls": 1}`.

LangGraph merges this into the state. `flight_results` is overwritten, the message is **appended** (because of the reducer), and `llm_calls` is set. **The checkpointer saves the state to Postgres.**

> Important detail: `list_airports` and `list_airlines` are called **without filters**. They return general lists, not airports or flights for the Dhaka→Dubai route. The route-specific parts of the answer (which airports, which airlines, the duration, the fare) are **inferred by the LLM**, helped by this context and its own general knowledge.

---

### Step 6: Node 2, `hotel_agent`

**Job:** find hotel information.

1. Builds a search query: `"Best hotels for Plan a 5 days Dubai trip from Dhaka..."`. It simply puts "Best hotels for" in front of the whole user sentence.
2. Calls `asyncio.run(tavily_mcp_search(query))`:
   - On the first call, `initialize_mcp()` connects to the **remote Tavily MCP server over Streamable HTTP**, lists its tools, finds `tavily_search` (or raises a clear `RuntimeError` listing the tools that *are* available), and caches it.
   - Calls `await search_tool.ainvoke({"query": query})`. Tavily searches the web and returns relevant results with content.
3. **No LLM call here.** The raw search result is stored as-is.
4. **Returns:** `{"hotel_results": <raw result>, "messages": [AIMessage("Hotel information fetched.")], "llm_calls": 2}`.

> Note: the counter goes up by one even though no LLM was called (see Part 8). There is also **no `try/except`**, so if Tavily fails, the whole request fails with a 500.

---

### Step 7: Node 3, `weather_agent`

**Job:** get current weather and a short forecast for the destination.

1. **Find the destination:** `extract_destination(user_query)` sends a small prompt to the LLM: *"Extract only the destination city or country... Return only destination name."* The model replies with something like `"Dubai"`. This is **LLM-based entity extraction**, and it is a real LLM call.
2. `asyncio.run(weather_mcp_search("Dubai"))`:
   - On the first call, `initialize_weather_tools()` checks that the server file exists, then `client.get_tools(server_name="weather")` **starts `python custom_weather_mcp_server.py` as a child process** (using `sys.executable`, the same Python interpreter that runs the app, so the same installed packages are available). It finds `get_current_weather` and `get_forecast` and caches both. If either one is missing, it raises an error naming them.
   - Calls `get_current_weather(city="Dubai")`. Inside the server, this calls OpenWeather `/data/2.5/weather` with `units=metric` and returns a small clean dictionary: city, temperature, feels-like, humidity, condition, wind speed.
3. `asyncio.run(forecast_mcp_search("Dubai"))` calls `get_forecast`, which calls `/data/2.5/forecast` and returns the **first 5 three-hour entries** (date-time, temperature, description).
4. Combines both into one text block: `"Current Weather: ... Forecast: ..."`.
5. **Returns:** `{"weather_results": <text>, "messages": [AIMessage("Weather information fetched")]}`. Note that `llm_calls` is **not** increased, even though `extract_destination` made an LLM call.

---

### Step 8: Node 4, `itinerary_agent`

**Job:** combine all the collected data into a practical day-by-day plan.

1. Builds a prompt containing the user query, `flight_results`, `hotel_results` and `weather_results`, ending with *"Make the itinerary practical, budget-aware, and easy to follow."*
2. Calls the LLM with the system prompt *"You are an expert travel planner."*
3. **Returns:** `{"itinerary": response.content, "messages": [response], "llm_calls": 3}`. This time the **full AI response message** is added to the history.

This is the main **synthesis** step: the LLM reasons over real data to write the plan.

---

### Step 9: Node 5, `final_agent`

**Job:** produce the polished, user-facing answer.

1. Builds a prompt containing **everything**: the query, flights, hotels, weather, and the itinerary.
2. Tells the model to format the answer in the seven fixed sections (Trip Summary through Final Recommendations), and adds rules: be practical, **mention that the flight API may not provide ticket prices**, include weather-based advice.
3. Calls the LLM with the system prompt *"You are a professional AI travel booking assistant."*
4. **Returns:** `{"messages": [response], "llm_calls": 4}`. The final answer is **not stored in a named field**. It is the **last message** in `messages`.

The graph reaches `END`. The final state is checkpointed and returned by `invoke()`.

---

### Step 10: Building the response

Back in `run_travel_agent()`:

- `final_answer = result["messages"][-1].content`, the last message, which is the final agent's output.
- It returns a dictionary with `thread_id`, `answer`, `flight_results`, `hotel_results`, `weather_results`, `itinerary` and `llm_calls`.

Back in `travel_planner()` in `app.py`, the JSON response contains `success: true`, `thread_id`, `answer`, `flight_results`, `hotel_results`, `itinerary` and `llm_calls`. (`weather_results` is returned by the backend but **not included** in the API response.) If any exception happened anywhere, the `except` block prints the full traceback to the server console and returns **500** with `{"success": false, "error": "<message>"}`.

---

### Step 11: The browser shows the result

Back in `sendMessage()`:

1. If `!response.ok || !data.success`, it shows the error message.
2. Otherwise it **saves the thread ID**: `localStorage.setItem("travel_thread_id", data.thread_id)`. The next request from this browser will continue the same thread.
3. `showResult()` turns the Markdown answer into HTML with `marked.parse()`, shows it, displays the thread ID, and scrolls smoothly to the result.
4. `finally` removes the spinner and enables the button again.

The user can then click **Copy** (`navigator.clipboard.writeText`) or **Download PDF** (`html2pdf` renders the result area to an A4 PDF in the browser).

---

### Summary of what one request costs

For a single trip request:

- **4 LLM calls to Groq**: flight, destination extraction, itinerary, final.
- **5 MCP tool calls**: 2 to AviationStack, 1 to Tavily, 2 to Weather.
- **About 5 checkpoint writes to Postgres** (one after each node, plus the input).
- **All in sequence.** Total latency is roughly the **sum** of every step, usually tens of seconds.

---

# PART 4: Each File and What It Is Responsible For

### `app.py`: the web layer (the HTTP boundary)
Creates the FastAPI app, serves the page and static files, defines the request model (`TravelRequest`), validates input, calls `run_travel_agent`, converts the result or any exception into JSON, and starts Uvicorn. It also applies `nest_asyncio` so nested `asyncio.run` calls work.
*Responsibility: HTTP in, HTTP out. No AI logic.*

### `backend.py`: the brain (the orchestration layer)
Holds the LLM, the state definition, the five agent nodes, the graph wiring, the Postgres checkpointer, and the `run_travel_agent()` entry point.
*Responsibility: decide what happens in what order, and turn data into a plan.*

### `mcp_client.py`: the tool layer (the integration boundary)
Configures the connection to the three MCP servers and offers simple async helper functions (`tavily_mcp_search`, `aviation_mcp_call`, `weather_mcp_search`, `forecast_mcp_search`), plus `extract_destination`. It hides all the MCP details from the agents. It also includes `get_all_tools()`, a diagnostic function that tries each server separately and prints its tools.
*Responsibility: "how do I reach external data". The agents only see simple function calls.*

### `custom_weather_mcp_server.py`: the MCP server written for this project
A small FastMCP server exposing two tools: `get_current_weather(city)` and `get_forecast(city)`. Each calls OpenWeather with `requests` and returns a **trimmed, clean dictionary** instead of OpenWeather's large raw JSON. Trimming the data on the server side saves tokens when the data reaches the LLM.
*This is the file that shows you understand MCP from the server side, not just as a user of it.*

### `tools/flight_tool.py` and `tools/tavily_tool.py`: the legacy direct-API versions
These are **not used** by the live pipeline (their imports are commented out in `backend.py`). They are the earlier implementation, from before the move to MCP:

- **`flight_tool.py`** is a fairly complete **rule-based route parser**. It cleans the text (lowercase, removes punctuation and stop words like "trip" and "budget"), uses regular expressions to find patterns like *"from X to Y"* or *"to Y from X"*, maps city and country names to IATA codes using hand-made alias tables plus the `pycountry` and `airportsdata` libraries (with a scoring system that prefers "International" airports), falls back to a default origin (`DAC`) when only a destination is mentioned, and then calls AviationStack's `/v1/flights` endpoint **filtered by `dep_iata` and `arr_iata`**. Finally it formats each flight: airline, flight number, status, terminals, gates, scheduled times, delays.
- **`tavily_tool.py`** calls the Tavily Python SDK directly with `max_results=5`, and formats each result as a numbered title + URL + snippet trimmed to 300 characters at a word boundary.

**Why they matter in interviews:** they show you moved from **hand-written integrations to a standard protocol**. They also give you an honest trade-off to discuss: the old flight tool was actually **more route-specific** (it filtered by departure and arrival airport), while the MCP version calls general list endpoints. See Part 7.

### `mcp_client_test.py` and `test.py`: diagnostic scripts
Not automated tests. `mcp_client_test.py` is an early Tavily-only MCP client prototype. `test.py` runs `get_all_tools()` to check which MCP servers connect and which tools they expose. They are useful for checking connections by hand.

### `templates/index.html`, `static/script.js`, `static/style.css`: the frontend
A single page: a hero section, a textarea, quick-prompt buttons, a result area with Copy and Download PDF buttons, and an error box. It is plain HTML, CSS and JavaScript, with no framework (no React).

### `requirements.txt`
Pinned dependency versions (`langgraph==1.2.2`, `fastapi==0.136.3`, `mcp==1.28.1`, ...). **Pinning** makes builds reproducible. Some listed packages are only used by the legacy tools (`airportsdata`, `pycountry`, `tavily-python`) or not used at all (`psycopg_pool`, `langchain-tavily`, `langchain-community`).

### `Dockerfile`
Builds a container from `python:3.11-slim`. `PYTHONDONTWRITEBYTECODE=1` stops Python from writing `.pyc` files. `PYTHONUNBUFFERED=1` makes logs appear immediately. It installs the requirements, copies the code and runs Uvicorn on `0.0.0.0:8000`. Note: the image does **not install `uv`/`uvx`**, so the AviationStack MCP server cannot start inside this container. The flight agent's `try/except` catches this and the flight section reads "unavailable".

---

# PART 5: State and Memory (What the Project Actually Remembers)

Interviewers often dig into this, so understand it precisely.

### What gets saved

After **every node**, the `PostgresSaver` writes a checkpoint (a snapshot of the whole `TravelState`) to Postgres, keyed by `thread_id`.

### What happens on the second request in the same browser

The browser sends the stored `thread_id`. LangGraph:

1. **Loads the latest checkpoint** for that thread.
2. **Merges the new input** into it using the reducers:
   - `messages` uses `operator.add`, so the new `HumanMessage` is **appended** to the old history. The history keeps growing across requests.
   - Every other field is **overwritten** by the new input (`user_query` becomes the new sentence; `flight_results`, `hotel_results` and the others are reset to `""`; `llm_calls` is reset to `0`).
3. Runs the pipeline again from `START`.

### The subtle but important truth

The conversation history **is saved** in Postgres, but **no agent ever reads it**. Every prompt uses only `state["user_query"]` and the fields filled during the current run. So if a user first asks for a Dubai trip and then types *"make it cheaper"*, the pipeline plans a trip for the sentence *"make it cheaper"* without knowing it was about Dubai.

In other words, the project has **persistence** (state is stored and survives restarts) but **not true conversational memory** (earlier turns don't influence later answers).

**How to say this in an interview:**

> "The checkpointer persists the full state and the message history per thread, so the infrastructure for multi-turn conversations is already there. But right now the prompts only use the current query. To support follow-ups like 'make it cheaper', I'd add the recent `messages` to the prompts, or add a small first node that rewrites the follow-up into a complete standalone query using the history. This is called query rewriting or condensing."

### Why `messages[-1]` is the answer

`final_agent` is the last node, and it appends its response to `messages`. So the last element of the list is always the final answer from the current run.

### Other things persistence makes possible

LangGraph checkpointing also supports **resuming after a crash** (rerun a thread from its last checkpoint), **time-travel debugging** (look at the state after each node), and **human-in-the-loop** (pause before a node, for example "confirm before booking", and resume later). This project doesn't use these yet, but the checkpointer makes each of them a small addition.

---

# PART 6: MCP in This Project, in Detail

### The full life of one MCP tool call (weather example)

1. **The agent** calls `asyncio.run(weather_mcp_search("Dubai"))`.
2. **The helper** checks the cache. On the first use it calls `client.get_tools(server_name="weather")`.
3. **The client** looks up the `"weather"` configuration: transport `stdio`, command `sys.executable`, args `[path to custom_weather_mcp_server.py]`, env including `OPENWEATHER_API_KEY`. It **starts that command as a child process**.
4. **The server process** starts, `FastMCP("Weather MCP Server")` registers the two `@mcp.tool()` functions, and `mcp.run()` begins reading JSON-RPC messages from stdin.
5. **Handshake:** the client sends `initialize`, and the server replies with its name and capabilities.
6. **Discovery:** the client sends `tools/list`, and the server replies with both tools and their **input schemas** (built from the type hints: `city: str`).
7. **The adapter** turns each MCP tool into a LangChain tool object, and the helper caches them by name.
8. **The call:** `await weather_tool.ainvoke({"city": "Dubai"})` becomes a JSON-RPC `tools/call` request with `{"name": "get_current_weather", "arguments": {"city": "Dubai"}}`.
9. **The server** runs the Python function, which calls OpenWeather over HTTPS, trims the response and returns it. FastMCP serialises the result back to the client.
10. **The result** comes back to the agent and is put into the state.

The Tavily call works the same way, except that step 3 is an **HTTP connection to a remote URL** instead of a child process.

### Why the environment is copied for child processes

`AVIATION_ENV = os.environ.copy()` and then the key is added. A child process started with a custom `env` gets **only** that environment. If the code passed only `{"AVIATION_STACK_API_KEY": ...}`, the child would lose `PATH`, `SYSTEMROOT` (needed on Windows) and the SSL certificate variables, and it would fail to start or make HTTPS calls. Copying the full environment and then adding the key avoids this. The comment in the code says: *"Preserve the complete Windows environment when starting local stdio MCP servers."*

### Why `sys.executable`

It is the path of the Python interpreter running the app (for example, the one inside your virtual environment). Starting the weather server with the same interpreter guarantees it can import `mcp`, `requests` and `dotenv`. Just using `"python"` might pick a different, system-wide Python that lacks these packages. This also replaced earlier **hardcoded Windows paths**, as the comment notes.

### Fault isolation between servers

Each server is initialised **on its own** (`get_tools(server_name=...)`), in a separate function with its own cache. A broken AviationStack setup (for example, `uvx` not installed) therefore can't stop hotel search from working. The docstring of `initialize_mcp()` records that this was a real bug that was fixed.

### Something worth knowing (advanced)

In `langchain-mcp-adapters`, unless you explicitly open a long-lived session, `MultiServerMCPClient` is **stateless**: each tool call opens a **new session** with the server. For stdio servers, that means a **new child process for every call**. Caching the *tool objects* avoids repeating discovery, but each call still pays the cost of starting a process. Combined with the fact that each `asyncio.run` creates a new event loop, this is a known performance cost. The fix is to open one persistent session per server (`async with client.session("weather") as session: ...`) for the life of the app, which requires an async-native pipeline.

### Security notes on the MCP setup

- The Tavily API key is sent **in the URL query string** (`?tavilyApiKey=...`). URLs often end up in logs (proxies, server access logs), so a header is a safer place for secrets when the server supports it.
- stdio servers run with the app's full environment, so they can read **every** secret in it, not just their own. That is fine for your own code, but it is a consideration for third-party servers like `aviationstack-mcp`, which is downloaded and run from PyPI by `uvx`.

---

# PART 7: Design Decisions and Trade-offs

For each decision: what was chosen, why, what it costs, and the alternative.

---

### 7.1 A fixed linear pipeline instead of an autonomous agent

- **Chosen:** five nodes in a fixed order; Python decides when tools run.
- **Why:** trip planning always needs the same steps. A fixed flow is **predictable, cheaper** (no extra LLM calls just to decide what to do), **faster**, and **easy to debug**. You always know which step failed.
- **Cost:** it is not flexible. A request like "just tell me the weather in Paris" still runs flights, hotels and the full itinerary.
- **Alternative:** a **router node** with conditional edges that classifies the intent first, or a **ReAct agent** given the MCP tools that decides what to call itself (more flexible, but slower, more expensive and less predictable).

### 7.2 Sequential instead of parallel execution

- **Chosen:** flight → hotel → weather → itinerary → final, one after another.
- **Why:** it is the simplest graph to build and reason about.
- **Cost:** the flight, hotel and weather agents **don't depend on each other**, but they still wait for each other. Latency is the *sum* of all three instead of the *maximum*.
- **Alternative:** a **fan-out / fan-in** graph: edges from `START` to all three data agents, and edges from all three to `itinerary_agent`. LangGraph runs them in parallel in the same super-step and waits for all three before the itinerary. This is a small change. Each agent writes to a different state key, so there are no write conflicts. The `messages` key already has an append reducer, which handles concurrent updates safely. **This is probably the best "how would you improve it" answer.**

### 7.3 MCP instead of direct API calls

- **Chosen:** reach every external service through MCP servers.
- **Why:**
  - **Standard interface:** every tool is discovered and called the same way, whatever the underlying API.
  - **Decoupling:** API-specific code lives in the server. The agent code doesn't change if the API changes.
  - **Reusability:** the weather server can be plugged into Claude Desktop, Cursor or any other MCP host without changes.
  - **Ecosystem:** ready-made servers already exist (Tavily, AviationStack), so you don't have to write integrations.
  - **Ready for real agents:** the tools come with schemas, so switching to LLM-driven tool calling later is easy.
- **Cost:**
  - **Extra layers and latency:** process startup for stdio, protocol overhead, more moving parts to debug.
  - **Less control:** the `aviationstack-mcp` server's tools decide what is easy to do. The project ended up calling general list endpoints, while the old hand-written tool could filter by route.
  - **More dependencies:** `uvx` has to be installed, and you rely on a third-party server and a hosted endpoint.
- **When direct calls are better:** a small app with one API, where latency matters most and nobody else will reuse the integration.

### 7.4 stdio vs. Streamable HTTP transport

- **stdio** (AviationStack, Weather): no network setup, no open ports, private to this machine, simple. **Cost:** it has to run on the same machine, there is one process per session, and it can't be shared between app instances.
- **Streamable HTTP** (Tavily): hosted and maintained by the provider, nothing to run locally, shareable. **Cost:** network latency, dependence on a third party's uptime, and you need to handle authentication.
- **Rule of thumb:** use stdio for local or private tools during development, and HTTP for shared, hosted or production tools.

### 7.5 Writing a custom MCP server for weather

- **Why:** to show how the server side works, and to **control the output**. The server returns a trimmed dictionary (6 fields) instead of OpenWeather's large raw JSON, which saves tokens and gives the LLM a cleaner input.
- **Cost:** you now maintain it: error handling, API changes, and so on.

### 7.6 Groq + Llama 3.3 70B instead of GPT-4 or Claude

- **Why:** **very fast inference** (important with four calls in sequence), a **free tier**, an **open-weights** model, and good quality for writing and summarising.
- **Cost:** generally behind the best frontier models on complex reasoning. Free-tier **rate limits** (requests or tokens per minute) can be reached quickly with four calls per request.
- **Flexibility:** because LangChain uses a standard chat model interface, switching provider means changing one line (`ChatGroq` → `ChatOpenAI`/`ChatAnthropic`).

### 7.7 LLM-based destination extraction instead of rules

- **Chosen (live):** `extract_destination` asks the LLM.
- **Old approach (legacy `flight_tool.py`):** regex plus alias tables plus a gazetteer (`pycountry`, `airportsdata`).
- **LLM pros:** handles any phrasing, spelling mistakes and cities that aren't in the tables, and takes almost no code.
- **LLM cons:** costs an API call (latency and money), is **not deterministic** (it may return "Dubai, UAE", "Dubai." or extra words), and can fail. The output is used directly as the OpenWeather city name with no checking.
- **Rules pros:** fast, free, deterministic, testable.
- **Rules cons:** brittle. Any phrasing or place the rules didn't anticipate is missed.
- **A balanced answer:** use rules first and the LLM as a fallback, or use **structured output** (ask the LLM for JSON with a fixed schema, such as `{"city": ..., "country": ...}`) so the result can be checked.

### 7.8 Passing data between agents as plain strings

- **Chosen:** every result (`flight_results`, `hotel_results`...) is free text.
- **Why:** simple, and LLMs read text well.
- **Cost:** no validation, no structure for the frontend to use (for example, to show hotels as cards), and it is hard to test.
- **Alternative:** **structured outputs** with Pydantic models (`llm.with_structured_output(FlightInfo)`), which also make the final formatting more reliable.

### 7.9 Two LLM calls for writing (itinerary + final) instead of one

- **Why:** **separation of concerns**. One call focuses on *planning* (the content), the other on *presentation* (the seven-section format). Splitting a big task into focused prompts often improves quality.
- **Cost:** one extra LLM call means extra latency and tokens, and the final prompt contains everything again, including the full itinerary.
- **Alternative:** one well-structured prompt that does both, or **streaming** the final answer so the user sees text appear immediately.

### 7.10 PostgreSQL checkpointer instead of in-memory or SQLite

- **Why:** durable across restarts and deployments, works with several app instances, and is production-grade. Cloud hosts like Render provide managed Postgres.
- **Cost:** you need a running database, a startup dependency (the app won't start without it), and network latency on every checkpoint write.
- **Alternatives:** `MemorySaver` (fine for demos; data is lost on restart), SQLite (a single file, simple, but not good for several instances or heavy concurrent writes).

### 7.11 One shared database connection instead of a pool

- **Chosen:** a single `psycopg.connect(...)` for the whole app.
- **Why:** simplest option. It works because requests are effectively handled one at a time (see 2.12).
- **Cost:** a single connection **can't be used safely by several requests at once**, and if the database drops the connection, the app has no way to reconnect.
- **Alternative:** a `psycopg_pool.ConnectionPool` (the package is already in `requirements.txt`), passed to `PostgresSaver`.

### 7.12 Client-side PDF generation

- **Why:** no server work, no extra backend dependency, and it is instant.
- **Cost:** the PDF is an **image-based render** (html2canvas), so text may not be selectable or searchable. The look depends on the browser. Long content may split across pages awkwardly.
- **Alternative:** server-side PDF generation (for example WeasyPrint or ReportLab) for consistent, text-based PDFs.

### 7.13 Plain HTML/CSS/JS frontend instead of React

- **Why:** one page with one form and one result area doesn't need a framework. There is no build step, it loads fast, and the backend developer can own it.
- **Cost:** it won't scale well to a complex UI (chat history, editable plans, streaming).

---

# PART 8: Honest Limitations, and How You Would Fix Them

Interviewers respect candidates who know their project's weak points. Raise these yourself when it fits, and always pair a weakness with its fix.

| # | Limitation | Why it matters | Fix |
|---|---|---|---|
| 1 | **The flight agent doesn't search the actual route.** It calls `list_airports`/`list_airlines` with no filters and truncates them; durations and fares come from the LLM. | The flight section is mostly the LLM's general knowledge, so it may be wrong. | Extract origin and destination first (the legacy rule-based parser already does this), then call a route-filtered flights tool. For real prices, use a fares API (Amadeus, Skyscanner). |
| 2 | **Every step runs in sequence.** | Latency is the sum of all steps. | Run flight, hotel and weather in parallel (fan-out/fan-in). Stream the final answer. |
| 3 | **The event loop is blocked.** A sync pipeline is called inside an `async def` route, with `nest_asyncio`. | The server handles one trip at a time, and even `/health` waits. | Make the route a plain `def` (runs in a thread pool), or make the pipeline fully async (`ainvoke`, async nodes, `AsyncPostgresSaver`) and remove `nest_asyncio`. |
| 4 | **Uneven error handling.** Only the flight agent has `try/except`. | A Tavily or weather failure (for example, a city OpenWeather doesn't recognise, which makes `get_forecast` hit a `KeyError` because it never checks the status code) fails the **whole request** with a 500. | Wrap each data agent in `try/except` with a fallback message, add timeouts and retries with backoff, and check the API status in `get_forecast`. |
| 5 | **The history is saved but not used.** | Follow-ups like "make it cheaper" lose their context. | Put recent messages in the prompts, or add a query-rewriting node. |
| 6 | **The `llm_calls` counter is wrong per node.** The hotel agent adds 1 without calling an LLM; the weather agent calls the LLM (`extract_destination`) but doesn't add 1. | The total happens to come out at 4, which matches the real count, but only by coincidence. It is misleading for cost tracking. | Count where the LLM is actually called, or use a LangChain callback / LangSmith tracing to count calls and tokens accurately. |
| 7 | **The forecast covers only about 15 hours** (the first 5 three-hour entries) and ignores the trip dates. | "Weather for your trip" is really "weather for the next few hours". | Take the trip dates from the query, summarise the forecast per day, and use climate averages for dates more than 5 days ahead. |
| 8 | **Possible XSS.** LLM output (which may contain text from web search) goes through `marked.parse()` and then `innerHTML` without sanitising. | Injected HTML or script from a malicious web page could run in the user's browser. | Sanitise with **DOMPurify** before inserting: `DOMPurify.sanitize(marked.parse(answer))`. |
| 9 | **Internal error messages are sent to the client** (`"error": str(e)`). | This can expose internal details (paths, library errors). | Log the details on the server and return a generic message with a request ID. |
| 10 | **No authentication, rate limiting or cost controls.** | Anyone can call the endpoint, using up Groq, Tavily and AviationStack quotas. | Add an API key or user login, rate limiting (for example `slowapi`), and per-user quotas. |
| 11 | **A single database connection, no reconnect.** | Fragile under load or after a network drop. | Use a connection pool (`psycopg_pool`). |
| 12 | **A new MCP session (and, for stdio, a new process) per tool call.** | Wasted startup time on every request. | Keep persistent sessions for the life of the app. |
| 13 | **The Docker image has no `uvx`.** | The AviationStack server can't start in the container, so the flight section always says "unavailable". | Install `uv` in the Dockerfile, or switch to an HTTP-based server for flights. |
| 14 | **No automated tests.** `test.py` is a manual connection check. | Changes can break things without anyone noticing. | Write unit tests for the nodes with a **mocked LLM and mocked tools**, an API test with FastAPI's `TestClient`, and a few end-to-end tests with fixed prompts. |
| 15 | **The Tavily API key is in the URL.** | URLs end up in logs. | Use header-based authentication if supported, and never log the URL. |
| 16 | **Hotel results are not truncated** before being placed into two prompts. | Risk of using too many tokens or exceeding the context window. | Summarise or truncate them, or format them like the legacy `tavily_tool.py` (top 5 results, 300-character snippets). |
| 17 | **No streaming.** The user waits for the entire pipeline with only a spinner. | Poor perceived performance. | Stream progress per node (LangGraph `stream()`) and stream the final answer's tokens using Server-Sent Events. |

---

# PART 9: Interview Questions with Model Answers

Practise saying these out loud. Answers are short on purpose. Expand only if the interviewer asks.

---

### About the project as a whole

**Q1. Explain your project.**
Use the 30-second pitch (1.4), then the 3-minute structure (1.5) if they want more.

**Q2. Why did you build this? What was your role?**
"Trip planning is spread across many tools, and I wanted to learn how to build a real multi-step LLM system that uses live data instead of only the model's memory. I designed the pipeline, wrote the agents and prompts, set up the MCP client for three servers, wrote the weather MCP server, connected Postgres checkpointing, and built the FastAPI backend and frontend." *(Adjust to what you actually did.)*

**Q3. What was the hardest part?**
Pick a real one. Good honest options from the code:
- *Async/sync mismatch:* "The MCP client is async but my LangGraph nodes were sync, inside an async FastAPI route, so `asyncio.run` failed with 'cannot be called from a running event loop'. I used `nest_asyncio` to unblock myself, and I know the proper fix is an async-native pipeline."
- *Failure isolation:* "Originally I initialised all MCP servers together, so if AviationStack failed, hotel search broke too. I split initialisation per server so failures stay contained."
- *Windows subprocess environments:* "My stdio MCP servers didn't start because a custom env dropped `PATH` and system variables, so I copied the full environment and then added the key."

---

### LLM and agent concepts

**Q4. Is this really a multi-agent system?**
See 2.6. "Each node is a specialised agent with its own role, prompt and data source, but the control flow is a fixed pipeline, a workflow rather than autonomous agents. I chose that on purpose for predictability, cost and easier debugging. To make it dynamic, I'd add a router with conditional edges or give the tools to a ReAct agent."

**Q5. What is the difference between a chain, a workflow and an agent?**
"A chain or workflow follows a path the developer wrote in code. In an agent, the LLM decides the next action, such as which tool to use and when to stop, usually in a loop like ReAct. Workflows are predictable and cheap; agents are flexible but less predictable."

**Q6. How do you reduce hallucination?**
"By grounding: I fetch real data (Tavily search results, OpenWeather data) and put it in the prompt so the model uses facts instead of memory. That's the RAG idea, using live APIs instead of a vector database. I also tell the model explicitly to say when pricing isn't available. To go further, I'd use structured outputs, ask the model to cite its sources, and make the flight tool route-specific."

**Q7. What is RAG? Does your project use it?**
"Retrieval-Augmented Generation means retrieving relevant information and adding it to the prompt before the model generates its answer. My project uses the same principle, with retrieval from web search and APIs rather than embeddings and a vector store. There are no embeddings or vector database here."

**Q8. Why did you use Groq?**
See 7.6. "Fast inference matters because I make four LLM calls in sequence. It also has a free tier and runs an open model. With LangChain, switching providers is a one-line change."

**Q9. What is a context window, and how did you handle it?**
"It's the maximum number of tokens the model can take in. The airport and airline lists are large, so I truncate each to 3,000 characters. That's crude, since it keeps the beginning rather than the relevant part. The better approach is to filter for relevant data or summarise it before it reaches the prompt."

**Q10. What is temperature?** *(It is a common follow-up.)*
"A sampling setting: low temperature gives more deterministic, focused output, and high temperature gives more varied, creative output. I use the default here. For extraction tasks like `extract_destination`, I'd set it to 0 for consistent results."

---

### LangGraph

**Q11. Why LangGraph instead of just calling functions one after another?**
"For a linear flow, plain functions would work. LangGraph gives me built-in checkpointing per thread, a clear state model with reducers, and an easy path to parallel branches, conditional routing, retries and human-in-the-loop, without rewriting the code."

**Q12. What is the state in LangGraph? What is a reducer?**
"The state is a shared typed dictionary that every node reads from and returns partial updates to. A reducer defines how an update is merged. By default the new value overwrites the old one. I use `Annotated[list, operator.add]` on `messages` so new messages are appended instead of replacing the list."

**Q13. What is a checkpointer, and what is a thread ID?**
"A checkpointer saves a snapshot of the state after every step. Mine is PostgresSaver. The thread ID is the key that separates conversations: same thread ID, same history. The frontend keeps the thread ID in localStorage so a user continues their own thread."

**Q14. How would you run the flight, hotel and weather agents in parallel?**
"Add edges from START to all three, and from each of the three to the itinerary agent. LangGraph runs them in the same super-step and waits for all of them before the itinerary node. They write to different state keys, so there are no conflicts, and `messages` already uses an append reducer. Latency drops from the sum of the three to the slowest one."

**Q15. How would you add conditional logic, for example skipping flights if the user only wants hotels?**
"Add a router node that classifies the intent, ideally with structured output, and use `add_conditional_edges` with a function that returns the next node's name based on that classification."

**Q16. What happens if the server crashes halfway through a run?**
"The state up to the last completed node is checkpointed in Postgres, so the thread's progress isn't lost. LangGraph can resume a thread from its latest checkpoint. Right now my API doesn't expose resuming, and a new request starts a fresh run, but the infrastructure supports it."

---

### MCP

**Q17. What is MCP, and why use it?**
"The Model Context Protocol is an open standard from Anthropic for connecting AI applications to tools and data. Servers expose tools, resources and prompts. Clients discover and call them over JSON-RPC. It turns the M×N integration problem into M+N. I used it for decoupling and reuse: my agents call a standard interface, and my weather server could be plugged into any MCP host, like Claude Desktop, unchanged."

**Q18. Explain the MCP transports you used.**
"stdio for AviationStack and my weather server: the client starts the server as a child process and talks over stdin/stdout, which is local and simple. Streamable HTTP for Tavily: a remote hosted server reached over HTTP, which can be shared but adds network latency and a third-party dependency."

**Q19. How does your custom MCP server work?**
"It's built with FastMCP. I decorate two functions, `get_current_weather` and `get_forecast`, with `@mcp.tool()`. FastMCP builds their input schemas from the type hints and handles the JSON-RPC protocol. Each tool calls OpenWeather and returns a trimmed dictionary with only the fields the LLM needs, which saves tokens. `mcp.run()` serves it over stdio."

**Q20. How does the client know which tools a server has?**
"Discovery. The client sends `tools/list`, and the server returns each tool's name, description and JSON Schema for its inputs. `get_tools(server_name=...)` does this, and I pick tools by name and cache them."

**Q21. MCP vs. direct API calls: which is better?**
See 7.3. Give both sides. Finish with: "For a single small integration, direct calls are simpler and faster. MCP pays off when tools are reused across apps, when you want LLM-driven tool use, or when you rely on existing servers."

**Q22. What is the difference between MCP and function calling?**
"Function calling is a model capability: the LLM outputs a structured request to call a function. MCP is a protocol for how tools are **packaged, discovered and served** to an application. They work together: an MCP host can take tools discovered through MCP and give them to the model for function calling."

---

### Backend, async and the database

**Q23. What does `nest_asyncio` do, and why do you need it?**
See 2.12. "My nodes are sync and call async MCP helpers with `asyncio.run`, but they run inside FastAPI's already-running event loop, which normally raises an error. `nest_asyncio` patches asyncio to allow nested loops. It's a workaround. The better design is an async-native pipeline, or making the route a plain `def` so it runs in a worker thread."

**Q24. Can your server handle many users at once?**
Be honest. "Not well right now. The pipeline blocks the event loop, so requests are effectively handled one at a time, and I use a single database connection. To scale, I'd make it async or thread-pooled, use a connection pool, run the three data agents in parallel, keep persistent MCP sessions, run several Uvicorn workers or containers behind a load balancer (state is already in Postgres, so instances don't need to share memory), and add caching and rate limiting. For long jobs, I'd move to a task queue and stream progress to the user."

**Q25. Why `autocommit=True` and `dict_row`?**
"PostgresSaver requires both. Autocommit makes each checkpoint write commit immediately instead of sitting in an open transaction. `dict_row` returns rows as dictionaries, which the saver expects."

**Q26. What does Pydantic do in your API?**
"It validates the request body against `TravelRequest`. A missing or wrongly typed `message` is rejected automatically with 422, before my code runs. I also check for an empty string myself and return 400."

**Q27. How do you handle secrets?**
"They're in a git-ignored `.env` file, loaded with python-dotenv and read from environment variables. The app fails fast at startup if critical keys are missing. One improvement: the Tavily key currently goes in the URL query string, which can end up in logs, so I'd move it to a header."

**Q28. Why `certifi`?**
"Some Python installs, especially on Windows and macOS, have missing or old root certificates, which causes SSL verification errors on HTTPS calls. Pointing `SSL_CERT_FILE` and `REQUESTS_CA_BUNDLE` at certifi's certificate bundle fixes that for every library."

---

### Testing, quality and the future

**Q29. How did you test it?**
Be honest. "Mostly manually and with diagnostic scripts. `test.py` checks which MCP servers connect and lists their tools. Next steps: unit tests for each node with a mocked LLM and mocked tools, API tests with FastAPI's TestClient, and a small evaluation set of trip prompts with checks on the output, like whether all seven sections are present."

**Q30. How would you evaluate the quality of the plans?**
"Automatic checks for structure (all sections present, day count matches the request); an LLM-as-judge that scores relevance, budget-awareness and grounding against the retrieved data; and human review of a sample. I'd track latency, tokens and cost per request with tracing such as LangSmith."

**Q31. What would you improve first?**
"Three things: run the data agents in parallel and stream the response for speed; make the flight agent route-specific, reusing my earlier rule-based parser, for accuracy; and add consistent error handling with retries plus HTML sanitisation for reliability and security."

**Q32. Why is there a `tools/` folder that isn't used?**
"It's the earlier version, where I called AviationStack and Tavily directly, including a rule-based route parser that maps city and country names to IATA codes. I moved to MCP for standardisation and kept these for reference. Honestly, the old flight tool was more route-specific than the current MCP calls, and I'd bring that route extraction back in."

**Q33. How would you add real bookings?**
"Integrate a booking API (Amadeus for flights, a hotel API for hotels), use structured outputs for the options, and add a human-in-the-loop step. LangGraph can pause before a 'book' node and wait for the user's confirmation. The checkpointer keeps the state while it waits. I'd keep payment completely outside the LLM's control."

---

# PART 10: Glossary (Quick Revision)

**Agent:** an LLM-driven component that decides its own next action, often by choosing tools in a loop. Used loosely in this project to mean "specialised pipeline step".
**AIMessage / HumanMessage / SystemMessage:** LangChain message types for the model's reply, the user's input, and the behaviour instructions.
**Annotated:** a Python typing feature used here to attach a reducer to a state field.
**ASGI:** the async interface between Python web apps and servers. Uvicorn is an ASGI server.
**`asyncio.run`:** runs a coroutine in a new event loop. Fails if a loop is already running, unless `nest_asyncio` is applied.
**AviationStack:** an aviation data API (flight status, airports, airlines). It has no ticket prices.
**certifi:** a package with trusted root certificates, used to fix SSL verification errors.
**Checkpointer:** saves graph state after every step, keyed by thread ID. Here, `PostgresSaver`.
**Compile (LangGraph):** checks the graph and makes it runnable; this is also where the checkpointer is attached.
**Conditional edge:** an edge whose target is chosen at runtime by a function.
**Context window:** the maximum number of tokens a model can process at once.
**Coroutine:** a function defined with `async def`. It runs on an event loop.
**Docker:** packages the app into a portable container image.
**Edge:** a connection between nodes that sets the execution order.
**Event loop:** the scheduler that runs async tasks, switching between them while they wait.
**FastAPI:** a Python async web framework with type-hint-based validation.
**FastMCP:** a Python framework for building MCP servers with `@mcp.tool()` decorators.
**Grounding:** basing LLM output on real retrieved data in the prompt.
**Groq:** an LLM inference provider using LPU hardware for very fast responses.
**Hallucination:** confident but false output from an LLM.
**html2pdf.js:** a browser library that turns HTML into a PDF.
**IATA code:** a three-letter airport code (DAC, NRT, DXB).
**Inference:** running a trained model to produce output.
**JSON-RPC 2.0:** the message format MCP uses for requests and responses.
**JSON Schema:** describes the shape of JSON data. MCP uses it to describe tool inputs.
**LangChain:** a framework of building blocks for LLM apps (models, messages, tools).
**LangGraph:** a library for building stateful, graph-based LLM workflows and agents.
**langchain-mcp-adapters:** converts MCP tools into LangChain tools; provides `MultiServerMCPClient`.
**Lazy initialisation:** creating something only on first use, then caching it.
**LLM:** Large Language Model; here Llama 3.3 70B Versatile.
**localStorage:** browser storage that persists across page reloads. Holds the thread ID.
**marked.js:** turns Markdown into HTML in the browser.
**MCP:** Model Context Protocol, an open standard for connecting AI apps to tools and data.
**MCP Host / Client / Server:** the app / the connector inside the app / the program exposing tools.
**MemorySaver:** LangGraph's in-memory checkpointer (lost on restart).
**`nest_asyncio`:** a patch that allows nested event loops.
**Node:** a function in the graph that reads the state and returns updates.
**OpenWeather:** a weather API (current weather and a 5-day/3-hour forecast).
**`operator.add`:** used as a reducer to append to lists.
**Prompt / prompt template:** the model input / an input with placeholders filled at runtime.
**Pydantic / BaseModel:** data validation with type hints. Invalid requests get a 422.
**psycopg:** the PostgreSQL driver for Python.
**RAG:** Retrieval-Augmented Generation; retrieve relevant data and add it to the prompt.
**ReAct:** the Reason + Act agent loop: think, call a tool, look at the result, repeat.
**Reducer:** a function that decides how a state update is merged (overwrite or append).
**Resources / Prompts (MCP):** the other two MCP primitives besides tools. Not used here.
**`sslmode=require`:** forces an encrypted connection to Postgres.
**State:** the shared, typed data passed between graph nodes.
**StateGraph:** the LangGraph class for building a graph over a state schema.
**stdio transport:** MCP over a child process's stdin/stdout. Local only.
**Streamable HTTP transport:** MCP over HTTP to a remote server.
**Structured output:** making an LLM return data in a fixed schema (for example Pydantic or JSON).
**Super-step:** one round of graph execution in which all ready nodes run. A checkpoint is saved after each.
**`sys.executable`:** the path of the running Python interpreter.
**Tavily:** a search API built for LLMs that returns cleaned content.
**Thread ID:** the key that separates conversations in the checkpointer.
**Token:** the unit of text an LLM processes (about 4 characters).
**Tool / tool calling:** a function an LLM can use / the mechanism for the model to request it.
**Truncation:** cutting input to a size limit (here, 3,000 characters).
**TypedDict:** a type hint for a dictionary with fixed keys.
**Uvicorn:** the ASGI server that runs FastAPI.
**`uvx`:** runs a Python tool in a temporary isolated environment (from `uv`).
**UUID4:** a random unique ID; used for new thread IDs.
**Workflow:** a developer-defined, fixed sequence of steps (as opposed to an agent).
**XSS:** Cross-Site Scripting; untrusted HTML or script running in a user's browser.

---

# PART 11: Last-Minute Revision Sheet

**One line:** One sentence in → a five-node LangGraph pipeline (flight, hotel, weather, itinerary, final) → real data through three MCP servers → Groq Llama 3.3 70B writes the plan → state checkpointed in Postgres by thread ID → FastAPI + vanilla JS frontend.

**The flow in 10 steps:**
1. The browser POSTs `{message, thread_id}` to `/api/travel`.
2. Pydantic validates the body; an empty message gets 400.
3. `run_travel_agent` creates a thread ID if needed, builds the initial state, and calls `travel_graph.invoke`.
4. **Flight:** AviationStack MCP (stdio, `uvx`) `list_airports` + `list_airlines`, truncated to 3,000 characters, then the LLM writes flight guidance (it has `try/except`).
5. **Hotel:** Tavily MCP (remote HTTP) `tavily_search("Best hotels for ...")`; raw result, no LLM.
6. **Weather:** the LLM extracts the destination, then the custom weather MCP (stdio, FastMCP) gets current weather + 5 forecast entries.
7. **Itinerary:** the LLM combines flights, hotels and weather into a day-by-day plan.
8. **Final:** the LLM formats everything into 7 sections; the answer is `messages[-1]`.
9. A checkpoint is saved to Postgres after every node.
10. JSON goes back; the browser stores the thread ID in localStorage, renders the Markdown, and offers Copy and PDF.

**Numbers to remember:** 5 nodes · 4 LLM calls · 5 MCP tool calls · 3 MCP servers · 2 transports · 7 output sections · 3,000-character truncation · 5 forecast entries (about 15 hours).

**Keywords to say confidently:** StateGraph, node, edge, START/END, reducer (`operator.add`), checkpointer, thread ID, PostgresSaver, MCP host/client/server, tools/resources/prompts, JSON-RPC, stdio vs Streamable HTTP, FastMCP, tool discovery, grounding, RAG, hallucination, context window, truncation, workflow vs agent, ReAct, event loop, `nest_asyncio`, Pydantic, ASGI/Uvicorn.

**Top trade-offs (one line each):**
- Fixed pipeline: predictable and cheap, but not flexible.
- Sequential: simple, but slow. Fix with fan-out/fan-in for the three data agents.
- MCP: standard, decoupled and reusable, but more layers and latency, and less control.
- stdio vs HTTP: local and simple vs. shared and hosted.
- Groq: fast and free, but rate limits and weaker than frontier models.
- LLM extraction vs rules: flexible vs. deterministic.
- Postgres vs memory: durable and multi-instance vs. simple.

**Weak points to admit, each with its fix:**
- The flight data isn't route-specific → route extraction + filtered flights API (+ a fares API).
- The event loop is blocked → async pipeline or a plain `def` route.
- Only the flight agent handles errors → `try/except`, retries and timeouts on every agent.
- History is saved but unused → put history in prompts or add query rewriting.
- XSS through `innerHTML` → DOMPurify.
- No tests → mocked unit tests + TestClient + an evaluation set.

**Closing line for any "improve it" question:**
> "Parallelise the data agents and stream the answer for speed, make flight data route-specific for accuracy, and add consistent error handling, sanitisation and tests for reliability. The LangGraph and checkpointing foundation makes each of these a small change, not a rewrite."
