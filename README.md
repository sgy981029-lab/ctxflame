# ctxflame

Local LLM & Agent HTTP/stdio traffic inspector with cumulative context flamegraphs, rule-based anomaly checks, and single-step replay diff.

[![CI](https://github.com/sgy981029-lab/ctxflame/actions/workflows/ci.yml/badge.svg)](https://github.com/sgy981029-lab/ctxflame/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![Dependencies](https://img.shields.io/badge/dependencies-stdlib%20only-brightgreen.svg)](#installation)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

`ctxflame` runs a local reverse proxy (plus an optional `stdio` wrapper for MCP servers) that stores traces in a local SQLite WAL database and renders context attribution flamegraphs in a built-in web UI. Nothing leaves your machine except the requests your agent already sends upstream.

## What it does

In multi-turn agents, context cost grows quadratically: a single 10k-token tool output added on Turn 2 gets resent on Turns 3..8, costing 60k+ cumulative input tokens. Similarly, mutating a system prompt mid-session (e.g., injecting a timestamp) silently invalidates KV prefix caches.

`ctxflame` captures those requests transparently without SDK instrumentation:

- **Streaming reverse proxy with keep-alive pooling**: Standard-library `asyncio` HTTP/HTTPS proxy supporting OpenAI Chat Completions, OpenAI Responses API (`/v1/responses`), Anthropic Messages API (`/v1/messages`), and Google Gemini native endpoints (`:generateContent` / `:streamGenerateContent`). Reuses upstream TCP/TLS connections via an HTTP/1.1 keep-alive pool.
- **Prefix-hash session clustering**: Groups stateless HTTP requests into `Session -> Turn -> Tool Call` trees automatically, including turns where a system prompt changed mid-session.
- **Cumulative context flamegraph**: Breaks down each turn by category (`system`, `tool_schema`, `tool_result`, `assistant`, `user`) and attributes total billed tokens across the full session (`self_tokens x retransmits`).
- **Rule-based diagnostics**: Flags 6 common agent inefficiencies:
  - `CONTEXT_BLOAT` (oversized tool outputs retransmitted across turns)
  - `CACHE_BUST` (mid-session system prompt or tool schema changes)
  - `TOOL_LOOP` (consecutive calls to the same tool with near-identical arguments)
  - `SCHEMA_OVERHEAD` (large tool catalogs with mostly unused schemas)
  - `RETRY_STORM` (consecutive HTTP 4xx/5xx failures or tool error cascades)
  - `REASONING_OVERKILL` (hidden thinking/reasoning tokens dominating output cost)
- **MCP `stdio` wrapper (`ctxflame wrap`)**: Transparently bridges stdin/stdout JSON-RPC 2.0 (both newline-delimited and `Content-Length` framed) to measure MCP tool execution latency, error rate, and returned token footprint.
- **Single-step replay & diff**: Simulate truncating oversized tool results, pruning unused tool schemas, or switching models offline (no API key required) or live against your configured upstream, with unified diffs and projected session savings.
- **CI budget gate (`ctxflame check`) & static HTML export (`ctxflame export`)**: Fail CI builds when traces exceed token/cost budgets or trigger critical diagnostics, or bundle captured traces into a standalone offline HTML file.

## Real-World Case Study (`deepseek-chat`)

Using [examples/real_agent_case_study.py](examples/real_agent_case_study.py), we ran a real multi-turn tool-use coding agent (`list_files`, `grep_repo`, `read_file`) against this repository through `ctxflame` on `deepseek-chat` (`https://api.deepseek.com`), both before and after fixing the issues flagged by `ctxflame`:

- **Naive run** had 3 typical agent bugs: unpaginated `grep_repo` dumping full file contents, a per-turn UTC timestamp injected into the system prompt, and 7 unused tool schemas attached on every turn.
- **After fixes** (bounding tool output to 1,400 chars, keeping the system prompt prefix byte-identical, and pruning unused tools):

| Metric | Naive Agent | After `ctxflame` Fixes | Delta |
|---|---:|---:|---:|
| Turns | 3 | 5 | +2 |
| Total Tokens | 29,612 | 11,714 | **-60.4%** |
| Input Tokens | 29,174 | 10,899 | **-62.6%** |
| Prompt Cache Hit | 0.0% | 69.3% (85% by Turn 5) | **+69.3%** |
| Est. Cost (USD) | $0.00464 | $0.00101 | **-78.1%** |
| Diagnostics Alerts | 5 (`CONTEXT_BLOAT` x2, `CACHE_BUST` x2, `SCHEMA_OVERHEAD`) | 0 | -5 |
| `ctxflame check` Gate | FAIL | PASS | - |

*Engineering note: running this real trace also exposed a false positive in our initial `TOOL_LOOP` heuristic — paginated `read_file` calls over distinct line ranges of the same file had >0.72 string similarity. We updated `_detect_tool_loops` to recognize distinct range/pagination parameters (`start`, `end`, `offset`, `cursor`, `page`) without suppressing real loops.*

Reproduce with your own API key:

```bash
export OPENAI_API_KEY="sk-..."
python examples/real_agent_case_study.py --upstream https://api.deepseek.com --model deepseek-chat
```

## Architecture

```mermaid
flowchart LR
    Agent["Agent / SDK\n(OpenAI · Anthropic · Gemini)"] -->|"BASE_URL"| Proxy["Async Streaming Proxy\n(HTTP/1.1 Keep-Alive Pool)"]
    Proxy -->|"Streaming SSE / JSON"| Upstream["Configured Upstream API"]
    Agent -.->|"stdio JSON-RPC 2.0"| Wrap["ctxflame wrap"]
    Wrap -.-> MCP["Local MCP Server"]
    Proxy -.->|"Background thread tap"| Parser["Protocol Parsers\n& Usage Calibration"]
    Parser --> Store["SQLite WAL Store\n& Session Linker"]
    Wrap -.-> Store
    Store --> Engine["Flamegraph · 6-Rule Linter\nReplay · CI Gate"]
    Engine --> UI["Local Web UI (Same-Origin)\n& Static HTML Export"]
```

## Installation

Requires Python 3.11+. Core functionality has zero third-party runtime dependencies.

```bash
git clone https://github.com/sgy981029-lab/ctxflame.git
cd ctxflame
pip install -e .

# Optional: exact BPE token counting via tiktoken (otherwise uses a calibrated heuristic)
pip install -e ".[tiktoken]"
```

Or run directly from source:

```bash
PYTHONPATH=src python -m ctxflame demo --open
```

## Usage

### 1. Explore with synthetic demo traces

```bash
ctxflame demo --open
```

Starts the proxy and dashboard at `http://127.0.0.1:8787` seeded with 4 synthetic sessions (OpenAI context bloat + cache bust, Anthropic tool loop + schema overhead, Gemini reasoning overkill, and an optimized baseline) plus sample MCP calls.

### 2. Inspect a real agent

```bash
# Start proxy + terminal live tail + local dashboard
ctxflame start --port 8787

# Point your SDK or CLI at the local proxy
export OPENAI_BASE_URL="http://127.0.0.1:8787/v1"
export ANTHROPIC_BASE_URL="http://127.0.0.1:8787"
export GEMINI_API_BASE_URL="http://127.0.0.1:8787"
```

To target DeepSeek, Ollama, or another OpenAI-compatible gateway:

```bash
ctxflame start --openai-upstream http://127.0.0.1:11434
```

### 3. Wrap a stdio MCP server

```bash
ctxflame wrap --name my-mcp -- python my_mcp_server.py
```

### 4. CI gate, reports, and offline HTML export

```bash
# List sessions in terminal
ctxflame sessions

# Fail with non-zero exit code if budget or diagnostic thresholds are violated
ctxflame check --all --max-cost 0.05 --max-tokens 30000 --fail-on critical --format markdown

# Export a Markdown audit report
ctxflame report -o audit_report.md

# Export a self-contained offline HTML dashboard (can be hosted on GitHub Pages)
ctxflame export --all --format html -o docs/index.html
```

## Security Model

Because `ctxflame` captures full prompts and tool outputs locally, the dashboard API applies local hardening by default:

- **Same-origin only**: Internal `/api/*` and `/` routes do not emit `Access-Control-Allow-Origin: *` and reject cross-origin `Origin` headers and `OPTIONS` preflights.
- **Host header validation**: Requests to dashboard/API endpoints must carry a local `Host` (`127.0.0.1`, `localhost`, `[::1]`, or the configured bind host), mitigating DNS rebinding attacks.
- **No arbitrary replay targets**: `/api/replay` only forwards live replays to the upstream URLs configured at server startup; arbitrary target URLs from request bodies are ignored.
- **No API key persistence**: Request authorization headers are forwarded upstream but never stored in SQLite.

## Development & Testing

```bash
# Install dev tools (pytest, ruff)
pip install -e ".[dev]"

# Lint & run tests
ruff check src tests benchmarks
pytest -v
```

You can also run the local loopback latency benchmark (note: measures unencrypted loopback overhead without TLS or real upstream RTT):

```bash
python benchmarks/proxy_overhead.py --requests 150
```

## Known Limitations

- **Reference pricing estimates**: Built-in per-million-token rates in `pricing.py` are reference estimates and may lag behind provider price updates. Override them via `CTXFLAME_PRICING_FILE=/path/to/prices.json`.
- **HTTP/1.1 only**: Upstream proxy currently speaks HTTP/1.1 (with keep-alive pooling) rather than HTTP/2.
- **Synthetic demo data**: The built-in `ctxflame demo` dataset uses synthetic traces to showcase diagnostic rules deterministically; see `ctxflame start` to capture real agent runs.
- **Manual `BASE_URL` routing**: Agents must respect `OPENAI_BASE_URL` / `ANTHROPIC_BASE_URL` / `GEMINI_API_BASE_URL` (or pass a custom base URL to their client).

## License

MIT
