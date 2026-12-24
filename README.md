# 🔥 ctxflame

**Zero-setup local LLM & Agent traffic inspector with cumulative context flamegraphs, MCP stdio tracing, automated anomaly diagnostics, CI/CD budget gates, and single-step Replay & Diff.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0%20required-brightgreen.svg)](#installation)
[![Version](https://img.shields.io/badge/version-0.2.0-orange.svg)](#)
[![CI](https://github.com/sgy981029-lab/ctxflame/actions/workflows/ci.yml/badge.svg)](https://github.com/sgy981029-lab/ctxflame/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/demo-interactive%20flamegraph-f97316.svg)](https://sgy981029-lab.github.io/ctxflame/)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

> **Stop debugging multi-turn AI Agents blind.**  
> Route OpenAI, Anthropic, or Gemini traffic through `ctxflame` — and wrap any stdio MCP server — with **zero SDK changes, zero cloud accounts, and zero third-party dependencies**.  
> 🚀 **[Try the Live Interactive Flamegraph Demo →](https://sgy981029-lab.github.io/ctxflame/)** (zero install, runs directly in your browser)

---

## Why `ctxflame`?

In multi-turn Agents, a single 11,000-token untruncated tool output injected on Turn 2 gets **retransmitted on every subsequent turn** — silently burning 57,000+ tokens. Or a dynamic timestamp injected into your system prompt silently **busts your KV Prompt Cache** mid-session. Or a reasoning model spends **88% of output tokens thinking** on a trivial JSON classification step.

**`ctxflame` is Chrome DevTools + `htop` for local Agent development**:

* **Zero Instrumentation, Zero Required Dependencies**: Pure Python 3.11+ standard library (`asyncio` + `sqlite3` WAL) with an embedded single-page interactive Web UI.
* **Multi-Protocol Streaming Proxy + Live Tail**: Supports **OpenAI Chat Completions & Responses API (`/v1/responses`)**, **Anthropic Messages API**, and **Google Gemini native API** (plus DeepSeek, Qwen, Ollama, vLLM), with colorized terminal Live Tail logs.
* **End-to-End MCP `stdio` Wrapper (`ctxflame wrap`)**: Transparently proxies newline JSON-RPC 2.0 and LSP `Content-Length` framed MCP servers to trace tool latency, error rates, and returned token footprints alongside LLM turns.
* **Automatic Session Clustering**: Groups scattered HTTP requests into `Session → Turn → Tool Call` trees via message prefix hashing — even when a mutated system prompt breaks the prefix.
* **Cumulative Context Tax Flamegraph**: Zoomable SVG icicle flamegraph for both single-turn breakdowns and **session-wide cumulative cost attribution** (`self_tokens × retransmits`).
* **6 Built-in Agent Linter Rules**:
  1. `CONTEXT_BLOAT` — Oversized tool results taxed repeatedly across turns
  2. `CACHE_BUST` — Mid-session system prompt or tool schema mutations invalidating KV prompt cache
  3. `TOOL_LOOP` — Consecutive invocations of the same tool with near-identical arguments
  4. `SCHEMA_OVERHEAD` — Bloated or unused MCP/function tool definitions
  5. `RETRY_STORM` — Consecutive upstream HTTP errors or cascading tool failures
  6. `REASONING_OVERKILL` — Hidden thinking/reasoning tokens dominating output cost on routine steps
* **Single-Step Replay & Diff**: Auto-truncate bloated tool outputs, prune unused tool schemas, switch models, and inspect exact token/cost reduction + Unified Diff (**offline zero-key simulation** or **live upstream replay**).
* **CI/CD Cost & Anomaly Gate (`ctxflame check`)**: Fail pull requests in GitHub Actions if agent runs exceed cost/token budgets, drop cache hit rate, or trigger critical anomalies.
* **GitHub Pages Offline Export (`ctxflame export`) & Session A/B Compare**: Bundle interactive flamegraphs into a single self-contained HTML file and compare "Before vs After" optimization sessions side-by-side.

---

## Architecture

```mermaid
flowchart LR
    Agent["Agent / SDK / CLI\n(OpenAI · Anthropic · Gemini)"] -->|"BASE_URL"| Proxy["Async Streaming Proxy\n(asyncio HTTP/HTTPS + Live Tail)"]
    Proxy -->|"Zero-buffer SSE / JSON"| Upstream["Upstream LLM API\n(GPT-6 · Claude 5 · Gemini 4 · DeepSeek)"]
    Agent -.->|"stdio JSON-RPC 2.0"| Wrap["ctxflame wrap\n(MCP Subprocess Bridge)"]
    Wrap -.-> MCP["Local MCP Server"]
    Proxy -.->|"Background thread tap"| Parser["Multi-Protocol Parsers\n& Usage Calibration"]
    Parser --> Store["SQLite WAL Store\n& Prefix Session Linker"]
    Wrap -.-> Store
    Store --> Engine["Cumulative Flamegraph\n& 6-Rule Linter / CI Gate"]
    Engine --> UI["Embedded Web UI + SSE Feed\nReplay/Diff · Compare A/B · Static HTML"]
```

---

## Quick Start

### Installation

```bash
git clone https://github.com/sgy981029-lab/ctxflame.git
cd ctxflame
pip install -e .

# Optional: exact BPE counting with tiktoken (otherwise uses calibrated heuristic)
pip install -e ".[tiktoken]"
```

Or run directly from source without installing:

```bash
PYTHONPATH=src python -m ctxflame demo --open
```

### 1. Try the Built-in Interactive Demo (Zero API Key Needed)

```bash
ctxflame demo --open
```

Launches `http://127.0.0.1:8787` pre-loaded with **4 realistic Agent sessions + 7 wrapped MCP tool calls**:
1. **OpenAI `gpt-6.2-sol` Debugging Agent** — `CONTEXT_BLOAT` (11k-token `search_codebase` dump resent 5×) + `CACHE_BUST` (timestamp in system prompt on Turn 4).
2. **Anthropic `claude-sonnet-5-6` SQL Research Agent** — `TOOL_LOOP` (4× near-identical failing SQL queries) + `SCHEMA_OVERHEAD` (10/12 unused MCP tools) + `RETRY_STORM`.
3. **Google Gemini `gemini-4-neon` Ticket Triage Agent** — `REASONING_OVERKILL` (6,600 hidden thinking tokens = 99% of output).
4. **OpenAI `gpt-6-luna` Optimized Baseline** — compact truncated outputs, high cache hit, zero alerts (great to compare against Session 1 in the **Compare A/B** tab!).

### 2. Inspect Real Agents & Wrap MCP Servers

```bash
# Start proxy + terminal Live Tail + Web dashboard
ctxflame start --port 8787

# Route any SDK / CLI through ctxflame
export OPENAI_BASE_URL="http://127.0.0.1:8787/v1"
export ANTHROPIC_BASE_URL="http://127.0.0.1:8787"
export GEMINI_API_BASE_URL="http://127.0.0.1:8787"

# Wrap any stdio MCP server for end-to-end tool latency & payload tracing
ctxflame wrap --name warehouse-mcp -- python my_mcp_server.py
```

Custom pricing overrides? Point `CTXFLAME_PRICING_FILE=/path/to/prices.json` to hot-add new models without touching code.

### 3. CI/CD Budget Gate & Offline GitHub Pages Export

```bash
# Fail CI if agent exceeds $0.05, 30k tokens, or triggers critical anomalies
ctxflame check --all --max-cost 0.05 --max-tokens 30000 --fail-on critical --format markdown

# Export a single self-contained interactive HTML showcase (deploy straight to GitHub Pages!)
ctxflame export --all --format html -o docs/index.html

# Export a GitHub PR-ready Markdown audit report
ctxflame report -o audit_report.md
```

---

## Testing & Proxy Overhead Benchmark

```bash
# Run full unit + E2E streaming proxy + MCP subprocess + CI gate test suite
PYTHONPATH=src python -m unittest discover -s tests -v

# Run local streaming proxy latency overhead benchmark
python benchmarks/proxy_overhead.py --requests 150
```

Sample benchmark on local loopback (Windows, Python 3.14, 150 sequential requests):

| Metric | Direct Upstream | Via `ctxflame` Proxy | Overhead |
|---|---:|---:|---:|
| p50 latency | ~1.5–2.2 ms | ~7–8 ms | ~5.5–6 ms |
| p95 latency | ~2.4–3.0 ms | ~11–14 ms | ~8.5–11 ms |

*(Compared to typical LLM TTFT of 300–1,500 ms, local proxy overhead is < 1%.)*

---

## License

MIT © 2026 ctxflame contributors
