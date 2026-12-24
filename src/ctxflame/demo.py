"""Synthetic multi-scenario demo trace generator for local exploration."""

from __future__ import annotations

import json
import time
from typing import Any

from ctxflame.models import McpCallRecord
from ctxflame.parsers import parse_turn
from ctxflame.storage import TraceStore


def _make_openai_tool(name: str, desc: str, props: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": props,
                "required": list(props.keys())[:1],
            },
        },
    }


def _make_anthropic_tool(name: str, desc: str, props: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "description": desc,
        "input_schema": {
            "type": "object",
            "properties": props,
            "required": list(props.keys())[:1],
        },
    }


def _bloated_log_payload() -> str:
    """Generate a synthetic ~18k-character unpaginated tool output."""
    header = "=== search_codebase matched 412 lines across 28 files (untruncated dump) ===\n"
    rows = []
    for i in range(1, 220):
        rows.append(
            f"src/pipeline/worker_{i % 14}.py:{100 + i}: INFO [2026-12-24T12:00:{i % 60:02d}Z] "
            f"dispatching batch_id=job_{i:04d} retry_policy=exponential_backoff "
            f"payload_digest=sha256:{i:016x} queue_depth={i % 19} "
            f"latency_ms={12.4 + (i % 7) * 3.1:.1f}"
        )
    return header + "\n".join(rows)


def seed_demo_traces(store: TraceStore) -> dict[str, Any]:
    """Seed 4 synthetic multi-turn Agent sessions + MCP stdio calls into the store.

    Session 1 (OpenAI gpt-6.2-sol): Codebase Debugging Agent
      - Triggers CONTEXT_BLOAT (massive untruncated `search_codebase` dump resent 5x)
      - Triggers CACHE_BUST (timestamp injected into system prompt on Turn 4)

    Session 2 (Anthropic claude-sonnet-5-6): Research Data SQL Agent
      - Triggers TOOL_LOOP (`run_sql_query` called 4x consecutively with near-identical SQL)
      - Triggers SCHEMA_OVERHEAD (12 registered MCP tools, only 2 ever invoked)
      - Triggers RETRY_STORM (consecutive SQL tool errors)

    Session 3 (Google Gemini gemini-4-neon): Reasoning Overkill Agent
      - Native Gemini generateContent format with 6,600 hidden thinking tokens
      - Triggers REASONING_OVERKILL

    Session 4 (OpenAI gpt-6-luna): Optimized Reference Agent (Healthy Baseline)
      - Compact truncated tool results, high prompt cache hit rate, zero alerts.
    """
    base_ts = time.time() - 480.0
    created_sessions: list[str] = []

    # ------------------------------------------------------------------
    # Session 1: OpenAI Codebase Debugging Agent (CONTEXT_BLOAT + CACHE_BUST)
    # ------------------------------------------------------------------
    s1_tools = [
        _make_openai_tool(
            "search_codebase",
            "Search repository files using ripgrep.",
            {"query": {"type": "string"}},
        ),
        _make_openai_tool(
            "read_file",
            "Read lines from a source file.",
            {"path": {"type": "string"}, "start": {"type": "integer"}},
        ),
        _make_openai_tool(
            "run_tests",
            "Run pytest test suite.",
            {"target": {"type": "string"}},
        ),
        _make_openai_tool(
            "apply_patch",
            "Apply a unified diff patch to workspace.",
            {"diff": {"type": "string"}},
        ),
    ]
    s1_sys_base = (
        "You are a senior distributed systems debugging agent. Inspect the codebase carefully, "
        "locate root causes before proposing patches, and verify fixes with unit tests. "
        "Always summarize evidence with exact file paths and line numbers."
    )
    bloated_dump = _bloated_log_payload()

    s1_messages: list[dict[str, Any]] = [
        {"role": "system", "content": s1_sys_base},
        {
            "role": "user",
            "content": (
                "Investigate why checkout webhook retries cause duplicate invoice charges "
                "in production."
            ),
        },
    ]

    s1_turns_spec = [
        {
            "assistant_msg": {
                "role": "assistant",
                "content": "Let me search the codebase for webhook retry handlers.",
                "tool_calls": [
                    {
                        "id": "call_s1_1",
                        "type": "function",
                        "function": {
                            "name": "search_codebase",
                            "arguments": '{"query":"webhook retry invoice"}',
                        },
                    }
                ],
            },
            "tool_reply": {
                "role": "tool",
                "tool_call_id": "call_s1_1",
                "name": "search_codebase",
                "content": bloated_dump,
            },
            "usage": {
                "prompt_tokens": 920,
                "completion_tokens": 58,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
            "ttft_ms": 340.0,
            "latency_ms": 1120.0,
        },
        {
            "assistant_msg": {
                "role": "assistant",
                "content": "Found references. Inspecting `src/billing/webhook_handler.py`.",
                "tool_calls": [
                    {
                        "id": "call_s1_2",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": '{"path":"src/billing/webhook_handler.py","start":1}',
                        },
                    }
                ],
            },
            "tool_reply": {
                "role": "tool",
                "tool_call_id": "call_s1_2",
                "name": "read_file",
                "content": (
                    "def handle_webhook(event):\n"
                    "    # BUG: missing idempotency key check before charge_customer()\n"
                    "    return billing_service.charge_customer("
                    "event['invoice_id'], event['amount'])\n"
                ),
            },
            "usage": {
                "prompt_tokens": 11480,
                "completion_tokens": 74,
                "prompt_tokens_details": {"cached_tokens": 860},
            },
            "ttft_ms": 485.0,
            "latency_ms": 1540.0,
        },
        {
            "assistant_msg": {
                "role": "assistant",
                "content": "Spotted the missing idempotency guard. Checking existing tests.",
                "tool_calls": [
                    {
                        "id": "call_s1_3",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": '{"path":"tests/test_billing.py","start":1}',
                        },
                    }
                ],
            },
            "tool_reply": {
                "role": "tool",
                "tool_call_id": "call_s1_3",
                "name": "read_file",
                "content": (
                    "def test_handle_webhook_single_delivery():\n"
                    "    assert handle_webhook({'invoice_id':'inv_1','amount':4900}) == 'charged'\n"
                ),
            },
            "usage": {
                "prompt_tokens": 11790,
                "completion_tokens": 68,
                "prompt_tokens_details": {"cached_tokens": 11200},
            },
            "ttft_ms": 290.0,
            "latency_ms": 1080.0,
        },
        {
            "mutate_system": s1_sys_base + "\nCurrent wall clock: 2026-12-24T12:04:19Z (step=4)",
            "assistant_msg": {
                "role": "assistant",
                "content": "Applying idempotency-key deduplication patch to `webhook_handler.py`.",
                "tool_calls": [
                    {
                        "id": "call_s1_4",
                        "type": "function",
                        "function": {
                            "name": "apply_patch",
                            "arguments": (
                                '{"diff":"--- webhook_handler.py\\n+++ webhook_handler.py\\n'
                                '+ if seen(event.id): return skipped"}'
                            ),
                        },
                    }
                ],
            },
            "tool_reply": {
                "role": "tool",
                "tool_call_id": "call_s1_4",
                "name": "apply_patch",
                "content": "Patch applied cleanly to src/billing/webhook_handler.py (1 hunk).",
            },
            "usage": {
                "prompt_tokens": 12090,
                "completion_tokens": 96,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
            "ttft_ms": 940.0,
            "latency_ms": 2190.0,
        },
        {
            "assistant_msg": {
                "role": "assistant",
                "content": "Running the billing test suite to verify idempotency.",
                "tool_calls": [
                    {
                        "id": "call_s1_5",
                        "type": "function",
                        "function": {
                            "name": "run_tests",
                            "arguments": '{"target":"tests/test_billing.py"}',
                        },
                    }
                ],
            },
            "tool_reply": {
                "role": "tool",
                "tool_call_id": "call_s1_5",
                "name": "run_tests",
                "content": "===== 14 passed in 0.82s =====",
            },
            "usage": {
                "prompt_tokens": 12360,
                "completion_tokens": 55,
                "prompt_tokens_details": {"cached_tokens": 11650},
            },
            "ttft_ms": 310.0,
            "latency_ms": 980.0,
        },
        {
            "assistant_msg": {
                "role": "assistant",
                "content": (
                    "Root cause fixed: `src/billing/webhook_handler.py` lacked an idempotency check "
                    "before calling `charge_customer()`. Added event-ID deduplication; 14 tests pass."
                ),
            },
            "tool_reply": None,
            "usage": {
                "prompt_tokens": 12540,
                "completion_tokens": 142,
                "prompt_tokens_details": {"cached_tokens": 12010},
            },
            "ttft_ms": 325.0,
            "latency_ms": 1410.0,
        },
    ]

    s1_id = "demo_openai_bloat"
    for idx, spec in enumerate(s1_turns_spec):
        if "mutate_system" in spec:
            s1_messages[0] = {"role": "system", "content": spec["mutate_system"]}

        req_payload = {
            "model": "gpt-6.2-sol",
            "stream": True,
            "messages": list(s1_messages),
            "tools": s1_tools,
        }
        finish = "tool_calls" if spec["tool_reply"] else "stop"
        resp_payload = {
            "id": f"chatcmpl_demo_{idx}",
            "object": "chat.completion",
            "model": "gpt-6.2-sol",
            "choices": [{"index": 0, "message": spec["assistant_msg"], "finish_reason": finish}],
            "usage": spec["usage"],
        }
        parsed = parse_turn(
            provider="openai",
            endpoint="/v1/chat/completions",
            status_code=200,
            request_bytes=json.dumps(req_payload).encode("utf-8"),
            response_bytes=json.dumps(resp_payload).encode("utf-8"),
            response_content_type="application/json",
        )
        res = store.record_turn(
            parsed,
            ttft_ms=spec["ttft_ms"],
            latency_ms=spec["latency_ms"],
            explicit_session_id=s1_id,
            session_title="Investigate duplicate webhook invoice charges (Context Bloat + Cache Bust)",
            timestamp=base_ts + idx * 12.0,
        )
        if idx == 0:
            created_sessions.append(res["session_id"])

        s1_messages.append(spec["assistant_msg"])
        if spec["tool_reply"]:
            s1_messages.append(spec["tool_reply"])

    # ------------------------------------------------------------------
    # Session 2: Anthropic SQL/Research Agent (TOOL_LOOP + SCHEMA_OVERHEAD + RETRY_STORM)
    # ------------------------------------------------------------------
    pad = (
        " Supports complex filtering, pagination cursors, strict schema validation, "
        "audit logging, RBAC policy tags, timeout controls, and structured JSON output formatting. "
        "Always specify explicit column projections and avoid full table scans in production."
    )
    tool_specs = [
        (
            "run_sql_query",
            "Execute a read-only SQL query against the analytics warehouse.",
            {"sql": {"type": "string"}, "limit": {"type": "integer"}},
        ),
        ("list_tables", "List available tables and schemas.", {"schema": {"type": "string"}}),
        ("describe_table", "Inspect column types and constraints.", {"table": {"type": "string"}}),
        ("export_csv", "Export query results to CSV.", {"path": {"type": "string"}}),
        ("plot_timeseries", "Render publication-ready timeseries chart.", {"series": {"type": "string"}}),
        ("fetch_pubmed", "Search PubMed clinical literature.", {"query": {"type": "string"}}),
        ("fetch_chembl", "Query ChEMBL bioactivity records.", {"target": {"type": "string"}}),
        ("fetch_uniprot", "Retrieve UniProt protein annotations.", {"accession": {"type": "string"}}),
        (
            "send_slack_alert",
            "Post summary to Slack channel.",
            {"channel": {"type": "string"}, "text": {"type": "string"}},
        ),
        ("create_jira_ticket", "Create an engineering issue in Jira.", {"summary": {"type": "string"}}),
        ("upload_s3_artifact", "Upload analysis artifact to S3 bucket.", {"key": {"type": "string"}}),
        ("run_python_sandbox", "Execute Python analysis script in sandbox.", {"code": {"type": "string"}}),
    ]
    s2_tools = [_make_anthropic_tool(n, d + pad, p) for n, d, p in tool_specs]

    s2_sys = "You are a biomedical data analyst agent. Query the clinical trials warehouse accurately."
    s2_messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": (
                "Calculate Q4 patient enrollment conversion rate by trial phase "
                "from clinical_trials_v2."
            ),
        }
    ]

    loop_queries = [
        "SELECT phase, COUNT(*) FROM clinical_trials_v2 WHERE quarter = '2026-Q4' GROUP BY phase",
        "SELECT phase, COUNT(*) FROM clinical_trials_v2 WHERE quarter = '2026-Q4' GROUP BY phase LIMIT 100",
        "SELECT phase, COUNT(id) FROM clinical_trials_v2 WHERE quarter = '2026-Q4' GROUP BY phase LIMIT 100",
        "SELECT phase, COUNT(id) FROM clinical_trials_v2 WHERE quarter = '2026-Q4' GROUP BY phase LIMIT 50",
    ]
    s2_id = "demo_anthropic_loop"
    for idx, sql in enumerate(loop_queries):
        tool_use_id = f"toolu_loop_{idx + 1}"
        req_payload = {
            "model": "claude-sonnet-5-6",
            "max_tokens": 1024,
            "system": s2_sys,
            "tools": s2_tools,
            "messages": list(s2_messages),
        }
        resp_payload = {
            "id": f"msg_demo_{idx}",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5-6",
            "content": [
                {
                    "type": "text",
                    "text": f"Attempt #{idx + 1}: querying `clinical_trials_v2` for Q4 enrollment.",
                },
                {
                    "type": "tool_use",
                    "id": tool_use_id,
                    "name": "run_sql_query",
                    "input": {"sql": sql, "limit": 100},
                },
            ],
            "usage": {
                "input_tokens": 520 + idx * 140,
                "cache_read_input_tokens": 1850 if idx > 0 else 0,
                "cache_creation_input_tokens": 1850 if idx == 0 else 0,
                "output_tokens": 118,
            },
        }
        parsed = parse_turn(
            provider="anthropic",
            endpoint="/v1/messages",
            status_code=200,
            request_bytes=json.dumps(req_payload).encode("utf-8"),
            response_bytes=json.dumps(resp_payload).encode("utf-8"),
            response_content_type="application/json",
        )
        res = store.record_turn(
            parsed,
            ttft_ms=420.0 + idx * 35.0,
            latency_ms=1380.0 + idx * 90.0,
            explicit_session_id=s2_id,
            session_title="Clinical trials Q4 enrollment query (Tool Loop + 10 Unused MCP Tools)",
            timestamp=base_ts + 120.0 + idx * 10.0,
        )
        if idx == 0:
            created_sessions.append(res["session_id"])

        s2_messages.append({"role": "assistant", "content": resp_payload["content"]})
        s2_messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "is_error": True,
                        "content": (
                            'OperationalError: column "quarter" does not exist in table '
                            "clinical_trials_v2. Hint: use `describe_table` to inspect schema."
                        ),
                    }
                ],
            }
        )

    # ------------------------------------------------------------------
    # Session 3: Gemini 4 Neon Native API (REASONING_OVERKILL)
    # ------------------------------------------------------------------
    s3_id = "demo_gemini_thinking"
    gem_sys = {"parts": [{"text": "Classify incoming customer support tickets into JSON labels."}]}
    gem_turns = [
        (
            {
                "systemInstruction": gem_sys,
                "contents": [
                    {"role": "user", "parts": [{"text": "Ticket #8841: Resend my November PDF invoice."}]}
                ],
            },
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [{"text": '{"category":"billing_invoice","priority":"low"}'}],
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 410,
                    "candidatesTokenCount": 22,
                    "thoughtsTokenCount": 3180,
                    "totalTokenCount": 3612,
                },
            },
        ),
        (
            {
                "systemInstruction": gem_sys,
                "contents": [
                    {"role": "user", "parts": [{"text": "Ticket #8841: Resend my November PDF invoice."}]},
                    {"role": "model", "parts": [{"text": '{"category":"billing_invoice","priority":"low"}'}]},
                    {"role": "user", "parts": [{"text": "Ticket #8842: Update my SSO SAML certificate?"}]},
                ],
            },
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [{"text": '{"category":"security_sso","priority":"medium"}'}],
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 520,
                    "cachedContentTokenCount": 390,
                    "candidatesTokenCount": 24,
                    "thoughtsTokenCount": 3420,
                    "totalTokenCount": 3964,
                },
            },
        ),
    ]
    for idx, (g_req, g_resp) in enumerate(gem_turns):
        parsed = parse_turn(
            provider="gemini",
            endpoint="/v1beta/models/gemini-4-neon:generateContent",
            status_code=200,
            request_bytes=json.dumps(g_req).encode("utf-8"),
            response_bytes=json.dumps(g_resp).encode("utf-8"),
            response_content_type="application/json",
        )
        res = store.record_turn(
            parsed,
            ttft_ms=1840.0,
            latency_ms=3920.0,
            explicit_session_id=s3_id,
            session_title="Support ticket JSON triage (Gemini 4 Neon · Reasoning Overkill)",
            timestamp=base_ts + 220.0 + idx * 14.0,
        )
        if idx == 0:
            created_sessions.append(res["session_id"])

    # ------------------------------------------------------------------
    # Session 4: Healthy Optimized Agent Baseline (Zero Alerts, High Cache)
    # ------------------------------------------------------------------
    s4_tools = [
        _make_openai_tool(
            "search_docs",
            "Search indexed docs with top-k summary.",
            {"query": {"type": "string"}, "top_k": {"type": "integer"}},
        ),
        _make_openai_tool(
            "get_metric",
            "Fetch compact metric summary.",
            {"name": {"type": "string"}},
        ),
    ]
    s4_sys = "You are a concise SRE assistant. Keep tool queries narrow and report p95/p99 clearly."
    s4_msgs: list[dict[str, Any]] = [
        {"role": "system", "content": s4_sys},
        {"role": "user", "content": "Check current API gateway p99 latency and error budget burn rate."},
    ]
    s4_steps = [
        (
            {
                "role": "assistant",
                "content": "Fetching gateway latency metrics.",
                "tool_calls": [
                    {
                        "id": "call_ok_1",
                        "type": "function",
                        "function": {
                            "name": "get_metric",
                            "arguments": '{"name":"api_gateway_p99_ms"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_ok_1",
                "name": "get_metric",
                "content": '{"metric":"api_gateway_p99_ms","p50":18.2,"p95":44.1,"p99":71.5}',
            },
            {
                "prompt_tokens": 380,
                "completion_tokens": 42,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
        ),
        (
            {
                "role": "assistant",
                "content": "Now checking the 30-day SLO error budget burn rate.",
                "tool_calls": [
                    {
                        "id": "call_ok_2",
                        "type": "function",
                        "function": {
                            "name": "search_docs",
                            "arguments": '{"query":"api_gateway SLO threshold","top_k":2}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_ok_2",
                "name": "search_docs",
                "content": "SLO: p99 < 150ms (99.95% availability). Burn rate: 0.4x (nominal).",
            },
            {
                "prompt_tokens": 510,
                "completion_tokens": 46,
                "prompt_tokens_details": {"cached_tokens": 370},
            },
        ),
        (
            {
                "role": "assistant",
                "content": (
                    "API Gateway is healthy: p99 latency is 71.5ms (below the 150ms SLO) "
                    "and error budget burn rate is 0.4x (nominal)."
                ),
            },
            None,
            {
                "prompt_tokens": 620,
                "completion_tokens": 64,
                "prompt_tokens_details": {"cached_tokens": 500},
            },
        ),
    ]
    s4_id = "demo_healthy_agent"
    for idx, (amsg, treply, usage) in enumerate(s4_steps):
        req_payload = {
            "model": "gpt-6-luna",
            "stream": True,
            "messages": list(s4_msgs),
            "tools": s4_tools,
        }
        resp_payload = {
            "id": f"chatcmpl_ok_{idx}",
            "model": "gpt-6-luna",
            "choices": [
                {
                    "index": 0,
                    "message": amsg,
                    "finish_reason": "tool_calls" if treply else "stop",
                }
            ],
            "usage": usage,
        }
        parsed = parse_turn(
            provider="openai",
            endpoint="/v1/chat/completions",
            status_code=200,
            request_bytes=json.dumps(req_payload).encode("utf-8"),
            response_bytes=json.dumps(resp_payload).encode("utf-8"),
            response_content_type="application/json",
        )
        res = store.record_turn(
            parsed,
            ttft_ms=145.0,
            latency_ms=420.0,
            explicit_session_id=s4_id,
            session_title="API Gateway SLO & latency check (Optimized Healthy Baseline)",
            timestamp=base_ts + 320.0 + idx * 8.0,
        )
        if idx == 0:
            created_sessions.append(res["session_id"])
        s4_msgs.append(amsg)
        if treply:
            s4_msgs.append(treply)

    # ------------------------------------------------------------------
    # Synthetic MCP stdio calls
    # ------------------------------------------------------------------
    demo_mcp_records = [
        McpCallRecord(
            "code-mcp", "tools/list", "tools/list", "1", "{}", "4 tools registered", 1840, 480, 11.4, False
        ),
        McpCallRecord(
            "code-mcp",
            "tools/call",
            "search_codebase",
            "2",
            '{"query":"webhook retry invoice"}',
            "=== search_codebase matched 412 lines across 28 files ===",
            len(bloated_dump),
            11092,
            418.6,
            False,
        ),
        McpCallRecord(
            "code-mcp",
            "tools/call",
            "read_file",
            "3",
            '{"path":"src/billing/webhook_handler.py"}',
            "def handle_webhook(event): ...",
            192,
            48,
            6.2,
            False,
        ),
        McpCallRecord(
            "code-mcp",
            "tools/call",
            "run_tests",
            "4",
            '{"target":"tests/test_billing.py"}',
            "===== 14 passed in 0.82s =====",
            30,
            12,
            842.0,
            False,
        ),
        McpCallRecord(
            "warehouse-mcp",
            "tools/call",
            "run_sql_query",
            "5",
            '{"sql":"SELECT phase, COUNT(*) FROM clinical_trials_v2 ..."}',
            'OperationalError: column "quarter" does not exist',
            124,
            34,
            215.3,
            True,
            'column "quarter" does not exist',
        ),
        McpCallRecord(
            "warehouse-mcp",
            "tools/call",
            "run_sql_query",
            "6",
            '{"sql":"SELECT phase, COUNT(id) FROM clinical_trials_v2 ..."}',
            'OperationalError: column "quarter" does not exist',
            124,
            34,
            198.7,
            True,
            'column "quarter" does not exist',
        ),
        McpCallRecord(
            "sre-mcp",
            "tools/call",
            "get_metric",
            "7",
            '{"name":"api_gateway_p99_ms"}',
            '{"p50":18.2,"p95":44.1,"p99":71.5}',
            82,
            26,
            18.5,
            False,
        ),
    ]
    for idx, rec in enumerate(demo_mcp_records):
        store.record_mcp_call(rec, timestamp=base_ts + 40.0 + idx * 35.0)

    return {
        "seeded": True,
        "sessions_created": len(created_sessions),
        "session_ids": created_sessions,
        "mcp_calls_created": len(demo_mcp_records),
        "overview": store.get_overview_stats(),
    }
