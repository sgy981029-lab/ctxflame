"""Comprehensive tests for ctxflame v0.2 features:
- OpenAI Responses API (/v1/responses) + reasoning tokens
- Google Gemini native API (:generateContent & :streamGenerateContent) + thoughtsTokenCount
- MCP stdio transparent subprocess wrapper (newline JSON-RPC + Content-Length framing)
- CI/CD cost & anomaly gate (`ctxflame check`)
- Standalone offline HTML exporter & Session A/B comparison
- Colorized Live Tail log formatter
"""

from __future__ import annotations

import asyncio
import io
import json
import sys
import unittest

from ctxflame.check import GateConfig, evaluate_sessions_gate, format_gate_result
from ctxflame.cli import build_parser
from ctxflame.demo import seed_demo_traces
from ctxflame.exporter import export_standalone_html
from ctxflame.mcp_wrapper import run_mcp_subprocess_bridge
from ctxflame.parsers import detect_provider, parse_turn
from ctxflame.proxy import format_live_tail_line
from ctxflame.storage import TraceStore


class TestV2Protocols(unittest.TestCase):
    def test_openai_responses_api_sse_and_reasoning_tokens(self) -> None:
        req = {
            "model": "gpt-6.3-astra",
            "stream": True,
            "instructions": "You are a precise code auditor.",
            "tools": [{"type": "function", "name": "lookup_cve", "parameters": {"type": "object"}}],
            "input": [
                {"role": "user", "content": "Check CVE-2026-0001"},
                {
                    "type": "function_call",
                    "call_id": "fc_1",
                    "name": "lookup_cve",
                    "arguments": '{"id":"CVE-2026-0001"}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "fc_1",
                    "output": '{"severity":"high","fixed":"1.4.2"}',
                },
            ],
        }
        sse = (
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","delta":"Upgrade to "}\n\n'
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","delta":"1.4.2."}\n\n'
            "event: response.completed\n"
            'data: {"type":"response.completed","response":{"usage":{"input_tokens":610,'
            '"output_tokens":2400,"input_tokens_details":{"cached_tokens":400},'
            '"output_tokens_details":{"reasoning_tokens":2100}}}}\n\n'
        )
        parsed = parse_turn(
            provider="openai",
            endpoint="/v1/responses",
            status_code=200,
            request_bytes=json.dumps(req).encode("utf-8"),
            response_bytes=sse.encode("utf-8"),
            response_content_type="text/event-stream",
        )
        self.assertEqual(parsed.assistant_text, "Upgrade to 1.4.2.")
        self.assertEqual(parsed.usage.input_tokens, 610)
        self.assertEqual(parsed.usage.cached_input_tokens, 400)
        self.assertEqual(parsed.usage.reasoning_tokens, 2100)
        tool_segs = [s for s in parsed.segments if s.category == "tool_result"]
        self.assertEqual(len(tool_segs), 1)
        self.assertEqual(tool_segs[0].tool_name, "lookup_cve")

    def test_gemini_native_api_and_thoughts_tokens(self) -> None:
        self.assertEqual(
            detect_provider("/v1beta/models/gemini-4-neon:generateContent", {}, {}),
            "gemini",
        )
        req = {
            "systemInstruction": {"parts": [{"text": "Answer in one word."}]},
            "tools": [{"functionDeclarations": [{"name": "get_weather", "description": "Fetch weather"}]}],
            "contents": [
                {"role": "user", "parts": [{"text": "Weather in Tokyo?"}]},
                {"role": "model", "parts": [{"functionCall": {"name": "get_weather", "args": {"city": "Tokyo"}}}]},
                {"role": "user", "parts": [{"functionResponse": {"name": "get_weather", "response": {"temp_c": 14}}}]},
            ],
        }
        resp = {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {"text": "Let me think carefully about Tokyo...", "thought": True},
                            {"text": "Cool (14°C)."},
                        ],
                    }
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 320,
                "cachedContentTokenCount": 180,
                "candidatesTokenCount": 12,
                "thoughtsTokenCount": 2200,
                "totalTokenCount": 2532,
            },
        }
        parsed = parse_turn(
            provider="gemini",
            endpoint="/v1beta/models/gemini-4-neon:generateContent",
            status_code=200,
            request_bytes=json.dumps(req).encode("utf-8"),
            response_bytes=json.dumps(resp).encode("utf-8"),
            response_content_type="application/json",
        )
        self.assertEqual(parsed.provider, "gemini")
        self.assertEqual(parsed.model, "gemini-4-neon")
        self.assertEqual(parsed.assistant_text, "Cool (14°C).")
        self.assertEqual(parsed.usage.input_tokens, 320)
        self.assertEqual(parsed.usage.cached_input_tokens, 180)
        self.assertEqual(parsed.usage.reasoning_tokens, 2200)
        self.assertEqual(parsed.usage.output_tokens, 2212)


class TestMcpStdioWrapper(unittest.IsolatedAsyncioTestCase):
    async def test_transparent_stdio_mcp_interception(self) -> None:
        # Inline tiny mock MCP server speaking newline-delimited JSON-RPC 2.0
        mock_server_code = (
            "import json, sys\n"
            "for line in sys.stdin:\n"
            "    line = line.strip()\n"
            "    if not line: continue\n"
            "    req = json.loads(line)\n"
            "    rid = req.get('id')\n"
            "    method = req.get('method')\n"
            "    if method == 'tools/list':\n"
            "        resp = {'jsonrpc':'2.0','id':rid,'result':{'tools':[{'name':'ping'}]}}\n"
            "    elif method == 'tools/call' and req['params']['name'] == 'fail_tool':\n"
            "        resp = {'jsonrpc':'2.0','id':rid,'result':{'isError':True,"
            "'content':[{'type':'text','text':'boom'}]}}\n"
            "    else:\n"
            "        resp = {'jsonrpc':'2.0','id':rid,'result':{'content':[{'type':'text','text':'pong ' * 30}]}}\n"
            "    sys.stdout.write(json.dumps(resp) + '\\n')\n"
            "    sys.stdout.flush()\n"
        )

        store = TraceStore(":memory:")
        try:
            reader = asyncio.StreamReader()
            msgs = [
                {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "ping", "arguments": {"n": 30}}},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "fail_tool", "arguments": {}}},
            ]
            for m in msgs:
                reader.feed_data((json.dumps(m) + "\n").encode("utf-8"))
            reader.feed_eof()

            captured_stdout = io.BytesIO()

            class _OutWrapper:
                def __init__(self, buf: io.BytesIO) -> None:
                    self.buffer = buf

            rc = await run_mcp_subprocess_bridge(
                command=[sys.executable, "-c", mock_server_code],
                server_name="test-mcp",
                store=store,
                client_input=reader,
                client_output=_OutWrapper(captured_stdout),
                notify_url=None,
            )
            self.assertEqual(rc, 0)

            # Verify transparent passthrough to client stdout
            out_lines = [json.loads(x) for x in captured_stdout.getvalue().decode("utf-8").splitlines() if x.strip()]
            self.assertEqual(len(out_lines), 3)
            self.assertEqual(out_lines[1]["id"], 2)

            # Verify telemetry recorded in SQLite
            summary = store.get_mcp_summary()
            self.assertEqual(summary["total_calls"], 3)
            self.assertEqual(summary["total_errors"], 1)
            tool_names = {t["tool_name"] for t in summary["by_tool"]}
            self.assertIn("ping", tool_names)
            self.assertIn("fail_tool", tool_names)
        finally:
            store.close()


class TestCiGateExportCompareAndLiveTail(unittest.TestCase):
    def test_ci_gate_pass_and_fail(self) -> None:
        store = TraceStore(":memory:")
        try:
            seed_demo_traces(store)

            # Healthy baseline should pass strict CI gate
            ok_res = evaluate_sessions_gate(
                store,
                session_ids=["demo_healthy_agent"],
                config=GateConfig(max_cost_usd=0.01, max_tokens=5000, min_cache_hit_pct=40.0, fail_on="warning"),
            )
            self.assertTrue(ok_res.passed)
            self.assertIn("PASS", format_gate_result(ok_res, "text"))

            # Bloated session should fail on cost, tokens, and critical diagnostics
            fail_res = evaluate_sessions_gate(
                store,
                session_ids=["demo_openai_bloat"],
                config=GateConfig(max_cost_usd=0.02, max_tokens=20000, fail_on="critical"),
            )
            self.assertFalse(fail_res.passed)
            checks = {v.check for v in fail_res.violations}
            self.assertIn("MAX_COST", checks)
            self.assertIn("MAX_TOKENS", checks)
            self.assertIn("DIAG:CONTEXT_BLOAT", checks)
            md = format_gate_result(fail_res, "markdown")
            self.assertIn("FAILED", md)
        finally:
            store.close()

    def test_standalone_html_export_and_session_compare(self) -> None:
        store = TraceStore(":memory:")
        try:
            seed_demo_traces(store)

            # Session A vs B comparison
            cmp_res = store.compare_sessions("demo_openai_bloat", "demo_healthy_agent")
            assert cmp_res is not None
            self.assertLess(cmp_res["delta"]["total_tokens"], 0)
            self.assertLess(cmp_res["delta"]["cost_usd"], 0)
            self.assertEqual(cmp_res["session_b"]["alert_count"], 0)

            # Standalone offline HTML export
            html = export_standalone_html(store, include_all_sessions=True)
            self.assertIn("window.__CTXFLAME_STATIC_BUNDLE__", html)
            self.assertIn("demo_openai_bloat", html)
            self.assertIn("demo_gemini_thinking", html)
            self.assertIn("warehouse-mcp", html)

            # Live Tail line formatting
            line = format_live_tail_line(
                {
                    "provider": "gemini",
                    "model": "gemini-4-neon",
                    "session_id": "demo_gemini_thinking",
                    "turn_index": 2,
                    "input_tokens": 520,
                    "output_tokens": 3444,
                    "cached_input_tokens": 390,
                    "reasoning_tokens": 3420,
                    "ttft_ms": 1840.0,
                    "cost_usd": 0.0512,
                    "alert_rules": ["REASONING_OVERKILL"],
                    "critical_rules": [],
                },
                color=False,
            )
            self.assertIn("GEMINI", line)
            self.assertIn("think:3,420", line)
            self.assertIn("REASONING_OVERKILL", line)

            # CLI parser smoke check (catches malformed argparse help strings)
            parser = build_parser()
            args = parser.parse_args(["check", "--all", "--max-cost", "0.05", "--fail-on", "critical"])
            self.assertEqual(args.command, "check")
            self.assertTrue(args.all)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
