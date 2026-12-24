"""Tests for session linking, cumulative flamegraphs, and all 5 diagnostic rules."""

from __future__ import annotations

import json
import unittest

from ctxflame.demo import seed_demo_traces
from ctxflame.parsers import parse_turn
from ctxflame.storage import TraceStore


class TestAnalyzerAndDiagnostics(unittest.TestCase):
    def test_demo_scenarios_trigger_expected_rules(self) -> None:
        store = TraceStore(":memory:")
        try:
            res = seed_demo_traces(store)
            self.assertEqual(res["sessions_created"], 4)
            self.assertGreaterEqual(res["mcp_calls_created"], 5)

            # Session 3: Gemini 4 Neon Reasoning Overkill
            s_gem = store.get_session_detail("demo_gemini_thinking")
            assert s_gem is not None
            gem_rules = {d["rule_id"] for d in s_gem["diagnostics"]}
            self.assertIn("REASONING_OVERKILL", gem_rules)
            self.assertGreater(s_gem["session"]["total_reasoning_tokens"], 5000)

            # Session 1: OpenAI Context Bloat + Cache Bust
            s1 = store.get_session_detail("demo_openai_bloat")
            assert s1 is not None
            s1_rules = {d["rule_id"] for d in s1["diagnostics"]}
            self.assertIn("CONTEXT_BLOAT", s1_rules)
            self.assertIn("CACHE_BUST", s1_rules)

            # Cumulative flamegraph should show search_codebase retransmitted 5x
            culprit = s1["top_culprits"][0]
            self.assertIn("search_codebase", culprit["name"])
            self.assertEqual(culprit["retransmits"], 5)
            self.assertGreater(culprit["cumulative_tokens"], 40000)

            # Session 2: Anthropic Tool Loop + Schema Overhead + Retry Storm
            s2 = store.get_session_detail("demo_anthropic_loop")
            assert s2 is not None
            s2_rules = {d["rule_id"] for d in s2["diagnostics"]}
            self.assertIn("TOOL_LOOP", s2_rules)
            self.assertIn("SCHEMA_OVERHEAD", s2_rules)
            self.assertIn("RETRY_STORM", s2_rules)

            # Session 3: Healthy Optimized Baseline -> zero false positives!
            s3 = store.get_session_detail("demo_healthy_agent")
            assert s3 is not None
            self.assertEqual(len(s3["diagnostics"]), 0)

            # Markdown report export
            md = store.export_markdown_report("demo_openai_bloat")
            assert md is not None
            self.assertIn("CONTEXT_BLOAT", md)
            self.assertIn("CACHE_BUST", md)
        finally:
            store.close()

    def test_auto_session_clustering_across_system_prompt_mutation(self) -> None:
        """Even when system prompt mutates mid-session (CACHE_BUST), turns stay clustered."""
        store = TraceStore(":memory:")
        try:
            turn1_req = {
                "model": "gpt-6.2-sol",
                "messages": [
                    {"role": "system", "content": "Be helpful. ts=1"},
                    {"role": "user", "content": "Hello"},
                ],
            }
            turn1_resp = {
                "choices": [{"message": {"role": "assistant", "content": "Hi!"}}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 10},
            }
            p1 = parse_turn(
                provider="openai",
                endpoint="/v1/chat/completions",
                status_code=200,
                request_bytes=json.dumps(turn1_req).encode(),
                response_bytes=json.dumps(turn1_resp).encode(),
            )
            r1 = store.record_turn(p1)

            # Turn 2 changes system prompt timestamp, extends conversation messages
            turn2_req = {
                "model": "gpt-6.2-sol",
                "messages": [
                    {"role": "system", "content": "Be helpful. ts=2"},
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi!"},
                    {"role": "user", "content": "How are you?"},
                ],
            }
            turn2_resp = {
                "choices": [{"message": {"role": "assistant", "content": "Great!"}}],
                "usage": {"prompt_tokens": 560, "completion_tokens": 12},
            }
            p2 = parse_turn(
                provider="openai",
                endpoint="/v1/chat/completions",
                status_code=200,
                request_bytes=json.dumps(turn2_req).encode(),
                response_bytes=json.dumps(turn2_resp).encode(),
            )
            r2 = store.record_turn(p2)

            self.assertEqual(r1["session_id"], r2["session_id"])
            self.assertEqual(r2["turn_index"], 2)

            detail = store.get_session_detail(r1["session_id"])
            assert detail is not None
            rules = {d["rule_id"] for d in detail["diagnostics"]}
            self.assertIn("CACHE_BUST", rules)
        finally:
            store.close()

    def test_paginated_file_reads_do_not_false_positive_as_tool_loop(self) -> None:
        """Consecutive read_file calls on distinct line ranges are valid pagination, not a loop."""
        from ctxflame.analyzer.diagnostics import run_session_diagnostics

        turns = [
            {
                "id": f"req_{i}",
                "turn_index": i + 1,
                "model": "deepseek-chat",
                "input_tokens": 1000,
                "output_tokens": 50,
                "segments": [],
                "tool_calls": [
                    {
                        "id": f"c_{i}",
                        "name": "read_file",
                        "arguments": json.dumps(
                            {"path": "src/ctxflame/proxy.py", "start": i * 80 + 1, "end": (i + 1) * 80}
                        ),
                    }
                ],
            }
            for i in range(4)
        ]
        findings = run_session_diagnostics(turns)
        rules = {f.rule_id for f in findings}
        self.assertNotIn("TOOL_LOOP", rules)


if __name__ == "__main__":
    unittest.main()
