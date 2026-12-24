"""Tests for Single-Step Replay & Diff engine."""

from __future__ import annotations

import unittest

from ctxflame.demo import seed_demo_traces
from ctxflame.replay import execute_replay
from ctxflame.storage import TraceStore


class TestReplayEngine(unittest.TestCase):
    def test_truncate_bloated_tool_result_saves_tokens_and_cost(self) -> None:
        store = TraceStore(":memory:")
        try:
            seed_demo_traces(store)
            sess = store.get_session_detail("demo_openai_bloat")
            assert sess is not None
            # Turn 2 is where the huge search_codebase dump enters context
            turn2_id = sess["turns"][1]["id"]
            turn2 = store.get_request_detail(turn2_id)
            assert turn2 is not None

            result = execute_replay(
                original_turn=turn2,
                remaining_turns_in_session=5,
                model_override="gpt-6-luna",
                truncate_tool_results_chars=800,
                mode="simulate",
            )
            self.assertEqual(result["mode"], "simulate")
            self.assertLess(result["after"]["input_tokens"], result["before"]["input_tokens"])
            self.assertGreater(result["delta"]["token_reduction_pct"], 50.0)
            self.assertGreater(result["delta"]["cost_reduction_pct"], 90.0)
            self.assertGreater(result["delta"]["projected_session_tokens_saved"], 25000)
            self.assertIn("--- original_request", result["request_diff"])
            self.assertIn("+++ replayed_request", result["request_diff"])
        finally:
            store.close()

    def test_prune_unused_tool_schemas(self) -> None:
        store = TraceStore(":memory:")
        try:
            seed_demo_traces(store)
            sess = store.get_session_detail("demo_anthropic_loop")
            assert sess is not None
            turn1 = store.get_request_detail(sess["turns"][0]["id"])
            assert turn1 is not None

            result = execute_replay(
                original_turn=turn1,
                remaining_turns_in_session=4,
                prune_unused_tools=True,
                used_tool_names=["run_sql_query"],
                mode="simulate",
            )
            self.assertLess(result["after"]["input_tokens"], result["before"]["input_tokens"])
            self.assertTrue(any("Pruned tool schemas" in c for c in result["changes"]))
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
