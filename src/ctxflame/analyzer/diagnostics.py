"""Automated Agent anomaly & inefficiency linter (6 diagnostic rules)."""

from __future__ import annotations

import json
from difflib import SequenceMatcher
from typing import Any

from ctxflame.models import DiagnosticFinding
from ctxflame.pricing import estimate_tokens_cost_usd, lookup_price


def _arg_similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a[:600], b[:600]).ratio()


def run_session_diagnostics(turns: list[dict[str, Any]]) -> list[DiagnosticFinding]:
    """Run all 6 diagnostic rules over a chronologically ordered list of session turns."""
    if not turns:
        return []

    findings: list[DiagnosticFinding] = []
    findings.extend(_detect_context_bloat(turns))
    findings.extend(_detect_cache_bust(turns))
    findings.extend(_detect_tool_loops(turns))
    findings.extend(_detect_schema_overhead(turns))
    findings.extend(_detect_retry_storm(turns))
    findings.extend(_detect_reasoning_overkill(turns))

    severity_rank = {"critical": 0, "warning": 1, "info": 2}
    findings.sort(key=lambda f: (severity_rank.get(f.severity, 9), -f.wasted_tokens))
    return findings


def _detect_context_bloat(turns: list[dict[str, Any]]) -> list[DiagnosticFinding]:
    """Rule 1: CONTEXT_BLOAT — identify oversized tool outputs taxed across turns."""
    findings: list[DiagnosticFinding] = []
    tracked: dict[str, dict[str, Any]] = {}

    for turn in turns:
        t_idx = int(turn.get("turn_index") or 1)
        req_id = str(turn.get("id") or "")
        model = str(turn.get("model") or "unknown")
        turn_in = int(turn.get("input_tokens") or 0)
        for seg in turn.get("segments") or []:
            if seg.get("category") != "tool_result":
                continue
            tok = int(seg.get("calibrated_tokens") or seg.get("estimated_tokens") or 0)
            chash = str(seg.get("content_hash") or seg.get("label") or "")
            rec = tracked.get(chash)
            if rec is None:
                rec = {
                    "label": str(seg.get("label") or "tool_result"),
                    "tool_name": str(seg.get("tool_name") or "unknown_tool"),
                    "self_tokens": tok,
                    "cumulative_tokens": 0,
                    "retransmits": 0,
                    "first_turn": t_idx,
                    "first_request_id": req_id,
                    "max_turn_share": 0.0,
                    "model": model,
                }
                tracked[chash] = rec
            rec["cumulative_tokens"] += tok
            rec["retransmits"] += 1
            if turn_in > 0:
                rec["max_turn_share"] = max(rec["max_turn_share"], tok / turn_in)

    target_cap = 800
    for rec in tracked.values():
        is_huge_single = rec["self_tokens"] >= 3500 or (
            rec["self_tokens"] >= 1500 and rec["max_turn_share"] >= 0.35
        )
        is_huge_cumulative = rec["cumulative_tokens"] >= 10000 and rec["retransmits"] >= 2
        if not (is_huge_single or is_huge_cumulative):
            continue

        saved_per_turn = max(0, rec["self_tokens"] - target_cap)
        wasted = saved_per_turn * rec["retransmits"]
        savings_usd = estimate_tokens_cost_usd(rec["model"], wasted)
        severity = "critical" if (rec["cumulative_tokens"] >= 20000 or rec["max_turn_share"] >= 0.5) else "warning"

        findings.append(
            DiagnosticFinding(
                rule_id="CONTEXT_BLOAT",
                severity=severity,
                title=f"Context Bloat: `{rec['tool_name']}` ({rec['cumulative_tokens']:,} cumulative tokens)",
                summary=(
                    f"Tool output `{rec['label']}` injected {rec['self_tokens']:,} tokens on turn "
                    f"#{rec['first_turn']} ({rec['max_turn_share'] * 100:.1f}% of turn context) and was "
                    f"retransmitted {rec['retransmits']}x across the session."
                ),
                recommendation=(
                    f"Truncate or summarize `{rec['tool_name']}` output to ~{target_cap} tokens (or paginate / "
                    f"write large payloads to a temp file and return a summary). Use Single-Step Replay to verify."
                ),
                turn_index=rec["first_turn"],
                request_id=rec["first_request_id"],
                wasted_tokens=wasted,
                estimated_savings_usd=savings_usd,
                metadata={
                    "tool_name": rec["tool_name"],
                    "self_tokens": rec["self_tokens"],
                    "retransmits": rec["retransmits"],
                    "cumulative_tokens": rec["cumulative_tokens"],
                },
            )
        )
    return findings


def _detect_cache_bust(turns: list[dict[str, Any]]) -> list[DiagnosticFinding]:
    """Rule 2: CACHE_BUST — detect mid-session system prompt or tool schema mutations."""
    findings: list[DiagnosticFinding] = []
    if len(turns) < 2:
        return findings

    for prev, curr in zip(turns, turns[1:], strict=False):
        prev_sys = str(prev.get("system_hash") or "")
        curr_sys = str(curr.get("system_hash") or "")
        prev_tools = str(prev.get("tools_hash") or "")
        curr_tools = str(curr.get("tools_hash") or "")

        mutated_parts: list[str] = []
        if prev_sys and curr_sys and prev_sys != curr_sys:
            mutated_parts.append("system prompt")
        if prev_tools and curr_tools and prev_tools != curr_tools:
            mutated_parts.append("tool definitions")

        if not mutated_parts:
            continue

        curr_in = int(curr.get("input_tokens") or 0)
        curr_cached = int(curr.get("cached_input_tokens") or 0)
        model = str(curr.get("model") or "unknown")
        price = lookup_price(model)
        prev_in = int(prev.get("input_tokens") or 0)
        lost_cached_tokens = max(0, int(prev_in * 0.85) - curr_cached)
        savings_usd = round(
            lost_cached_tokens * max(0.0, price.input_per_m - price.cached_input_per_m) / 1_000_000.0,
            6,
        )

        findings.append(
            DiagnosticFinding(
                rule_id="CACHE_BUST",
                severity="critical" if lost_cached_tokens >= 3000 else "warning",
                title=f"Prompt Cache Busted on Turn #{curr.get('turn_index')} ({' & '.join(mutated_parts)} changed)",
                summary=(
                    f"The {' and '.join(mutated_parts)} mutated between turn #{prev.get('turn_index')} and "
                    f"turn #{curr.get('turn_index')}, invalidating KV prefix cache across ~{prev_in:,} prefix tokens "
                    f"(cached tokens dropped to {curr_cached:,} / {curr_in:,})."
                ),
                recommendation=(
                    "Keep system prompts and tool schemas byte-identical across turns. Move dynamic fields "
                    "(timestamps, request IDs, step counters) into the latest user message instead."
                ),
                turn_index=int(curr.get("turn_index") or 1),
                request_id=str(curr.get("id") or ""),
                wasted_tokens=lost_cached_tokens,
                estimated_savings_usd=savings_usd,
                metadata={
                    "mutated": mutated_parts,
                    "prev_system_hash": prev_sys,
                    "curr_system_hash": curr_sys,
                    "prev_tools_hash": prev_tools,
                    "curr_tools_hash": curr_tools,
                },
            )
        )
    return findings


_PAGINATION_KEYS = frozenset(
    {"start", "end", "offset", "page", "cursor", "line", "start_line", "end_line"}
)


def _is_distinct_pagination_call(prev_args: str, curr_args: str) -> bool:
    """Return True when two JSON tool calls only differ on distinct range/pagination keys."""
    try:
        a = json.loads(prev_args)
        b = json.loads(curr_args)
    except Exception:
        return False
    if not (isinstance(a, dict) and isinstance(b, dict)):
        return False
    if a == b:
        return False
    all_keys = set(a.keys()) | set(b.keys())
    changed_keys = {k for k in all_keys if a.get(k) != b.get(k)}
    if not changed_keys:
        return False
    return changed_keys.issubset(_PAGINATION_KEYS)


def _detect_tool_loops(turns: list[dict[str, Any]]) -> list[DiagnosticFinding]:
    """Rule 3: TOOL_LOOP — detect repeated calls to the same tool with near-identical arguments."""
    findings: list[DiagnosticFinding] = []
    call_sequence: list[dict[str, Any]] = []

    for turn in turns:
        t_idx = int(turn.get("turn_index") or 1)
        req_id = str(turn.get("id") or "")
        model = str(turn.get("model") or "unknown")
        turn_tokens = int(turn.get("input_tokens") or 0) + int(turn.get("output_tokens") or 0)
        for tc in turn.get("tool_calls") or []:
            call_sequence.append(
                {
                    "turn_index": t_idx,
                    "request_id": req_id,
                    "model": model,
                    "turn_tokens": turn_tokens,
                    "name": str(tc.get("name") or "unknown_tool"),
                    "arguments": str(tc.get("arguments") or ""),
                }
            )

    if len(call_sequence) < 3:
        return findings

    streak: list[dict[str, Any]] = [call_sequence[0]]

    def _flush_streak(items: list[dict[str, Any]]) -> None:
        if len(items) < 3:
            return
        wasted = sum(item["turn_tokens"] for item in items[1:])
        model = items[0]["model"]
        findings.append(
            DiagnosticFinding(
                rule_id="TOOL_LOOP",
                severity="critical",
                title=f"Agent Loop Detected: `{items[0]['name']}` called {len(items)}x consecutively",
                summary=(
                    f"The agent invoked `{items[0]['name']}` {len(items)} consecutive times "
                    f"(turns #{items[0]['turn_index']}–#{items[-1]['turn_index']}) with highly similar arguments."
                ),
                recommendation=(
                    "Add a circuit breaker / deduplication guard in your agent loop, return actionable "
                    "error hints from the tool, or cap retries per tool signature to 2 attempts."
                ),
                turn_index=items[0]["turn_index"],
                request_id=items[0]["request_id"],
                wasted_tokens=wasted,
                estimated_savings_usd=estimate_tokens_cost_usd(model, wasted),
                metadata={
                    "tool_name": items[0]["name"],
                    "repetitions": len(items),
                    "start_turn": items[0]["turn_index"],
                    "end_turn": items[-1]["turn_index"],
                },
            )
        )

    for item in call_sequence[1:]:
        prev = streak[-1]
        is_pagination = _is_distinct_pagination_call(prev["arguments"], item["arguments"])
        if (
            item["name"] == prev["name"]
            and not is_pagination
            and _arg_similarity(item["arguments"], prev["arguments"]) >= 0.72
        ):
            streak.append(item)
        else:
            _flush_streak(streak)
            streak = [item]
    _flush_streak(streak)
    return findings


def _detect_schema_overhead(turns: list[dict[str, Any]]) -> list[DiagnosticFinding]:
    """Rule 4: SCHEMA_OVERHEAD — bloated tool definitions or many unused MCP tools."""
    first = turns[0]
    segments = first.get("segments") or []
    schema_segs = [s for s in segments if s.get("category") == "tool_schema"]
    if not schema_segs:
        return []

    first_in = int(first.get("input_tokens") or 0)
    schema_tokens = sum(int(s.get("calibrated_tokens") or s.get("estimated_tokens") or 0) for s in schema_segs)
    declared_tools = {str(s.get("tool_name") or s.get("label")) for s in schema_segs}

    used_tools: set[str] = set()
    for t in turns:
        for tc in t.get("tool_calls") or []:
            used_tools.add(str(tc.get("name") or ""))
        for s in t.get("segments") or []:
            if s.get("category") == "tool_result" and s.get("tool_name"):
                used_tools.add(str(s["tool_name"]))

    unused_tools = sorted(declared_tools - used_tools)
    share = (schema_tokens / first_in) if first_in > 0 else 0.0

    if not ((schema_tokens >= 1500 and share >= 0.35) or (len(declared_tools) >= 8 and len(unused_tools) >= 6)):
        return []

    unused_tokens_per_turn = sum(
        int(s.get("calibrated_tokens") or s.get("estimated_tokens") or 0)
        for s in schema_segs
        if str(s.get("tool_name") or s.get("label")) in unused_tools
    )
    wasted = unused_tokens_per_turn * len(turns)
    model = str(first.get("model") or "unknown")

    return [
        DiagnosticFinding(
            rule_id="SCHEMA_OVERHEAD",
            severity="warning" if share < 0.6 else "critical",
            title=(
                f"Tool Schema Overhead: {len(unused_tools)}/{len(declared_tools)} "
                f"tools unused ({schema_tokens:,} tok/turn)"
            ),
            summary=(
                f"Tool definitions consume {schema_tokens:,} tokens ({share * 100:.1f}% of turn #1 input). "
                f"{len(unused_tools)} of {len(declared_tools)} registered tools were never invoked "
                f"across {len(turns)} turns."
            ),
            recommendation=(
                "Lazy-load or dynamically filter MCP/function tool schemas per task intent instead of "
                "attaching the entire tool catalog on every turn."
            ),
            turn_index=1,
            request_id=str(first.get("id") or ""),
            wasted_tokens=wasted,
            estimated_savings_usd=estimate_tokens_cost_usd(model, wasted),
            metadata={
                "declared_count": len(declared_tools),
                "used_count": len(declared_tools) - len(unused_tools),
                "unused_tools": unused_tools[:15],
                "schema_tokens_per_turn": schema_tokens,
            },
        )
    ]


def _detect_retry_storm(turns: list[dict[str, Any]]) -> list[DiagnosticFinding]:
    """Rule 5: RETRY_STORM — consecutive HTTP 4xx/5xx failures or repeated tool error results."""
    findings: list[DiagnosticFinding] = []
    http_fail_streak = 0
    tool_err_streak = 0
    first_err_turn: dict[str, Any] | None = None

    for turn in turns:
        status = int(turn.get("status_code") or 200)
        if status >= 400:
            http_fail_streak += 1
            if first_err_turn is None:
                first_err_turn = turn
        else:
            if http_fail_streak >= 2 and first_err_turn is not None:
                findings.append(
                    DiagnosticFinding(
                        rule_id="RETRY_STORM",
                        severity="warning",
                        title=f"HTTP Failure Burst: {http_fail_streak} consecutive failed API requests",
                        summary=(
                            f"Detected {http_fail_streak} consecutive upstream HTTP error responses "
                            f"starting at turn #{first_err_turn.get('turn_index')}."
                        ),
                        recommendation="Use exponential backoff with jitter and fail fast on non-retryable 4xx errors.",
                        turn_index=int(first_err_turn.get("turn_index") or 1),
                        request_id=str(first_err_turn.get("id") or ""),
                    )
                )
            http_fail_streak = 0
            first_err_turn = None

        tool_segs = [s for s in (turn.get("segments") or []) if s.get("category") == "tool_result"]
        if tool_segs and tool_segs[-1].get("is_error"):
            tool_err_streak += 1
        else:
            if tool_err_streak >= 3:
                findings.append(
                    DiagnosticFinding(
                        rule_id="RETRY_STORM",
                        severity="warning",
                        title=f"Tool Error Cascade: {tool_err_streak} consecutive failed tool executions",
                        summary=(
                            f"Tool execution returned errors {tool_err_streak} turns in a row, burning "
                            f"context without making forward progress."
                        ),
                        recommendation=(
                            "Inspect failing tool parameters and inject structured "
                            "schema validation before execution."
                        ),
                        turn_index=int(turn.get("turn_index") or 1),
                        request_id=str(turn.get("id") or ""),
                    )
                )
            tool_err_streak = 0

    if http_fail_streak >= 2 and first_err_turn is not None:
        findings.append(
            DiagnosticFinding(
                rule_id="RETRY_STORM",
                severity="warning",
                title=f"HTTP Failure Burst: {http_fail_streak} consecutive failed API requests",
                summary=(
                    f"Detected {http_fail_streak} consecutive upstream HTTP error responses "
                    f"starting at turn #{first_err_turn.get('turn_index')}."
                ),
                recommendation="Use exponential backoff with jitter and fail fast on non-retryable 4xx errors.",
                turn_index=int(first_err_turn.get("turn_index") or 1),
                request_id=str(first_err_turn.get("id") or ""),
            )
        )
    if tool_err_streak >= 3:
        last_turn = turns[-1]
        findings.append(
            DiagnosticFinding(
                rule_id="RETRY_STORM",
                severity="warning",
                title=f"Tool Error Cascade: {tool_err_streak} consecutive failed tool executions",
                summary=(
                    f"Tool execution returned errors {tool_err_streak} turns in a row, burning "
                    f"context without making forward progress."
                ),
                recommendation=(
                    "Inspect failing tool parameters and inject structured "
                    "schema validation before execution."
                ),
                turn_index=int(last_turn.get("turn_index") or 1),
                request_id=str(last_turn.get("id") or ""),
            )
        )

    return findings


def _detect_reasoning_overkill(turns: list[dict[str, Any]]) -> list[DiagnosticFinding]:
    """Rule 6: REASONING_OVERKILL — excessive hidden thinking/reasoning tokens on simple turns."""
    findings: list[DiagnosticFinding] = []
    total_reasoning = sum(int(t.get("reasoning_tokens") or 0) for t in turns)
    total_output = sum(int(t.get("output_tokens") or 0) for t in turns)
    if total_reasoning < 1500 or total_output <= 0:
        return findings

    ratio = total_reasoning / total_output
    if ratio < 0.72:
        return findings

    heaviest = max(turns, key=lambda t: int(t.get("reasoning_tokens") or 0))
    model = str(heaviest.get("model") or "unknown")
    price = lookup_price(model)
    reducible = int(total_reasoning * 0.60)
    savings_usd = round((reducible * price.output_per_m) / 1_000_000.0, 6)

    findings.append(
        DiagnosticFinding(
            rule_id="REASONING_OVERKILL",
            severity="critical" if total_reasoning >= 8000 else "warning",
            title=f"Reasoning Overkill: {total_reasoning:,} thinking tokens ({ratio * 100:.0f}% of output)",
            summary=(
                f"Hidden reasoning/thinking tokens accounted for {total_reasoning:,} of {total_output:,} output tokens "
                f"across {len(turns)} turn(s) (peak {int(heaviest.get('reasoning_tokens') or 0):,} on turn "
                f"#{heaviest.get('turn_index')}), billed at expensive output rates."
            ),
            recommendation=(
                "Lower `reasoning_effort` / `thinking_budget` for routine tool-routing turns, or route simple "
                "extraction/dispatch steps to a fast non-reasoning tier "
                "(e.g. `gpt-6-luna`, `claude-haiku-5-5`, or `gemini-4-hydrogen`)."
            ),
            turn_index=int(heaviest.get("turn_index") or 1),
            request_id=str(heaviest.get("id") or ""),
            wasted_tokens=reducible,
            estimated_savings_usd=savings_usd,
            metadata={
                "total_reasoning_tokens": total_reasoning,
                "total_output_tokens": total_output,
                "reasoning_ratio": round(ratio, 3),
            },
        )
    )
    return findings
