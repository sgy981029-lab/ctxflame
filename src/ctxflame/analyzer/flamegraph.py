"""Turn-level and session-level cumulative context flamegraph builders."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from ctxflame.pricing import estimate_tokens_cost_usd

CATEGORY_LABELS: dict[str, str] = {
    "system": "System Prompt",
    "tool_schema": "Tool Definitions (Schemas)",
    "tool_result": "Tool Results",
    "user": "User Messages",
    "assistant": "Assistant Turns & Tool Calls",
    "other": "Other Context",
}

CATEGORY_ORDER = ["system", "tool_schema", "tool_result", "assistant", "user", "other"]


def build_turn_flamegraph(turn_record: dict[str, Any]) -> dict[str, Any]:
    """Build a 3-level icicle/flamegraph tree for a single LLM request."""
    segments: list[dict[str, Any]] = turn_record.get("segments") or []
    model = str(turn_record.get("model") or "unknown")
    total_input = int(turn_record.get("input_tokens") or 0)
    if total_input <= 0:
        total_input = sum(int(s.get("calibrated_tokens") or s.get("estimated_tokens") or 0) for s in segments)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for seg in segments:
        cat = str(seg.get("category") or "other")
        grouped[cat].append(seg)

    children: list[dict[str, Any]] = []
    for cat in CATEGORY_ORDER:
        segs = grouped.get(cat)
        if not segs:
            continue
        cat_tokens = 0
        leaf_nodes: list[dict[str, Any]] = []
        for seg in segs:
            tok = int(seg.get("calibrated_tokens") or seg.get("estimated_tokens") or 0)
            cat_tokens += tok
            leaf_nodes.append(
                {
                    "name": seg.get("label") or cat,
                    "category": cat,
                    "value": tok,
                    "self_tokens": tok,
                    "retransmits": 1,
                    "cost_usd": estimate_tokens_cost_usd(model, tok),
                    "preview": seg.get("content_preview") or "",
                    "tool_name": seg.get("tool_name"),
                    "is_error": bool(seg.get("is_error")),
                    "char_count": int(seg.get("char_count") or 0),
                    "message_index": seg.get("message_index", -1),
                    "children": [],
                }
            )
        leaf_nodes.sort(key=lambda n: n["value"], reverse=True)
        children.append(
            {
                "name": CATEGORY_LABELS.get(cat, cat),
                "category": cat,
                "value": cat_tokens,
                "self_tokens": cat_tokens,
                "retransmits": 1,
                "cost_usd": estimate_tokens_cost_usd(model, cat_tokens),
                "preview": f"{len(leaf_nodes)} segment(s) in {CATEGORY_LABELS.get(cat, cat)}",
                "children": leaf_nodes,
            }
        )

    return {
        "mode": "turn",
        "name": f"Turn #{turn_record.get('turn_index', 1)} · {model}",
        "category": "root",
        "value": max(1, total_input),
        "self_tokens": total_input,
        "retransmits": 1,
        "cost_usd": round(float(turn_record.get("cost_usd") or 0.0), 6),
        "preview": f"Input: {total_input:,} tokens · Output: {int(turn_record.get('output_tokens') or 0):,} tokens",
        "children": children,
    }


def build_session_cumulative_flamegraph(turns: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a session-wide cumulative context tax flamegraph + per-turn growth timeline.

    In multi-turn agents, a single 15k-token tool output added on Turn 2 gets resent
    on Turns 3..8, costing 105k cumulative input tokens. This graph exposes those
    exact 'Context Tax' culprits.
    """
    if not turns:
        return {
            "flamegraph": {
                "mode": "cumulative",
                "name": "Empty Session",
                "category": "root",
                "value": 1,
                "children": [],
            },
            "timeline": [],
            "top_culprits": [],
        }

    # Aggregate unique context items across all turns in the session.
    # Keyed by (category, label, content_hash) so repeated system/tool outputs merge cleanly.
    agg: dict[tuple[str, str, str], dict[str, Any]] = {}
    timeline: list[dict[str, Any]] = []
    total_session_input = 0
    total_session_cost = 0.0

    for turn in turns:
        turn_idx = int(turn.get("turn_index") or 1)
        model = str(turn.get("model") or "unknown")
        segments = turn.get("segments") or []
        turn_input = int(turn.get("input_tokens") or 0)
        turn_cached = int(turn.get("cached_input_tokens") or 0)
        turn_output = int(turn.get("output_tokens") or 0)
        turn_cost = float(turn.get("cost_usd") or 0.0)

        total_session_input += turn_input
        total_session_cost += turn_cost

        cat_totals: dict[str, int] = defaultdict(int)
        for seg in segments:
            cat = str(seg.get("category") or "other")
            label = str(seg.get("label") or cat)
            chash = str(seg.get("content_hash") or label)
            tok = int(seg.get("calibrated_tokens") or seg.get("estimated_tokens") or 0)
            cat_totals[cat] += tok

            key = (cat, label, chash)
            entry = agg.get(key)
            if entry is None:
                entry = {
                    "name": label,
                    "category": cat,
                    "value": 0,
                    "self_tokens": tok,
                    "retransmits": 0,
                    "first_turn": turn_idx,
                    "last_turn": turn_idx,
                    "cost_usd": 0.0,
                    "preview": seg.get("content_preview") or "",
                    "tool_name": seg.get("tool_name"),
                    "is_error": bool(seg.get("is_error")),
                    "char_count": int(seg.get("char_count") or 0),
                    "children": [],
                }
                agg[key] = entry

            entry["value"] += tok
            entry["retransmits"] += 1
            entry["last_turn"] = turn_idx
            # Approximate per-segment cost factoring in turn's cache hit ratio
            cache_ratio = (turn_cached / turn_input) if turn_input > 0 else 0.0
            eff_cost = (
                estimate_tokens_cost_usd(model, tok, cached=True) * cache_ratio
                + estimate_tokens_cost_usd(model, tok, cached=False) * (1.0 - cache_ratio)
            )
            entry["cost_usd"] = round(entry["cost_usd"] + eff_cost, 6)

        timeline.append(
            {
                "turn_index": turn_idx,
                "request_id": turn.get("id"),
                "model": model,
                "input_tokens": turn_input,
                "output_tokens": turn_output,
                "cached_input_tokens": turn_cached,
                "cost_usd": round(turn_cost, 6),
                "ttft_ms": turn.get("ttft_ms"),
                "latency_ms": turn.get("latency_ms"),
                "status_code": turn.get("status_code"),
                "by_category": dict(cat_totals),
            }
        )

    # Group leaves by category for the 3-level icicle chart
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in agg.values():
        by_cat[entry["category"]].append(entry)

    children: list[dict[str, Any]] = []
    for cat in CATEGORY_ORDER:
        leaves = by_cat.get(cat)
        if not leaves:
            continue
        leaves.sort(key=lambda x: x["value"], reverse=True)
        cat_val = sum(x["value"] for x in leaves)
        cat_cost = round(sum(x["cost_usd"] for x in leaves), 6)
        children.append(
            {
                "name": CATEGORY_LABELS.get(cat, cat),
                "category": cat,
                "value": cat_val,
                "self_tokens": sum(x["self_tokens"] for x in leaves),
                "retransmits": len(turns),
                "cost_usd": cat_cost,
                "preview": f"{len(leaves)} unique item(s) across {len(turns)} turns",
                "children": leaves,
            }
        )

    top_culprits = sorted(agg.values(), key=lambda x: x["value"], reverse=True)[:8]
    top_culprits_summary = [
        {
            "name": c["name"],
            "category": c["category"],
            "self_tokens": c["self_tokens"],
            "retransmits": c["retransmits"],
            "cumulative_tokens": c["value"],
            "share_pct": round((c["value"] / total_session_input * 100.0), 1)
            if total_session_input > 0
            else 0.0,
            "cumulative_cost_usd": c["cost_usd"],
            "first_turn": c["first_turn"],
            "last_turn": c["last_turn"],
            "is_error": c["is_error"],
            "preview": c["preview"],
        }
        for c in top_culprits
    ]

    flamegraph = {
        "mode": "cumulative",
        "name": f"Session Cumulative Context Tax ({len(turns)} turns)",
        "category": "root",
        "value": max(1, total_session_input),
        "self_tokens": total_session_input,
        "retransmits": len(turns),
        "cost_usd": round(total_session_cost, 6),
        "preview": f"Total billed input across {len(turns)} turns: {total_session_input:,} tokens",
        "children": children,
    }

    return {
        "flamegraph": flamegraph,
        "timeline": timeline,
        "top_culprits": top_culprits_summary,
    }
