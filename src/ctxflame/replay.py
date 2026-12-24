"""Single-step Replay & Diff engine (offline simulation + live upstream replay)."""

from __future__ import annotations

import copy
import difflib
import json
import ssl
import time
import urllib.error
import urllib.request
from typing import Any

from ctxflame.models import TokenUsage
from ctxflame.parsers import parse_turn
from ctxflame.parsers.base import flatten_content
from ctxflame.pricing import compute_cost_usd
from ctxflame.tokenizer import estimate_tokens


def _truncate_text(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    head = int(max_chars * 0.7)
    tail = max(0, max_chars - head)
    omitted = len(text) - head - tail
    return (
        text[:head]
        + f"\n... [ctxflame truncated {omitted:,} chars for replay] ...\n"
        + (text[-tail:] if tail else "")
    )


def mutate_request_payload(
    *,
    provider: str,
    raw_request: dict[str, Any],
    model_override: str | None = None,
    system_prompt_override: str | None = None,
    truncate_tool_results_chars: int | None = None,
    keep_tool_names: list[str] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Apply user-selected edits to a captured request payload and return `(mutated, changelog)`."""
    mutated = copy.deepcopy(raw_request)
    changes: list[str] = []

    if model_override and model_override.strip() and model_override.strip() != mutated.get("model"):
        changes.append(f"Model changed: `{mutated.get('model')}` → `{model_override.strip()}`")
        mutated["model"] = model_override.strip()

    if system_prompt_override is not None and system_prompt_override != "":
        if provider == "anthropic":
            mutated["system"] = system_prompt_override
            changes.append("Replaced Anthropic `system` prompt")
        else:
            msgs = mutated.get("messages") or []
            replaced = False
            for m in msgs:
                if isinstance(m, dict) and m.get("role") in ("system", "developer"):
                    m["content"] = system_prompt_override
                    replaced = True
                    break
            if not replaced:
                msgs.insert(0, {"role": "system", "content": system_prompt_override})
                mutated["messages"] = msgs
            changes.append("Replaced OpenAI `system` message")

    if keep_tool_names is not None and isinstance(mutated.get("tools"), list):
        keep_set = set(keep_tool_names)
        before_cnt = len(mutated["tools"])
        filtered = []
        for t in mutated["tools"]:
            if not isinstance(t, dict):
                continue
            fn = t.get("function") if isinstance(t.get("function"), dict) else t
            tname = str(fn.get("name") or "")
            if tname in keep_set:
                filtered.append(t)
        if len(filtered) != before_cnt:
            mutated["tools"] = filtered
            changes.append(f"Pruned tool schemas: {before_cnt} → {len(filtered)} tools")

    if truncate_tool_results_chars and truncate_tool_results_chars > 0:
        trunc_count = 0
        for m in mutated.get("messages") or []:
            if not isinstance(m, dict):
                continue
            if provider == "openai" and m.get("role") == "tool":
                txt = flatten_content(m.get("content"))
                if len(txt) > truncate_tool_results_chars:
                    m["content"] = _truncate_text(txt, truncate_tool_results_chars)
                    trunc_count += 1
            elif provider == "anthropic" and isinstance(m.get("content"), list):
                for blk in m["content"]:
                    if isinstance(blk, dict) and blk.get("type") == "tool_result":
                        txt = flatten_content(blk.get("content"))
                        if len(txt) > truncate_tool_results_chars:
                            blk["content"] = _truncate_text(txt, truncate_tool_results_chars)
                            trunc_count += 1
        if trunc_count:
            changes.append(
                f"Truncated {trunc_count} oversized tool result(s) to ≤ {truncate_tool_results_chars:,} chars"
            )

    return mutated, changes


def _unified_diff_text(before: str, after: str, fromfile: str, tofile: str, max_lines: int = 120) -> str:
    diff_lines = list(
        difflib.unified_diff(
            before.splitlines(),
            after.splitlines(),
            fromfile=fromfile,
            tofile=tofile,
            lineterm="",
            n=2,
        )
    )
    if len(diff_lines) > max_lines:
        omitted = len(diff_lines) - max_lines
        diff_lines = diff_lines[:max_lines] + [f"... ({omitted} more diff lines omitted)"]
    return "\n".join(diff_lines)


def _format_request_summary(provider: str, payload: dict[str, Any]) -> str:
    lines: list[str] = [f"model: {payload.get('model')}"]
    tools = payload.get("tools") or []
    if tools:
        names = []
        for t in tools:
            if isinstance(t, dict):
                fn = t.get("function") if isinstance(t.get("function"), dict) else t
                names.append(str(fn.get("name") or "?"))
        lines.append(f"tools ({len(names)}): {', '.join(names)}")
    if provider == "anthropic" and payload.get("system"):
        lines.append(f"[system] {flatten_content(payload.get('system'))[:300]}")
    for idx, m in enumerate(payload.get("messages") or []):
        if not isinstance(m, dict):
            continue
        role = m.get("role", "user")
        txt = flatten_content(m.get("content"))
        lines.append(f"[{idx}:{role}] (chars={len(txt)}) {txt[:260]}")
    return "\n".join(lines)


def execute_replay(
    *,
    original_turn: dict[str, Any],
    remaining_turns_in_session: int = 1,
    model_override: str | None = None,
    system_prompt_override: str | None = None,
    truncate_tool_results_chars: int | None = None,
    prune_unused_tools: bool = False,
    used_tool_names: list[str] | None = None,
    mode: str = "simulate",
    upstream_url: str | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Run a single-step Replay & Diff in either `simulate` (offline) or `live` mode."""
    provider = str(original_turn.get("provider") or "openai")
    raw_req = original_turn.get("raw_request") or {}
    orig_model = str(original_turn.get("model") or "unknown")
    orig_in = int(original_turn.get("input_tokens") or 0)
    orig_out = int(original_turn.get("output_tokens") or 0)
    orig_cost = float(original_turn.get("cost_usd") or 0.0)

    keep_tools = used_tool_names if (prune_unused_tools and used_tool_names is not None) else None
    mutated_req, changes = mutate_request_payload(
        provider=provider,
        raw_request=raw_req,
        model_override=model_override,
        system_prompt_override=system_prompt_override,
        truncate_tool_results_chars=truncate_tool_results_chars,
        keep_tool_names=keep_tools,
    )

    new_model = str(mutated_req.get("model") or orig_model)
    orig_req_bytes = json.dumps(raw_req, ensure_ascii=False).encode("utf-8")
    mut_req_bytes = json.dumps(mutated_req, ensure_ascii=False).encode("utf-8")

    # Estimate token delta proportionally against original calibrated input_tokens
    orig_parsed_est = parse_turn(
        provider=provider,
        endpoint=str(original_turn.get("endpoint") or "/v1/chat/completions"),
        status_code=200,
        request_bytes=orig_req_bytes,
        response_bytes=b"{}",
    )
    mut_parsed_est = parse_turn(
        provider=provider,
        endpoint=str(original_turn.get("endpoint") or "/v1/chat/completions"),
        status_code=200,
        request_bytes=mut_req_bytes,
        response_bytes=b"{}",
    )

    orig_est_sum = max(1, sum(s.estimated_tokens for s in orig_parsed_est.segments))
    mut_est_sum = sum(s.estimated_tokens for s in mut_parsed_est.segments)
    scale = (orig_in / orig_est_sum) if orig_in > 0 else 1.0
    sim_new_in = max(1, int(round(mut_est_sum * scale)))

    # Response fields (populated in live mode or preserved in simulate mode)
    new_out = orig_out
    new_assistant_text = str(original_turn.get("assistant_text") or "")
    new_tool_calls = original_turn.get("tool_calls") or []
    live_status_code: int | None = None
    live_latency_ms: float | None = None
    live_error: str | None = None
    executed_mode = "simulate"

    if mode == "live" and upstream_url:
        executed_mode = "live"
        live_payload = copy.deepcopy(mutated_req)
        live_payload["stream"] = False
        body = json.dumps(live_payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if api_key:
            if provider == "anthropic":
                headers["x-api-key"] = api_key
                headers["anthropic-version"] = "2023-06-01"
            else:
                headers["Authorization"] = f"Bearer {api_key}"

        endpoint = str(original_turn.get("endpoint") or "/v1/chat/completions")
        target = upstream_url.rstrip("/") + "/" + endpoint.lstrip("/")
        req_obj = urllib.request.Request(target, data=body, headers=headers, method="POST")
        ctx = ssl.create_default_context() if target.startswith("https://") else None
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req_obj, timeout=45, context=ctx) as resp:
                live_status_code = resp.status
                resp_bytes = resp.read()
                resp_ct = resp.headers.get("Content-Type", "")
            live_latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            live_parsed = parse_turn(
                provider=provider,
                endpoint=endpoint,
                status_code=live_status_code,
                request_bytes=body,
                response_bytes=resp_bytes,
                response_content_type=resp_ct,
            )
            if live_parsed.usage.input_tokens > 0:
                sim_new_in = live_parsed.usage.input_tokens
            if live_parsed.usage.output_tokens > 0:
                new_out = live_parsed.usage.output_tokens
            new_assistant_text = live_parsed.assistant_text
            new_tool_calls = [tc.to_dict() for tc in live_parsed.tool_calls]
            live_error = live_parsed.error_message
        except urllib.error.HTTPError as exc:
            live_status_code = exc.code
            live_latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            live_error = exc.read().decode("utf-8", errors="replace")[:500]
        except Exception as exc:
            live_latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            live_error = str(exc)

    new_usage = TokenUsage(input_tokens=sim_new_in, output_tokens=new_out, cached_input_tokens=0)
    new_cost, _ = compute_cost_usd(new_model, new_usage)

    token_delta = sim_new_in - orig_in
    token_reduction_pct = round((-token_delta / orig_in * 100.0), 1) if orig_in > 0 else 0.0
    cost_delta = round(new_cost - orig_cost, 6)
    cost_reduction_pct = round((-cost_delta / orig_cost * 100.0), 1) if orig_cost > 0 else 0.0

    # Extrapolate savings across remaining turns in the session (cumulative context tax saved!)
    projected_session_tokens_saved = max(0, -token_delta) * max(1, remaining_turns_in_session)
    projected_session_cost_saved = round(
        max(0.0, -cost_delta) * max(1, remaining_turns_in_session), 5
    )

    req_diff = _unified_diff_text(
        _format_request_summary(provider, raw_req),
        _format_request_summary(provider, mutated_req),
        fromfile="original_request",
        tofile="replayed_request",
    )

    orig_out_text = str(original_turn.get("assistant_text") or "")
    resp_diff = _unified_diff_text(
        orig_out_text,
        new_assistant_text,
        fromfile="original_response",
        tofile="replayed_response",
    )

    return {
        "mode": executed_mode,
        "request_id": original_turn.get("id"),
        "changes": changes or ["No payload modifications applied"],
        "before": {
            "model": orig_model,
            "input_tokens": orig_in,
            "output_tokens": orig_out,
            "cost_usd": orig_cost,
            "assistant_text": orig_out_text,
            "tool_calls": original_turn.get("tool_calls") or [],
        },
        "after": {
            "model": new_model,
            "input_tokens": sim_new_in,
            "output_tokens": new_out,
            "cost_usd": new_cost,
            "assistant_text": new_assistant_text,
            "tool_calls": new_tool_calls,
            "status_code": live_status_code,
            "latency_ms": live_latency_ms,
            "error": live_error,
        },
        "delta": {
            "input_tokens": token_delta,
            "token_reduction_pct": token_reduction_pct,
            "cost_usd": cost_delta,
            "cost_reduction_pct": cost_reduction_pct,
            "remaining_turns": max(1, remaining_turns_in_session),
            "projected_session_tokens_saved": projected_session_tokens_saved,
            "projected_session_cost_saved_usd": projected_session_cost_saved,
        },
        "request_diff": req_diff,
        "response_diff": resp_diff,
    }
