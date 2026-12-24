"""Parser for Anthropic Messages API requests & SSE streams."""

from __future__ import annotations

import json
from typing import Any

from ctxflame.models import ContextSegment, ParsedTurn, TokenUsage, ToolCallRecord
from ctxflame.parsers.base import (
    flatten_content,
    looks_like_error,
    parse_sse_events,
    preview_text,
    safe_json_loads,
    short_hash,
    stable_json,
)
from ctxflame.tokenizer import calibrate_segments, estimate_tokens


def _parse_anthropic_response(
    response_bytes: bytes,
    content_type: str,
    stream_requested: bool,
    model: str,
) -> tuple[str, list[ToolCallRecord], TokenUsage, str | None, dict[str, Any] | str | None]:
    ct = (content_type or "").lower()
    is_sse = "text/event-stream" in ct or (
        stream_requested and response_bytes.lstrip().startswith((b"event:", b"data:"))
    )

    if is_sse:
        events = parse_sse_events(response_bytes)
        text_parts: list[str] = []
        blocks: dict[int, dict[str, Any]] = {}
        usage = TokenUsage()
        err_msg: str | None = None

        for ev_name, payload in events:
            try:
                data = json.loads(payload)
            except Exception:
                continue
            if not isinstance(data, dict):
                continue
            ev_type = ev_name or data.get("type", "")

            if ev_type == "error":
                err = data.get("error") or data
                err_msg = str(err.get("message") if isinstance(err, dict) else err)
            elif ev_type == "message_start":
                msg = data.get("message") or {}
                u = msg.get("usage") or {}
                if isinstance(u, dict):
                    base_in = int(u.get("input_tokens") or 0)
                    cache_read = int(u.get("cache_read_input_tokens") or 0)
                    cache_create = int(u.get("cache_creation_input_tokens") or 0)
                    usage.input_tokens = base_in + cache_read + cache_create
                    usage.cached_input_tokens = cache_read
                    usage.cache_creation_tokens = cache_create
                    usage.output_tokens = int(u.get("output_tokens") or 0)
            elif ev_type == "content_block_start":
                idx = int(data.get("index", 0))
                blk = data.get("content_block") or {}
                if isinstance(blk, dict):
                    blocks[idx] = {
                        "type": blk.get("type", "text"),
                        "id": str(blk.get("id") or f"toolu_{idx}"),
                        "name": str(blk.get("name") or ""),
                        "text": str(blk.get("text") or ""),
                        "input_json": "",
                    }
            elif ev_type == "content_block_delta":
                idx = int(data.get("index", 0))
                delta = data.get("delta") or {}
                slot = blocks.setdefault(
                    idx,
                    {"type": "text", "id": f"toolu_{idx}", "name": "", "text": "", "thinking": "", "input_json": ""},
                )
                dtype = delta.get("type", "")
                if dtype == "text_delta":
                    slot["text"] += str(delta.get("text") or "")
                elif dtype == "thinking_delta":
                    slot["thinking"] = slot.get("thinking", "") + str(delta.get("thinking") or "")
                elif dtype == "input_json_delta":
                    slot["input_json"] += str(delta.get("partial_json") or "")
            elif ev_type == "message_delta":
                u = data.get("usage") or {}
                if isinstance(u, dict) and u.get("output_tokens") is not None:
                    usage.output_tokens = int(u.get("output_tokens") or 0)

        tool_calls: list[ToolCallRecord] = []
        thinking_parts: list[str] = []
        for _, blk in sorted(blocks.items()):
            if blk["type"] == "tool_use":
                args = blk["input_json"] or "{}"
                tool_calls.append(
                    ToolCallRecord(
                        id=blk["id"],
                        name=blk["name"] or "unknown_tool",
                        arguments=args,
                        args_hash=short_hash(f"{blk['name']}:{args}"),
                    )
                )
            elif blk["type"] == "thinking" or blk.get("thinking"):
                thinking_parts.append(blk.get("thinking") or blk.get("text") or "")
            elif blk["text"]:
                text_parts.append(blk["text"])

        assistant_text = "\n".join(text_parts)
        if thinking_parts and usage.reasoning_tokens == 0:
            usage.reasoning_tokens = estimate_tokens("\n".join(thinking_parts), model)
        if usage.output_tokens == 0 and (assistant_text or tool_calls):
            out_blob = assistant_text + "".join(tc.name + tc.arguments for tc in tool_calls)
            usage.output_tokens = estimate_tokens(out_blob, model)
            usage.is_estimated = True
        return assistant_text, tool_calls, usage, err_msg, response_bytes.decode("utf-8", errors="replace")[:4000]

    # Non-streaming JSON response
    data = safe_json_loads(response_bytes)
    if not data:
        raw_txt = response_bytes.decode("utf-8", errors="replace")[:1000]
        return "", [], TokenUsage(is_estimated=True), raw_txt or None, raw_txt

    err_msg = None
    if data.get("type") == "error" or "error" in data:
        err = data.get("error") or data
        err_msg = str(err.get("message") if isinstance(err, dict) else err)

    text_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_calls: list[ToolCallRecord] = []
    for idx, blk in enumerate(data.get("content") or []):
        if not isinstance(blk, dict):
            continue
        btype = blk.get("type", "")
        if btype == "text":
            text_parts.append(str(blk.get("text") or ""))
        elif btype == "thinking":
            thinking_parts.append(str(blk.get("thinking") or ""))
        elif btype == "tool_use":
            tname = str(blk.get("name") or "unknown_tool")
            args = stable_json(blk.get("input") or {})
            tool_calls.append(
                ToolCallRecord(
                    id=str(blk.get("id") or f"toolu_{idx}"),
                    name=tname,
                    arguments=args,
                    args_hash=short_hash(f"{tname}:{args}"),
                )
            )

    u = data.get("usage") or {}
    base_in = int(u.get("input_tokens") or 0)
    cache_read = int(u.get("cache_read_input_tokens") or 0)
    cache_create = int(u.get("cache_creation_input_tokens") or 0)
    reasoning_tok = int(u.get("thinking_tokens") or 0)
    if reasoning_tok == 0 and thinking_parts:
        reasoning_tok = estimate_tokens("\n".join(thinking_parts), model)
    usage = TokenUsage(
        input_tokens=base_in + cache_read + cache_create,
        output_tokens=int(u.get("output_tokens") or 0),
        cached_input_tokens=cache_read,
        cache_creation_tokens=cache_create,
        reasoning_tokens=reasoning_tok,
        is_estimated=(not u),
    )
    return "\n".join(text_parts), tool_calls, usage, err_msg, data


def parse_anthropic_turn(
    *,
    endpoint: str,
    status_code: int,
    request_bytes: bytes,
    response_bytes: bytes,
    response_content_type: str = "",
) -> ParsedTurn:
    """Parse an Anthropic Messages API request/response round-trip."""
    req = safe_json_loads(request_bytes)
    model = str(req.get("model") or "unknown")
    stream = bool(req.get("stream", False))

    segments: list[ContextSegment] = []
    message_signatures: list[str] = []

    # 1. System prompt (string or list of blocks)
    sys_raw = req.get("system")
    sys_text = flatten_content(sys_raw)
    system_hash = ""
    if sys_text:
        system_hash = short_hash(sys_text)
        message_signatures.append(short_hash(f"system:{sys_text}"))
        segments.append(
            ContextSegment(
                category="system",
                label="system_prompt",
                content_preview=preview_text(sys_text),
                content_hash=system_hash,
                char_count=len(sys_text),
                estimated_tokens=estimate_tokens(sys_text, model) + 6,
                message_index=-1,
            )
        )

    # 2. Tool definitions
    tools = req.get("tools") or []
    tools_hash = short_hash(stable_json(tools)) if tools else ""
    for idx, tool in enumerate(tools):
        if not isinstance(tool, dict):
            continue
        tname = str(tool.get("name") or f"tool_{idx}")
        tjson = stable_json(tool)
        segments.append(
            ContextSegment(
                category="tool_schema",
                label=f"schema:{tname}",
                content_preview=preview_text(tjson),
                content_hash=short_hash(f"schema:{tname}:{tjson}"),
                char_count=len(tjson),
                estimated_tokens=estimate_tokens(tjson, model) + 8,
                tool_name=tname,
                message_index=-1,
            )
        )

    # 3. Messages (handle tool_use -> tool_result attribution)
    tool_id_to_name: dict[str, str] = {}
    messages = req.get("messages") or []
    for msg_idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user")
        content = msg.get("content")

        if isinstance(content, list):
            # Split Anthropic tool_result blocks so each gets its own flamegraph slice
            non_tool_parts: list[str] = []
            tool_uses: list[str] = []
            for blk in content:
                if not isinstance(blk, dict):
                    non_tool_parts.append(str(blk))
                    continue
                btype = blk.get("type", "")
                if btype == "tool_use":
                    tid = str(blk.get("id") or "")
                    tname = str(blk.get("name") or "unknown_tool")
                    if tid:
                        tool_id_to_name[tid] = tname
                    targs = stable_json(blk.get("input") or {})
                    tool_uses.append(f"{tname}({targs})")
                elif btype == "tool_result":
                    tid = str(blk.get("tool_use_id") or "")
                    tname = tool_id_to_name.get(tid, "unknown_tool")
                    rtext = flatten_content(blk.get("content"))
                    is_err = bool(blk.get("is_error")) or looks_like_error(rtext)
                    h = short_hash(f"tool_result:{tname}:{tid}:{rtext}")
                    message_signatures.append(h)
                    segments.append(
                        ContextSegment(
                            category="tool_result",
                            label=f"tool:{tname}",
                            content_preview=preview_text(rtext),
                            content_hash=h,
                            char_count=len(rtext),
                            estimated_tokens=estimate_tokens(rtext, model) + 8,
                            tool_name=tname,
                            tool_call_id=tid or None,
                            message_index=msg_idx,
                            is_error=is_err,
                        )
                    )
                else:
                    non_tool_parts.append(flatten_content([blk]))

            combined = "\n".join(p for p in [*non_tool_parts, *tool_uses] if p)
            if combined:
                h = short_hash(f"{role}:{combined}")
                message_signatures.append(h)
                label = (
                    f"assistant→{','.join(t.split('(', 1)[0] for t in tool_uses[:2])}"
                    if tool_uses
                    else f"{role}[{msg_idx}]"
                )
                segments.append(
                    ContextSegment(
                        category="assistant" if role == "assistant" else "user",
                        label=label,
                        content_preview=preview_text(combined),
                        content_hash=h,
                        char_count=len(combined),
                        estimated_tokens=estimate_tokens(combined, model) + 5,
                        message_index=msg_idx,
                    )
                )
        else:
            txt = flatten_content(content)
            h = short_hash(f"{role}:{txt}")
            message_signatures.append(h)
            segments.append(
                ContextSegment(
                    category="assistant" if role == "assistant" else "user",
                    label=f"{role}[{msg_idx}]",
                    content_preview=preview_text(txt),
                    content_hash=h,
                    char_count=len(txt),
                    estimated_tokens=estimate_tokens(txt, model) + 4,
                    message_index=msg_idx,
                )
            )

    assistant_text, tool_calls, usage, err_msg, raw_resp = _parse_anthropic_response(
        response_bytes=response_bytes,
        content_type=response_content_type,
        stream_requested=stream,
        model=model,
    )

    if usage.input_tokens == 0 and segments:
        usage.input_tokens = sum(s.estimated_tokens for s in segments)
        usage.is_estimated = True

    calibrate_segments(segments, usage.input_tokens)

    return ParsedTurn(
        provider="anthropic",
        endpoint=endpoint,
        model=model,
        stream=stream,
        status_code=status_code,
        segments=segments,
        message_signatures=message_signatures,
        system_hash=system_hash,
        tools_hash=tools_hash,
        tool_count=len(tools),
        assistant_text=assistant_text,
        tool_calls=tool_calls,
        usage=usage,
        error_message=err_msg,
        raw_request=req,
        raw_response=raw_resp,
    )
