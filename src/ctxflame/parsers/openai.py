"""Parser for OpenAI-compatible Chat Completions AND Responses API (`/v1/responses`) requests & SSE streams."""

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


def _extract_openai_usage(u: dict[str, Any], usage: TokenUsage) -> None:
    prompt_details = u.get("prompt_tokens_details") or u.get("input_tokens_details") or {}
    comp_details = u.get("completion_tokens_details") or u.get("output_tokens_details") or {}
    usage.input_tokens = int(u.get("prompt_tokens") or u.get("input_tokens") or usage.input_tokens or 0)
    usage.output_tokens = int(u.get("completion_tokens") or u.get("output_tokens") or usage.output_tokens or 0)
    cached_val = prompt_details.get("cached_tokens")
    if cached_val is None:
        cached_val = u.get("prompt_cache_hit_tokens")
    usage.cached_input_tokens = int(cached_val or usage.cached_input_tokens or 0)
    usage.reasoning_tokens = int(comp_details.get("reasoning_tokens") or usage.reasoning_tokens or 0)


def _parse_responses_api_response(
    response_bytes: bytes,
    content_type: str,
    stream_requested: bool,
    model: str,
) -> tuple[str, list[ToolCallRecord], TokenUsage, str | None, dict[str, Any] | str | None]:
    ct = (content_type or "").lower()
    is_sse = "text/event-stream" in ct or (
        stream_requested and response_bytes.lstrip().startswith((b"data:", b"event:", b":"))
    )

    if is_sse:
        events = parse_sse_events(response_bytes)
        text_parts: list[str] = []
        fn_accum: dict[str, dict[str, str]] = {}
        usage = TokenUsage()
        err_msg: str | None = None

        for ev_name, payload in events:
            if payload.strip() == "[DONE]":
                continue
            try:
                data = json.loads(payload)
            except Exception:
                continue
            if not isinstance(data, dict):
                continue
            etype = ev_name or str(data.get("type") or "")

            if etype == "error" or "error" in data and data["error"]:
                err = data.get("error") or data
                err_msg = str(err.get("message") if isinstance(err, dict) else err)
            elif etype == "response.output_text.delta":
                text_parts.append(str(data.get("delta") or ""))
            elif etype == "response.output_item.added":
                item = data.get("item") or {}
                if isinstance(item, dict) and item.get("type") == "function_call":
                    item_id = str(item.get("id") or item.get("call_id") or f"fc_{len(fn_accum)}")
                    fn_accum[item_id] = {
                        "id": str(item.get("call_id") or item_id),
                        "name": str(item.get("name") or "unknown_tool"),
                        "arguments": str(item.get("arguments") or ""),
                    }
            elif etype == "response.function_call_arguments.delta":
                item_id = str(data.get("item_id") or "")
                slot = fn_accum.setdefault(item_id, {"id": item_id or "fc_0", "name": "unknown_tool", "arguments": ""})
                slot["arguments"] += str(data.get("delta") or "")
            elif etype in ("response.completed", "response.done"):
                resp_obj = data.get("response") or data
                if isinstance(resp_obj, dict) and isinstance(resp_obj.get("usage"), dict):
                    _extract_openai_usage(resp_obj["usage"], usage)

        tool_calls = [
            ToolCallRecord(
                id=slot["id"],
                name=slot["name"],
                arguments=slot["arguments"],
                args_hash=short_hash(f"{slot['name']}:{slot['arguments']}"),
            )
            for slot in fn_accum.values()
        ]
        assistant_text = "".join(text_parts)
        if usage.output_tokens == 0 and (assistant_text or tool_calls):
            usage.output_tokens = estimate_tokens(
                assistant_text + "".join(tc.name + tc.arguments for tc in tool_calls), model
            )
            usage.is_estimated = True
        return assistant_text, tool_calls, usage, err_msg, response_bytes.decode("utf-8", errors="replace")[:4000]

    # Non-streaming JSON /v1/responses
    data = safe_json_loads(response_bytes)
    if not data:
        raw_txt = response_bytes.decode("utf-8", errors="replace")[:1000]
        return "", [], TokenUsage(is_estimated=True), raw_txt or None, raw_txt

    err_msg = None
    if data.get("error"):
        err = data["error"]
        err_msg = str(err.get("message") if isinstance(err, dict) else err)

    text_parts: list[str] = []
    tool_calls: list[ToolCallRecord] = []
    for idx, item in enumerate(data.get("output") or []):
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        if itype == "message":
            for blk in item.get("content") or []:
                if isinstance(blk, dict) and blk.get("type") in ("output_text", "text"):
                    text_parts.append(str(blk.get("text") or ""))
        elif itype == "function_call":
            tname = str(item.get("name") or "unknown_tool")
            args = item.get("arguments", "")
            if not isinstance(args, str):
                args = stable_json(args)
            tool_calls.append(
                ToolCallRecord(
                    id=str(item.get("call_id") or item.get("id") or f"fc_{idx}"),
                    name=tname,
                    arguments=args,
                    args_hash=short_hash(f"{tname}:{args}"),
                )
            )
    if not text_parts and data.get("output_text"):
        text_parts.append(str(data["output_text"]))

    usage = TokenUsage()
    if isinstance(data.get("usage"), dict):
        _extract_openai_usage(data["usage"], usage)
    else:
        usage.is_estimated = True
    return "\n".join(text_parts), tool_calls, usage, err_msg, data


def _parse_chat_completions_response(
    response_bytes: bytes,
    content_type: str,
    stream_requested: bool,
    model: str,
) -> tuple[str, list[ToolCallRecord], TokenUsage, str | None, dict[str, Any] | str | None]:
    ct = (content_type or "").lower()
    is_sse = "text/event-stream" in ct or (
        stream_requested and response_bytes.lstrip().startswith((b"data:", b"event:", b":"))
    )

    if is_sse:
        events = parse_sse_events(response_bytes)
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        tc_accum: dict[int, dict[str, str]] = {}
        usage = TokenUsage()
        err_msg: str | None = None

        for _, payload in events:
            if payload.strip() == "[DONE]":
                continue
            try:
                chunk = json.loads(payload)
            except Exception:
                continue
            if not isinstance(chunk, dict):
                continue
            if "error" in chunk and isinstance(chunk["error"], dict):
                err_msg = str(chunk["error"].get("message") or chunk["error"])

            u = chunk.get("usage")
            if isinstance(u, dict):
                _extract_openai_usage(u, usage)

            for choice in chunk.get("choices") or []:
                if not isinstance(choice, dict):
                    continue
                delta = choice.get("delta") or {}
                if not isinstance(delta, dict):
                    continue
                if delta.get("content"):
                    text_parts.append(str(delta["content"]))
                if delta.get("reasoning_content"):
                    reasoning_parts.append(str(delta["reasoning_content"]))
                for tc in delta.get("tool_calls") or []:
                    if not isinstance(tc, dict):
                        continue
                    idx = int(tc.get("index", 0))
                    slot = tc_accum.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if tc.get("id"):
                        slot["id"] = str(tc["id"])
                    fn = tc.get("function") or {}
                    if isinstance(fn, dict):
                        if fn.get("name"):
                            slot["name"] += str(fn["name"])
                        if fn.get("arguments"):
                            slot["arguments"] += str(fn["arguments"])

        assistant_text = "".join(text_parts)
        tool_calls = [
            ToolCallRecord(
                id=slot["id"] or f"call_{idx}",
                name=slot["name"] or "unknown_tool",
                arguments=slot["arguments"],
                args_hash=short_hash(f"{slot['name']}:{slot['arguments']}"),
            )
            for idx, slot in sorted(tc_accum.items())
        ]
        if usage.reasoning_tokens == 0 and reasoning_parts:
            usage.reasoning_tokens = estimate_tokens("".join(reasoning_parts), model)
        if usage.output_tokens == 0 and (assistant_text or tool_calls or reasoning_parts):
            out_blob = assistant_text + "".join(reasoning_parts) + "".join(tc.name + tc.arguments for tc in tool_calls)
            usage.output_tokens = estimate_tokens(out_blob, model)
            usage.is_estimated = True
        return assistant_text, tool_calls, usage, err_msg, response_bytes.decode("utf-8", errors="replace")[:4000]

    # Non-streaming JSON response
    data = safe_json_loads(response_bytes)
    if not data:
        raw_txt = response_bytes.decode("utf-8", errors="replace")[:1000]
        return "", [], TokenUsage(is_estimated=True), raw_txt or None, raw_txt

    err_msg = None
    if "error" in data:
        err = data["error"]
        err_msg = str(err.get("message") if isinstance(err, dict) else err)

    assistant_text = ""
    reasoning_text = ""
    tool_calls: list[ToolCallRecord] = []
    choices = data.get("choices") or []
    if choices and isinstance(choices[0], dict):
        msg = choices[0].get("message") or {}
        if isinstance(msg, dict):
            assistant_text = flatten_content(msg.get("content"))
            reasoning_text = str(msg.get("reasoning_content") or "")
            for idx, tc in enumerate(msg.get("tool_calls") or []):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                name = str(fn.get("name") or tc.get("name") or "unknown_tool")
                args = fn.get("arguments", "")
                if not isinstance(args, str):
                    args = stable_json(args)
                tool_calls.append(
                    ToolCallRecord(
                        id=str(tc.get("id") or f"call_{idx}"),
                        name=name,
                        arguments=args,
                        args_hash=short_hash(f"{name}:{args}"),
                    )
                )

    usage = TokenUsage()
    if isinstance(data.get("usage"), dict):
        _extract_openai_usage(data["usage"], usage)
    else:
        usage.is_estimated = True
    if usage.reasoning_tokens == 0 and reasoning_text:
        usage.reasoning_tokens = estimate_tokens(reasoning_text, model)
    return assistant_text, tool_calls, usage, err_msg, data


def _parse_openai_responses_request(
    req: dict[str, Any], model: str
) -> tuple[list[ContextSegment], list[str], str, str, int]:
    segments: list[ContextSegment] = []
    message_signatures: list[str] = []
    system_parts: list[str] = []

    instructions = req.get("instructions")
    if isinstance(instructions, str) and instructions:
        system_parts.append(instructions)
        h = short_hash(f"system:{instructions}")
        message_signatures.append(h)
        segments.append(
            ContextSegment(
                category="system",
                label="instructions",
                content_preview=preview_text(instructions),
                content_hash=h,
                char_count=len(instructions),
                estimated_tokens=estimate_tokens(instructions, model) + 5,
                message_index=-1,
            )
        )

    tools = req.get("tools") or []
    tools_hash = short_hash(stable_json(tools)) if tools else ""
    for idx, tool in enumerate(tools):
        if not isinstance(tool, dict):
            continue
        tname = str(tool.get("name") or (tool.get("function") or {}).get("name") or tool.get("type") or f"tool_{idx}")
        tjson = stable_json(tool)
        segments.append(
            ContextSegment(
                category="tool_schema",
                label=f"schema:{tname}",
                content_preview=preview_text(tjson),
                content_hash=short_hash(f"schema:{tname}:{tjson}"),
                char_count=len(tjson),
                estimated_tokens=estimate_tokens(tjson, model) + 6,
                tool_name=tname,
                message_index=-1,
            )
        )

    raw_input = req.get("input")
    items: list[Any]
    if isinstance(raw_input, str):
        items = [{"role": "user", "content": raw_input}]
    elif isinstance(raw_input, list):
        items = raw_input
    else:
        items = []

    call_id_to_name: dict[str, str] = {}
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            txt = str(item)
            h = short_hash(f"user:{txt}")
            message_signatures.append(h)
            segments.append(
                ContextSegment(
                    "user",
                    f"user[{idx}]",
                    preview_text(txt),
                    h,
                    len(txt),
                    estimate_tokens(txt, model) + 4,
                    message_index=idx,
                )
            )
            continue

        itype = str(item.get("type") or "")
        if itype == "function_call":
            cid = str(item.get("call_id") or item.get("id") or "")
            tname = str(item.get("name") or "unknown_tool")
            if cid:
                call_id_to_name[cid] = tname
            args = item.get("arguments", "")
            if not isinstance(args, str):
                args = stable_json(args)
            combined = f"{tname}({args})"
            h = short_hash(f"assistant:{combined}")
            message_signatures.append(h)
            segments.append(
                ContextSegment(
                    category="assistant",
                    label=f"assistant→{tname}",
                    content_preview=preview_text(combined),
                    content_hash=h,
                    char_count=len(combined),
                    estimated_tokens=estimate_tokens(combined, model) + 5,
                    message_index=idx,
                )
            )
        elif itype == "function_call_output":
            cid = str(item.get("call_id") or "")
            tname = call_id_to_name.get(cid, "unknown_tool")
            out_text = flatten_content(item.get("output"))
            h = short_hash(f"tool:{tname}:{cid}:{out_text}")
            message_signatures.append(h)
            segments.append(
                ContextSegment(
                    category="tool_result",
                    label=f"tool:{tname}",
                    content_preview=preview_text(out_text),
                    content_hash=h,
                    char_count=len(out_text),
                    estimated_tokens=estimate_tokens(out_text, model) + 6,
                    tool_name=tname,
                    tool_call_id=cid or None,
                    message_index=idx,
                    is_error=looks_like_error(out_text),
                )
            )
        else:
            role = str(item.get("role") or "user")
            content_text = flatten_content(item.get("content"))
            if role in ("system", "developer"):
                system_parts.append(content_text)
                cat = "system"
                lbl = "system_prompt"
            elif role == "assistant":
                cat = "assistant"
                lbl = f"assistant[{idx}]"
            else:
                cat = "user"
                lbl = f"{role}[{idx}]"
            h = short_hash(f"{role}:{content_text}")
            message_signatures.append(h)
            segments.append(
                ContextSegment(
                    category=cat,
                    label=lbl,
                    content_preview=preview_text(content_text),
                    content_hash=h,
                    char_count=len(content_text),
                    estimated_tokens=estimate_tokens(content_text, model) + 4,
                    message_index=idx,
                )
            )

    system_hash = short_hash("\n".join(system_parts)) if system_parts else ""
    return segments, message_signatures, system_hash, tools_hash, len(tools)


def parse_openai_turn(
    *,
    endpoint: str,
    status_code: int,
    request_bytes: bytes,
    response_bytes: bytes,
    response_content_type: str = "",
) -> ParsedTurn:
    """Parse an OpenAI-compatible Chat Completions or Responses API round-trip."""
    req = safe_json_loads(request_bytes)
    model = str(req.get("model") or "unknown")
    stream = bool(req.get("stream", False))

    is_responses_api = "/responses" in endpoint.lower() or ("input" in req and "messages" not in req)

    if is_responses_api:
        segments, message_signatures, system_hash, tools_hash, tool_count = _parse_openai_responses_request(req, model)
        assistant_text, tool_calls, usage, err_msg, raw_resp = _parse_responses_api_response(
            response_bytes=response_bytes,
            content_type=response_content_type,
            stream_requested=stream,
            model=model,
        )
    else:
        segments = []
        message_signatures = []
        system_parts: list[str] = []

        tools = req.get("tools") or []
        tools_hash = short_hash(stable_json(tools)) if tools else ""
        tool_count = len(tools)

        for idx, tool in enumerate(tools):
            if not isinstance(tool, dict):
                continue
            fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
            tname = str(fn.get("name") or f"tool_{idx}")
            tjson = stable_json(tool)
            segments.append(
                ContextSegment(
                    category="tool_schema",
                    label=f"schema:{tname}",
                    content_preview=preview_text(tjson),
                    content_hash=short_hash(f"schema:{tname}:{tjson}"),
                    char_count=len(tjson),
                    estimated_tokens=estimate_tokens(tjson, model) + 6,
                    tool_name=tname,
                    message_index=-1,
                )
            )

        tool_id_to_name: dict[str, str] = {}
        for msg_idx, msg in enumerate(req.get("messages") or []):
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "user")
            content_text = flatten_content(msg.get("content"))

            if role in ("system", "developer"):
                system_parts.append(content_text)
                h = short_hash(f"{role}:{content_text}")
                message_signatures.append(h)
                segments.append(
                    ContextSegment(
                        category="system",
                        label=f"system_prompt[{msg_idx}]" if len(system_parts) > 1 else "system_prompt",
                        content_preview=preview_text(content_text),
                        content_hash=h,
                        char_count=len(content_text),
                        estimated_tokens=estimate_tokens(content_text, model) + 4,
                        message_index=msg_idx,
                    )
                )
            elif role == "assistant":
                tc_list = msg.get("tool_calls") or []
                tc_texts: list[str] = []
                for tc in tc_list:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") or {}
                    tname = str(fn.get("name") or tc.get("name") or "unknown_tool")
                    tid = str(tc.get("id") or "")
                    if tid:
                        tool_id_to_name[tid] = tname
                    args = fn.get("arguments", "")
                    if not isinstance(args, str):
                        args = stable_json(args)
                    tc_texts.append(f"{tname}({args})")

                combined = "\n".join(p for p in [content_text, *tc_texts] if p)
                h = short_hash(f"assistant:{combined}")
                message_signatures.append(h)
                label = (
                    f"assistant→{','.join(t.split('(', 1)[0] for t in tc_texts[:2])}"
                    if tc_texts
                    else f"assistant[{msg_idx}]"
                )
                segments.append(
                    ContextSegment(
                        category="assistant",
                        label=label,
                        content_preview=preview_text(combined),
                        content_hash=h,
                        char_count=len(combined),
                        estimated_tokens=estimate_tokens(combined, model) + 5,
                        message_index=msg_idx,
                    )
                )
            elif role == "tool":
                tid = str(msg.get("tool_call_id") or "")
                tname = str(msg.get("name") or tool_id_to_name.get(tid) or "unknown_tool")
                h = short_hash(f"tool:{tname}:{tid}:{content_text}")
                message_signatures.append(h)
                segments.append(
                    ContextSegment(
                        category="tool_result",
                        label=f"tool:{tname}",
                        content_preview=preview_text(content_text),
                        content_hash=h,
                        char_count=len(content_text),
                        estimated_tokens=estimate_tokens(content_text, model) + 6,
                        tool_name=tname,
                        tool_call_id=tid or None,
                        message_index=msg_idx,
                        is_error=looks_like_error(content_text),
                    )
                )
            else:
                h = short_hash(f"{role}:{content_text}")
                message_signatures.append(h)
                segments.append(
                    ContextSegment(
                        category="user" if role == "user" else "other",
                        label=f"{role}[{msg_idx}]",
                        content_preview=preview_text(content_text),
                        content_hash=h,
                        char_count=len(content_text),
                        estimated_tokens=estimate_tokens(content_text, model) + 4,
                        message_index=msg_idx,
                    )
                )

        system_hash = short_hash("\n".join(system_parts)) if system_parts else ""
        assistant_text, tool_calls, usage, err_msg, raw_resp = _parse_chat_completions_response(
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
        provider="openai",
        endpoint=endpoint,
        model=model,
        stream=stream,
        status_code=status_code,
        segments=segments,
        message_signatures=message_signatures,
        system_hash=system_hash,
        tools_hash=tools_hash,
        tool_count=tool_count,
        assistant_text=assistant_text,
        tool_calls=tool_calls,
        usage=usage,
        error_message=err_msg,
        raw_request=req,
        raw_response=raw_resp,
    )
