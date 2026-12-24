"""Parser for Google Gemini native REST & SSE APIs (generateContent / streamGenerateContent)."""

from __future__ import annotations

import json
import re
from typing import Any

from ctxflame.models import ContextSegment, ParsedTurn, TokenUsage, ToolCallRecord
from ctxflame.parsers.base import (
    looks_like_error,
    parse_sse_events,
    preview_text,
    safe_json_loads,
    short_hash,
    stable_json,
)
from ctxflame.tokenizer import calibrate_segments, estimate_tokens

_GEMINI_MODEL_RE = re.compile(r"/models/([^:/?]+)")


def _extract_gemini_model(endpoint: str, req: dict[str, Any]) -> str:
    m = _GEMINI_MODEL_RE.search(endpoint)
    if m:
        return m.group(1)
    return str(req.get("model") or "gemini-4-neon")


def _extract_gemini_parts_text(parts: list[Any]) -> str:
    out: list[str] = []
    for p in parts:
        if isinstance(p, str):
            out.append(p)
        elif isinstance(p, dict):
            if "text" in p:
                prefix = "[thought] " if p.get("thought") else ""
                out.append(prefix + str(p["text"]))
            elif "functionCall" in p:
                fc = p["functionCall"] or {}
                out.append(f"{fc.get('name', 'tool')}({stable_json(fc.get('args', {}))})")
            elif "functionResponse" in p:
                fr = p["functionResponse"] or {}
                out.append(stable_json(fr.get("response", fr)))
            elif "inlineData" in p or "fileData" in p:
                out.append("[media]")
            else:
                out.append(stable_json(p))
    return "\n".join(x for x in out if x)


def _parse_gemini_response(
    response_bytes: bytes,
    content_type: str,
    endpoint: str,
    model: str,
) -> tuple[str, list[ToolCallRecord], TokenUsage, str | None, dict[str, Any] | str | None]:
    ct = (content_type or "").lower()
    is_sse = "text/event-stream" in ct or "streamgeneratecontent" in endpoint.lower()

    chunks: list[dict[str, Any]] = []
    if is_sse and response_bytes.lstrip().startswith((b"data:", b"event:")):
        for _, payload in parse_sse_events(response_bytes):
            try:
                obj = json.loads(payload)
                if isinstance(obj, dict):
                    chunks.append(obj)
            except Exception:
                continue
    else:
        try:
            decoded = json.loads(response_bytes.decode("utf-8", errors="replace"))
            if isinstance(decoded, list):
                chunks = [c for c in decoded if isinstance(c, dict)]
            elif isinstance(decoded, dict):
                chunks = [decoded]
        except Exception:
            raw_txt = response_bytes.decode("utf-8", errors="replace")[:1000]
            return "", [], TokenUsage(is_estimated=True), raw_txt or None, raw_txt

    if not chunks:
        raw_txt = response_bytes.decode("utf-8", errors="replace")[:1000]
        return "", [], TokenUsage(is_estimated=True), raw_txt or None, raw_txt

    text_parts: list[str] = []
    thought_parts: list[str] = []
    tool_calls: list[ToolCallRecord] = []
    usage = TokenUsage()
    err_msg: str | None = None

    for ch in chunks:
        if "error" in ch:
            err = ch["error"]
            err_msg = str(err.get("message") if isinstance(err, dict) else err)

        um = ch.get("usageMetadata")
        if isinstance(um, dict):
            usage.input_tokens = int(um.get("promptTokenCount") or usage.input_tokens)
            cand_tok = int(um.get("candidatesTokenCount") or 0)
            thoughts_tok = int(um.get("thoughtsTokenCount") or 0)
            total_tok = int(um.get("totalTokenCount") or 0)
            usage.reasoning_tokens = max(usage.reasoning_tokens, thoughts_tok)
            # Total output includes candidates + thoughts when billed separately
            if total_tok > usage.input_tokens and (cand_tok + thoughts_tok) <= total_tok - usage.input_tokens:
                usage.output_tokens = max(usage.output_tokens, total_tok - usage.input_tokens)
            else:
                usage.output_tokens = max(usage.output_tokens, cand_tok + thoughts_tok)
            usage.cached_input_tokens = max(
                usage.cached_input_tokens, int(um.get("cachedContentTokenCount") or 0)
            )

        for cand in ch.get("candidates") or []:
            if not isinstance(cand, dict):
                continue
            content = cand.get("content") or {}
            for p in content.get("parts") or []:
                if not isinstance(p, dict):
                    continue
                if "text" in p:
                    if p.get("thought"):
                        thought_parts.append(str(p["text"]))
                    else:
                        text_parts.append(str(p["text"]))
                elif "functionCall" in p:
                    fc = p["functionCall"] or {}
                    tname = str(fc.get("name") or "unknown_tool")
                    args = stable_json(fc.get("args") or {})
                    tool_calls.append(
                        ToolCallRecord(
                            id=str(fc.get("id") or f"gemini_fc_{len(tool_calls)}"),
                            name=tname,
                            arguments=args,
                            args_hash=short_hash(f"{tname}:{args}"),
                        )
                    )

    assistant_text = "".join(text_parts)
    if usage.reasoning_tokens == 0 and thought_parts:
        usage.reasoning_tokens = estimate_tokens("".join(thought_parts), model)
    if usage.output_tokens == 0 and (assistant_text or tool_calls or thought_parts):
        blob = assistant_text + "".join(thought_parts) + "".join(tc.name + tc.arguments for tc in tool_calls)
        usage.output_tokens = estimate_tokens(blob, model)
        usage.is_estimated = True

    raw_resp: dict[str, Any] | str = (
        chunks[-1] if len(chunks) == 1 else response_bytes.decode("utf-8", errors="replace")[:4000]
    )
    return assistant_text, tool_calls, usage, err_msg, raw_resp


def parse_gemini_turn(
    *,
    endpoint: str,
    status_code: int,
    request_bytes: bytes,
    response_bytes: bytes,
    response_content_type: str = "",
) -> ParsedTurn:
    """Parse a Google Gemini native generateContent / streamGenerateContent round-trip."""
    req = safe_json_loads(request_bytes)
    model = _extract_gemini_model(endpoint, req)
    stream = "streamgeneratecontent" in endpoint.lower()

    segments: list[ContextSegment] = []
    message_signatures: list[str] = []

    # 1. systemInstruction
    sys_obj = req.get("systemInstruction") or req.get("system_instruction")
    sys_text = ""
    if isinstance(sys_obj, dict):
        sys_text = _extract_gemini_parts_text(sys_obj.get("parts") or [])
    elif isinstance(sys_obj, str):
        sys_text = sys_obj

    system_hash = ""
    if sys_text:
        system_hash = short_hash(sys_text)
        message_signatures.append(short_hash(f"system:{sys_text}"))
        segments.append(
            ContextSegment(
                category="system",
                label="system_instruction",
                content_preview=preview_text(sys_text),
                content_hash=system_hash,
                char_count=len(sys_text),
                estimated_tokens=estimate_tokens(sys_text, model) + 6,
                message_index=-1,
            )
        )

    # 2. tools -> functionDeclarations
    tools = req.get("tools") or []
    decls: list[dict[str, Any]] = []
    for t in tools:
        if isinstance(t, dict):
            for fd in t.get("functionDeclarations") or t.get("function_declarations") or []:
                if isinstance(fd, dict):
                    decls.append(fd)
    tools_hash = short_hash(stable_json(decls)) if decls else ""
    for idx, fd in enumerate(decls):
        tname = str(fd.get("name") or f"tool_{idx}")
        tjson = stable_json(fd)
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

    # 3. contents array
    for msg_idx, item in enumerate(req.get("contents") or []):
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "user")
        parts = item.get("parts") or []
        other_parts: list[Any] = []
        fn_calls: list[str] = []

        for p in parts:
            if isinstance(p, dict) and "functionResponse" in p:
                fr = p["functionResponse"] or {}
                tname = str(fr.get("name") or "unknown_tool")
                rtext = stable_json(fr.get("response", fr))
                h = short_hash(f"fn_resp:{tname}:{rtext}")
                message_signatures.append(h)
                segments.append(
                    ContextSegment(
                        category="tool_result",
                        label=f"tool:{tname}",
                        content_preview=preview_text(rtext),
                        content_hash=h,
                        char_count=len(rtext),
                        estimated_tokens=estimate_tokens(rtext, model) + 6,
                        tool_name=tname,
                        message_index=msg_idx,
                        is_error=looks_like_error(rtext),
                    )
                )
            elif isinstance(p, dict) and "functionCall" in p:
                fc = p["functionCall"] or {}
                tname = str(fc.get("name") or "unknown_tool")
                fn_calls.append(f"{tname}({stable_json(fc.get('args', {}))})")
            else:
                other_parts.append(p)

        combined = "\n".join(x for x in [_extract_gemini_parts_text(other_parts), *fn_calls] if x)
        if combined:
            cat = "assistant" if role == "model" else "user"
            h = short_hash(f"{cat}:{combined}")
            message_signatures.append(h)
            label = (
                f"model→{','.join(c.split('(', 1)[0] for c in fn_calls[:2])}"
                if fn_calls
                else f"{cat}[{msg_idx}]"
            )
            segments.append(
                ContextSegment(
                    category=cat,
                    label=label,
                    content_preview=preview_text(combined),
                    content_hash=h,
                    char_count=len(combined),
                    estimated_tokens=estimate_tokens(combined, model) + 4,
                    message_index=msg_idx,
                )
            )

    assistant_text, tool_calls, usage, err_msg, raw_resp = _parse_gemini_response(
        response_bytes=response_bytes,
        content_type=response_content_type,
        endpoint=endpoint,
        model=model,
    )

    if usage.input_tokens == 0 and segments:
        usage.input_tokens = sum(s.estimated_tokens for s in segments)
        usage.is_estimated = True

    calibrate_segments(segments, usage.input_tokens)

    return ParsedTurn(
        provider="gemini",
        endpoint=endpoint,
        model=model,
        stream=stream,
        status_code=status_code,
        segments=segments,
        message_signatures=message_signatures,
        system_hash=system_hash,
        tools_hash=tools_hash,
        tool_count=len(decls),
        assistant_text=assistant_text,
        tool_calls=tool_calls,
        usage=usage,
        error_message=err_msg,
        raw_request=req,
        raw_response=raw_resp,
    )
