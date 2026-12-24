"""Shared utilities for LLM request/response parsing."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def short_hash(text: str) -> str:
    """Deterministic 16-char SHA256 digest for prefix/content matching."""
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


def stable_json(obj: Any) -> str:
    """Serialize any JSON-compatible value deterministically."""
    try:
        return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except Exception:
        return str(obj)


def preview_text(text: str, limit: int = 240) -> str:
    """Compact preview suitable for UI tooltips and diagnostics."""
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 1] + "…"


def flatten_content(content: Any) -> str:
    """Extract plain text representation from string or multimodal content blocks."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                btype = item.get("type", "")
                if btype == "text":
                    parts.append(str(item.get("text", "")))
                elif btype == "thinking":
                    parts.append(f"[thinking] {item.get('thinking', '')}")
                elif btype == "tool_use":
                    parts.append(
                        f"[tool_use:{item.get('name', 'unknown')}] {stable_json(item.get('input', {}))}"
                    )
                elif btype == "tool_result":
                    parts.append(flatten_content(item.get("content", "")))
                elif btype in ("image_url", "image"):
                    parts.append("[image]")
                else:
                    parts.append(stable_json(item))
            else:
                parts.append(str(item))
        return "\n".join(p for p in parts if p)
    if isinstance(content, dict):
        return stable_json(content)
    return str(content)


def looks_like_error(text: str) -> bool:
    """Heuristic detection for tool outputs containing errors/exceptions."""
    if not text:
        return False
    low = text[:1500].lower()
    markers = (
        "traceback (most recent call last)",
        '"error":',
        '"error" :',
        "error:",
        "exception:",
        "syntaxerror",
        "operationalerror",
        "permission denied",
        "command failed",
        "timed out",
        "exit code 1",
        "status code 4",
        "status code 5",
    )
    return any(m in low for m in markers)


def parse_sse_events(raw_bytes: bytes) -> list[tuple[str | None, str]]:
    """Parse Server-Sent Events (SSE) payload into `(event_name, data_str)` tuples."""
    text = raw_bytes.decode("utf-8", errors="replace")
    events: list[tuple[str | None, str]] = []
    event_name: str | None = None
    data_lines: list[str] = []

    for line in text.splitlines():
        if line == "":
            if data_lines:
                events.append((event_name, "\n".join(data_lines)))
                event_name = None
                data_lines = []
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip())

    if data_lines:
        events.append((event_name, "\n".join(data_lines)))
    return events


def safe_json_loads(raw_bytes: bytes) -> dict[str, Any]:
    """Decode JSON body safely, returning empty dict on failure."""
    if not raw_bytes:
        return {}
    try:
        data = json.loads(raw_bytes.decode("utf-8", errors="replace"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}
