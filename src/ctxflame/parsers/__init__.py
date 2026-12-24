"""Protocol parser registry and auto-detection (OpenAI Chat & Responses, Anthropic, Gemini)."""

from __future__ import annotations

from typing import Any

from ctxflame.models import ParsedTurn
from ctxflame.parsers.anthropic import parse_anthropic_turn
from ctxflame.parsers.gemini import parse_gemini_turn
from ctxflame.parsers.openai import parse_openai_turn


def detect_provider(path: str, headers: dict[str, str], req_body: dict[str, Any] | None = None) -> str:
    """Detect whether a request targets Gemini, Anthropic, or OpenAI-compatible API."""
    low_headers = {k.lower(): v for k, v in headers.items()}
    low_path = path.lower().split("?", 1)[0]

    if (
        ":generatecontent" in low_path
        or ":streamgeneratecontent" in low_path
        or "x-goog-api-key" in low_headers
        or (req_body and "contents" in req_body and "messages" not in req_body and "input" not in req_body)
    ):
        return "gemini"
    if "anthropic-version" in low_headers or ("x-api-key" in low_headers and "/messages" in low_path):
        return "anthropic"
    if low_path.endswith("/messages") or "/v1/messages" in low_path:
        return "anthropic"
    if req_body and "max_tokens" in req_body and isinstance(req_body.get("system"), (str, list)):
        if not any(m.get("role") == "system" for m in req_body.get("messages", []) if isinstance(m, dict)):
            return "anthropic"
    return "openai"


def parse_turn(
    *,
    provider: str,
    endpoint: str,
    status_code: int,
    request_bytes: bytes,
    response_bytes: bytes,
    response_content_type: str = "",
) -> ParsedTurn:
    """Dispatch request/response pair to the appropriate provider parser."""
    if provider == "gemini":
        return parse_gemini_turn(
            endpoint=endpoint,
            status_code=status_code,
            request_bytes=request_bytes,
            response_bytes=response_bytes,
            response_content_type=response_content_type,
        )
    if provider == "anthropic":
        return parse_anthropic_turn(
            endpoint=endpoint,
            status_code=status_code,
            request_bytes=request_bytes,
            response_bytes=response_bytes,
            response_content_type=response_content_type,
        )
    return parse_openai_turn(
        endpoint=endpoint,
        status_code=status_code,
        request_bytes=request_bytes,
        response_bytes=response_bytes,
        response_content_type=response_content_type,
    )
