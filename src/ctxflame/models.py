"""Core domain data structures for ctxflame."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class ContextSegment:
    """A logical slice of an LLM request's input context."""

    category: str  # system | tool_schema | user | assistant | tool_result | other
    label: str  # e.g. "system_prompt", "tool:search_codebase", "turn_2:read_file"
    content_preview: str
    content_hash: str
    char_count: int
    estimated_tokens: int
    calibrated_tokens: int = 0
    tool_name: str | None = None
    tool_call_id: str | None = None
    message_index: int = -1
    is_error: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ToolCallRecord:
    """A tool invocation requested by the model in a response."""

    id: str
    name: str
    arguments: str
    args_hash: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TokenUsage:
    """Token consumption, reasoning, and cache breakdown for a single LLM turn."""

    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cache_creation_tokens: int = 0
    reasoning_tokens: int = 0
    is_estimated: bool = False

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def cache_hit_ratio(self) -> float:
        if self.input_tokens <= 0:
            return 0.0
        return min(1.0, self.cached_input_tokens / self.input_tokens)

    @property
    def reasoning_ratio(self) -> float:
        if self.output_tokens <= 0:
            return 0.0
        return min(1.0, self.reasoning_tokens / self.output_tokens)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["total_tokens"] = self.total_tokens
        d["cache_hit_ratio"] = round(self.cache_hit_ratio, 4)
        d["reasoning_ratio"] = round(self.reasoning_ratio, 4)
        return d


@dataclass(slots=True)
class ParsedTurn:
    """Normalized representation of a single LLM API request/response round-trip."""

    provider: str  # openai | anthropic | gemini
    endpoint: str
    model: str
    stream: bool
    status_code: int
    segments: list[ContextSegment]
    message_signatures: list[str]
    system_hash: str
    tools_hash: str
    tool_count: int
    assistant_text: str
    tool_calls: list[ToolCallRecord]
    usage: TokenUsage
    error_message: str | None = None
    raw_request: dict[str, Any] = field(default_factory=dict)
    raw_response: dict[str, Any] | str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "endpoint": self.endpoint,
            "model": self.model,
            "stream": self.stream,
            "status_code": self.status_code,
            "segments": [s.to_dict() for s in self.segments],
            "message_signatures": self.message_signatures,
            "system_hash": self.system_hash,
            "tools_hash": self.tools_hash,
            "tool_count": self.tool_count,
            "assistant_text": self.assistant_text,
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
            "usage": self.usage.to_dict(),
            "error_message": self.error_message,
        }


@dataclass(slots=True)
class DiagnosticFinding:
    """An automated anomaly / inefficiency finding detected by the diagnostic engine."""

    rule_id: str  # TOOL_LOOP | CONTEXT_BLOAT | CACHE_BUST | SCHEMA_OVERHEAD | RETRY_STORM | REASONING_OVERKILL
    severity: str  # critical | warning | info
    title: str
    summary: str
    recommendation: str
    turn_index: int | None = None
    request_id: str | None = None
    wasted_tokens: int = 0
    estimated_savings_usd: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class McpCallRecord:
    """A single JSON-RPC call intercepted by `ctxflame wrap` on an MCP stdio server."""

    server_name: str
    method: str  # tools/call | tools/list | resources/read | prompts/get | etc.
    tool_name: str
    rpc_id: str
    arguments_preview: str
    result_preview: str
    result_chars: int
    result_tokens: int
    duration_ms: float
    is_error: bool = False
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
