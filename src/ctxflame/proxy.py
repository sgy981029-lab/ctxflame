"""Zero-dependency asyncio streaming HTTP/HTTPS reverse proxy + Dashboard API + Live Tail."""

from __future__ import annotations

import asyncio
import gzip
import json
import ssl
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from ctxflame.exporter import export_standalone_html
from ctxflame.parsers import detect_provider, parse_turn
from ctxflame.replay import execute_replay
from ctxflame.storage import TraceStore

UI_INDEX_PATH = Path(__file__).parent / "ui" / "index.html"

HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "proxy-connection",
}

# ANSI color helpers for terminal Live Tail
_C_RESET = "\033[0m"
_C_DIM = "\033[90m"
_C_BOLD = "\033[1m"
_C_CYAN = "\033[96m"
_C_GREEN = "\033[92m"
_C_YELLOW = "\033[93m"
_C_RED = "\033[91m"
_C_MAGENTA = "\033[95m"
_C_BLUE = "\033[94m"


def format_live_tail_line(summary: dict[str, Any], *, color: bool = True) -> str:
    """Format a single captured turn as a compact colorized terminal log line."""
    ts = datetime.now().strftime("%H:%M:%S")
    prov = str(summary.get("provider") or "openai").upper()
    model = str(summary.get("model") or "unknown")
    in_tok = int(summary.get("input_tokens") or 0)
    out_tok = int(summary.get("output_tokens") or 0)
    cached = int(summary.get("cached_input_tokens") or 0)
    reasoning = int(summary.get("reasoning_tokens") or 0)
    ttft = float(summary.get("ttft_ms") or 0.0)
    cost = float(summary.get("cost_usd") or 0.0)
    turn_idx = int(summary.get("turn_index") or 1)
    sid = str(summary.get("session_id") or "")[:14]
    cache_pct = round(cached / in_tok * 100.0) if in_tok > 0 else 0
    rules: list[str] = summary.get("alert_rules") or []
    crit_rules: list[str] = summary.get("critical_rules") or []

    think_part = f" (think:{reasoning:,})" if reasoning > 0 else ""
    alert_part = ""
    if rules:
        alert_part = f"  ALERT[{','.join(rules)}]"

    if not color:
        return (
            f"[{ts}] {prov:<9} {model:<20} {sid}#T{turn_idx} "
            f"{in_tok:,}→{out_tok:,}{think_part} cache:{cache_pct}% ttft:{ttft:.0f}ms ${cost:.5f}{alert_part}"
        )

    prov_color = _C_CYAN if prov == "OPENAI" else (_C_YELLOW if prov == "ANTHROPIC" else _C_BLUE)
    alert_str = ""
    if rules:
        acolor = _C_RED if crit_rules else _C_YELLOW
        alert_str = f"  {acolor}{_C_BOLD}⚠ {','.join(rules)}{_C_RESET}"
    return (
        f"{_C_DIM}[{ts}]{_C_RESET} {prov_color}{prov:<9}{_C_RESET} "
        f"{_C_BOLD}{model:<20}{_C_RESET} {_C_DIM}{sid}#T{turn_idx}{_C_RESET} "
        f"{in_tok:,}→{out_tok:,}{_C_MAGENTA}{think_part}{_C_RESET} "
        f"{_C_GREEN}cache:{cache_pct}%{_C_RESET} {_C_DIM}ttft:{ttft:.0f}ms{_C_RESET} "
        f"${cost:.5f}{alert_str}"
    )


@dataclass(slots=True)
class ProxyConfig:
    host: str = "127.0.0.1"
    port: int = 8787
    openai_upstream: str = "https://api.openai.com"
    anthropic_upstream: str = "https://api.anthropic.com"
    gemini_upstream: str = "https://generativelanguage.googleapis.com"
    connect_timeout: float = 15.0
    read_timeout: float = 300.0
    live_tail: bool = False


def _parse_headers(raw_lines: list[bytes]) -> list[tuple[str, str]]:
    headers: list[tuple[str, str]] = []
    for line in raw_lines:
        if b":" not in line:
            continue
        k, v = line.split(b":", 1)
        headers.append((k.decode("latin-1").strip(), v.decode("latin-1").strip()))
    return headers


def _header_dict(headers: list[tuple[str, str]]) -> dict[str, str]:
    return {k.lower(): v for k, v in headers}


async def _read_http_head(reader: asyncio.StreamReader) -> tuple[str, list[tuple[str, str]]] | None:
    try:
        start_line = await reader.readline()
    except (ConnectionResetError, BrokenPipeError):
        return None
    if not start_line:
        return None
    first = start_line.decode("latin-1").strip()
    if not first:
        return None

    raw_headers: list[bytes] = []
    while True:
        line = await reader.readline()
        if not line or line in (b"\r\n", b"\n"):
            break
        raw_headers.append(line.rstrip(b"\r\n"))
    return first, _parse_headers(raw_headers)


async def _read_chunked_body(reader: asyncio.StreamReader) -> bytes:
    buf = bytearray()
    while True:
        size_line = await reader.readline()
        if not size_line:
            break
        size_str = size_line.split(b";", 1)[0].strip()
        if not size_str:
            continue
        chunk_len = int(size_str, 16)
        if chunk_len == 0:
            while True:
                trailer = await reader.readline()
                if not trailer or trailer in (b"\r\n", b"\n"):
                    break
            break
        chunk = await reader.readexactly(chunk_len)
        buf.extend(chunk)
        await reader.readline()
    return bytes(buf)


async def _read_http_body(reader: asyncio.StreamReader, headers: dict[str, str]) -> bytes:
    if "chunked" in headers.get("transfer-encoding", "").lower():
        return await _read_chunked_body(reader)
    cl_raw = headers.get("content-length")
    if cl_raw:
        length = max(0, int(cl_raw))
        return await reader.readexactly(length) if length > 0 else b""
    return b""


async def _write_json_response(
    writer: asyncio.StreamWriter,
    payload: Any,
    status: int = 200,
    reason: str = "OK",
) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    head = (
        f"HTTP/1.1 {status} {reason}\r\n"
        f"Content-Type: application/json; charset=utf-8\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Cache-Control: no-store\r\n"
        f"Access-Control-Allow-Origin: *\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("latin-1")
    writer.write(head + body)
    await writer.drain()


async def _write_text_response(
    writer: asyncio.StreamWriter,
    text: str,
    *,
    content_type: str = "text/plain; charset=utf-8",
    status: int = 200,
    reason: str = "OK",
) -> None:
    body = text.encode("utf-8")
    head = (
        f"HTTP/1.1 {status} {reason}\r\n"
        f"Content-Type: {content_type}\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Cache-Control: no-store\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("latin-1")
    writer.write(head + body)
    await writer.drain()


class CtxFlameServer:
    """Combined async streaming LLM reverse proxy and interactive Dashboard API server."""

    def __init__(self, store: TraceStore, config: ProxyConfig | None = None) -> None:
        self.store = store
        self.config = config or ProxyConfig()
        self._server: asyncio.AbstractServer | None = None
        self._sse_subscribers: set[asyncio.Queue[str]] = set()
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    @property
    def bound_port(self) -> int:
        if self._server and self._server.sockets:
            return int(self._server.sockets[0].getsockname()[1])
        return self.config.port

    async def start(self) -> None:
        self._server = await asyncio.start_server(
            self._handle_client,
            host=self.config.host,
            port=self.config.port,
            limit=16 * 1024 * 1024,
        )

    async def stop(self) -> None:
        if self._bg_tasks:
            await asyncio.gather(*list(self._bg_tasks), return_exceptions=True)
        for q in list(self._sse_subscribers):
            q.put_nowait("event: shutdown\ndata: {}\n\n")
        if self._server:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    def broadcast_event(self, event_name: str, data: dict[str, Any]) -> None:
        msg = f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
        for q in list(self._sse_subscribers):
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:
                pass

    def _spawn_bg(self, coro: Any) -> None:
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    def _load_ui_html(self) -> str:
        if UI_INDEX_PATH.exists():
            return UI_INDEX_PATH.read_text(encoding="utf-8")
        return "<html><body><h1>ctxflame UI not found</h1></body></html>"

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            head = await _read_http_head(reader)
            if head is None:
                return
            request_line, headers = head
            parts = request_line.split(" ")
            if len(parts) < 2:
                await _write_text_response(writer, "Bad Request", status=400, reason="Bad Request")
                return
            method, raw_target = parts[0].upper(), parts[1]
            hdict = _header_dict(headers)
            body = await _read_http_body(reader, hdict)

            split = urlsplit(raw_target)
            path = split.path or "/"
            query = parse_qs(split.query)

            if method == "OPTIONS":
                resp = (
                    "HTTP/1.1 204 No Content\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n"
                    "Access-Control-Allow-Headers: *\r\n"
                    "Connection: close\r\n\r\n"
                ).encode("latin-1")
                writer.write(resp)
                await writer.drain()
                return

            if path in ("/", "/ui", "/ui/") or path.startswith("/__ctxflame/") or path.startswith("/api/"):
                await self._handle_internal(method, path, query, body, writer)
                return

            await self._handle_proxy(method, raw_target, headers, hdict, body, writer)
        except Exception as exc:
            try:
                await _write_json_response(
                    writer, {"error": f"ctxflame proxy error: {exc}"}, status=502, reason="Bad Gateway"
                )
            except Exception:
                pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def _handle_internal(
        self,
        method: str,
        path: str,
        query: dict[str, list[str]],
        body: bytes,
        writer: asyncio.StreamWriter,
    ) -> None:
        if path in ("/", "/ui", "/ui/"):
            await _write_text_response(
                writer, self._load_ui_html(), content_type="text/html; charset=utf-8"
            )
            return

        if path == "/api/health":
            await _write_json_response(
                writer,
                {
                    "status": "ok",
                    "port": self.bound_port,
                    "openai_upstream": self.config.openai_upstream,
                    "anthropic_upstream": self.config.anthropic_upstream,
                    "gemini_upstream": self.config.gemini_upstream,
                },
            )
            return

        if path == "/api/events" and method == "GET":
            await self._handle_sse_stream(writer)
            return

        if path == "/api/overview" and method == "GET":
            await _write_json_response(
                writer,
                {
                    "stats": self.store.get_overview_stats(),
                    "config": {
                        "host": self.config.host,
                        "port": self.bound_port,
                        "openai_upstream": self.config.openai_upstream,
                        "anthropic_upstream": self.config.anthropic_upstream,
                        "gemini_upstream": self.config.gemini_upstream,
                    },
                },
            )
            return

        if path == "/api/mcp" and method == "GET":
            await _write_json_response(writer, self.store.get_mcp_summary())
            return

        if path == "/api/mcp/notify" and method == "POST":
            payload = json.loads(body.decode("utf-8") or "{}")
            self.broadcast_event("mcp_captured", payload)
            await _write_json_response(writer, {"ok": True})
            return

        if path == "/api/compare" and method == "GET":
            sid_a = (query.get("a") or [""])[0]
            sid_b = (query.get("b") or [""])[0]
            if not sid_a or not sid_b:
                await _write_json_response(writer, {"error": "Provide ?a=<sid>&b=<sid>"}, status=400, reason="Bad Request")
                return
            cmp_res = self.store.compare_sessions(sid_a, sid_b)
            if cmp_res is None:
                await _write_json_response(writer, {"error": "Session(s) not found"}, status=404, reason="Not Found")
            else:
                await _write_json_response(writer, cmp_res)
            return

        if path == "/api/sessions" and method == "GET":
            limit = int(query.get("limit", ["50"])[0])
            await _write_json_response(writer, {"sessions": self.store.list_sessions(limit=limit)})
            return

        if path == "/api/sessions" and method == "DELETE":
            self.store.clear_all()
            self.broadcast_event("cleared", {})
            await _write_json_response(writer, {"cleared": True})
            return

        if path.startswith("/api/sessions/") and method == "GET":
            rest = path[len("/api/sessions/") :]
            if rest.endswith("/report"):
                sid = rest[: -len("/report")].strip("/")
                md = self.store.export_markdown_report(sid)
                if md is None:
                    await _write_json_response(writer, {"error": "Session not found"}, status=404, reason="Not Found")
                else:
                    await _write_text_response(writer, md, content_type="text/markdown; charset=utf-8")
                return
            if rest.endswith("/export.html"):
                sid = rest[: -len("/export.html")].strip("/")
                include_all = sid == "all"
                html = await asyncio.to_thread(
                    export_standalone_html,
                    self.store,
                    session_id=None if include_all else sid,
                    include_all_sessions=include_all,
                )
                await _write_text_response(writer, html, content_type="text/html; charset=utf-8")
                return
            sid = rest.strip("/")
            detail = self.store.get_session_detail(sid)
            if detail is None:
                await _write_json_response(writer, {"error": "Session not found"}, status=404, reason="Not Found")
            else:
                await _write_json_response(writer, detail)
            return

        if path.startswith("/api/requests/") and method == "GET":
            rid = path[len("/api/requests/") :].strip("/")
            detail = self.store.get_request_detail(rid)
            if detail is None:
                await _write_json_response(writer, {"error": "Request not found"}, status=404, reason="Not Found")
            else:
                await _write_json_response(writer, detail)
            return

        if path == "/api/replay" and method == "POST":
            payload = json.loads(body.decode("utf-8") or "{}")
            req_id = str(payload.get("request_id") or "")
            turn = self.store.get_request_detail(req_id)
            if turn is None:
                await _write_json_response(writer, {"error": "Request not found"}, status=404, reason="Not Found")
                return

            session_detail = self.store.get_session_detail(turn["session_id"])
            remaining_turns = 1
            used_tools: list[str] = []
            if session_detail:
                turns = session_detail["turns"]
                remaining_turns = max(1, len(turns) - int(turn["turn_index"]) + 1)
                used_set: set[str] = set()
                for t in turns:
                    for tc in t.get("tool_calls") or []:
                        if tc.get("name"):
                            used_set.add(str(tc["name"]))
                used_tools = sorted(used_set)

            provider = str(turn.get("provider") or "openai")
            default_upstream = (
                self.config.anthropic_upstream
                if provider == "anthropic"
                else (self.config.gemini_upstream if provider == "gemini" else self.config.openai_upstream)
            )
            result = await asyncio.to_thread(
                execute_replay,
                original_turn=turn,
                remaining_turns_in_session=remaining_turns,
                model_override=payload.get("model_override"),
                system_prompt_override=payload.get("system_prompt_override"),
                truncate_tool_results_chars=payload.get("truncate_tool_results_chars"),
                prune_unused_tools=bool(payload.get("prune_unused_tools", False)),
                used_tool_names=used_tools,
                mode=str(payload.get("mode") or "simulate"),
                upstream_url=payload.get("upstream_url") or default_upstream,
                api_key=payload.get("api_key"),
            )
            await _write_json_response(writer, result)
            return

        if path == "/api/demo/load" and method == "POST":
            from ctxflame.demo import seed_demo_traces

            summary = await asyncio.to_thread(seed_demo_traces, self.store)
            self.broadcast_event("demo_loaded", summary)
            await _write_json_response(writer, summary)
            return

        await _write_json_response(writer, {"error": f"Unknown route: {path}"}, status=404, reason="Not Found")

    async def _handle_sse_stream(self, writer: asyncio.StreamWriter) -> None:
        head = (
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: keep-alive\r\n"
            "Access-Control-Allow-Origin: *\r\n\r\n"
        ).encode("latin-1")
        writer.write(head)
        writer.write(b": connected to ctxflame live stream\n\n")
        await writer.drain()

        queue: asyncio.Queue[str] = asyncio.Queue(maxsize=64)
        self._sse_subscribers.add(queue)
        try:
            while True:
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=20.0)
                    writer.write(msg.encode("utf-8"))
                    await writer.drain()
                    if "event: shutdown" in msg:
                        break
                except asyncio.TimeoutError:
                    writer.write(b": heartbeat\n\n")
                    await writer.drain()
        except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
            pass
        finally:
            self._sse_subscribers.discard(queue)

    def _resolve_upstream(self, path: str, hdict: dict[str, str], req_json: dict[str, Any]) -> tuple[str, str]:
        provider = detect_provider(path, hdict, req_json)
        override = hdict.get("x-ctxflame-target")
        if override:
            return provider, override.rstrip("/")
        if provider == "gemini":
            return provider, self.config.gemini_upstream.rstrip("/")
        if provider == "anthropic":
            return provider, self.config.anthropic_upstream.rstrip("/")
        return provider, self.config.openai_upstream.rstrip("/")

    async def _handle_proxy(
        self,
        method: str,
        raw_target: str,
        headers: list[tuple[str, str]],
        hdict: dict[str, str],
        body: bytes,
        client_writer: asyncio.StreamWriter,
    ) -> None:
        t_start = time.perf_counter()
        try:
            req_json = json.loads(body.decode("utf-8")) if body else {}
            if not isinstance(req_json, dict):
                req_json = {}
        except Exception:
            req_json = {}

        provider, upstream_base = self._resolve_upstream(raw_target, hdict, req_json)
        parsed_up = urlsplit(upstream_base)
        scheme = parsed_up.scheme or "https"
        up_host = parsed_up.hostname or "127.0.0.1"
        up_port = parsed_up.port or (443 if scheme == "https" else 80)
        base_path = parsed_up.path.rstrip("/")

        target_path = raw_target
        if base_path and target_path.startswith(base_path + "/"):
            full_path = target_path
        else:
            full_path = base_path + (target_path if target_path.startswith("/") else "/" + target_path)

        ssl_ctx = ssl.create_default_context() if scheme == "https" else None
        up_reader, up_writer = await asyncio.wait_for(
            asyncio.open_connection(up_host, up_port, ssl=ssl_ctx, server_hostname=up_host if ssl_ctx else None),
            timeout=self.config.connect_timeout,
        )

        response_buf = bytearray()
        status_code = 502
        resp_content_type = ""
        resp_content_encoding = ""
        ttft_ms = 0.0

        try:
            host_header = f"{up_host}:{up_port}" if (parsed_up.port is not None) else up_host
            out_lines = [f"{method} {full_path} HTTP/1.1", f"Host: {host_header}"]
            for k, v in headers:
                kl = k.lower()
                if kl in HOP_BY_HOP_HEADERS or kl in ("host", "content-length", "x-ctxflame-target", "x-ctxflame-session"):
                    continue
                out_lines.append(f"{k}: {v}")
            out_lines.append(f"Content-Length: {len(body)}")
            out_lines.append("Connection: close")
            out_lines.append("")
            out_lines.append("")
            up_writer.write("\r\n".join(out_lines).encode("latin-1") + body)
            await up_writer.drain()

            up_head = await asyncio.wait_for(_read_http_head(up_reader), timeout=self.config.read_timeout)
            if up_head is None:
                await _write_json_response(
                    client_writer, {"error": "Empty response from upstream"}, status=502, reason="Bad Gateway"
                )
                return

            status_line, resp_headers = up_head
            status_parts = status_line.split(" ", 2)
            status_code = int(status_parts[1]) if len(status_parts) >= 2 and status_parts[1].isdigit() else 200
            resp_hdict = _header_dict(resp_headers)
            resp_content_type = resp_hdict.get("content-type", "")
            resp_content_encoding = resp_hdict.get("content-encoding", "").lower()
            is_chunked = "chunked" in resp_hdict.get("transfer-encoding", "").lower()

            fwd_lines = [status_line]
            for k, v in resp_headers:
                kl = k.lower()
                if kl in ("connection", "keep-alive", "proxy-connection"):
                    continue
                fwd_lines.append(f"{k}: {v}")
            fwd_lines.append("Connection: close")
            fwd_lines.append("")
            fwd_lines.append("")
            client_writer.write("\r\n".join(fwd_lines).encode("latin-1"))
            await client_writer.drain()

            first_byte_seen = False

            def _mark_ttft() -> None:
                nonlocal first_byte_seen, ttft_ms
                if not first_byte_seen:
                    first_byte_seen = True
                    ttft_ms = (time.perf_counter() - t_start) * 1000.0

            if is_chunked:
                while True:
                    size_line = await up_reader.readline()
                    if not size_line:
                        break
                    client_writer.write(size_line)
                    size_str = size_line.split(b";", 1)[0].strip()
                    if not size_str:
                        await client_writer.drain()
                        continue
                    chunk_len = int(size_str, 16)
                    if chunk_len == 0:
                        while True:
                            trailer = await up_reader.readline()
                            if not trailer:
                                break
                            client_writer.write(trailer)
                            if trailer in (b"\r\n", b"\n"):
                                break
                        await client_writer.drain()
                        break
                    chunk = await up_reader.readexactly(chunk_len)
                    crlf = await up_reader.readline()
                    _mark_ttft()
                    response_buf.extend(chunk)
                    client_writer.write(chunk + crlf)
                    await client_writer.drain()
            elif "content-length" in resp_hdict:
                remaining = max(0, int(resp_hdict["content-length"]))
                while remaining > 0:
                    chunk = await up_reader.read(min(65536, remaining))
                    if not chunk:
                        break
                    _mark_ttft()
                    response_buf.extend(chunk)
                    client_writer.write(chunk)
                    await client_writer.drain()
                    remaining -= len(chunk)
            else:
                while True:
                    chunk = await up_reader.read(65536)
                    if not chunk:
                        break
                    _mark_ttft()
                    response_buf.extend(chunk)
                    client_writer.write(chunk)
                    await client_writer.drain()
        finally:
            try:
                up_writer.close()
                await up_writer.wait_closed()
            except Exception:
                pass

        latency_ms = (time.perf_counter() - t_start) * 1000.0
        if ttft_ms <= 0:
            ttft_ms = latency_ms

        raw_resp_bytes = bytes(response_buf)
        if "gzip" in resp_content_encoding and raw_resp_bytes:
            try:
                raw_resp_bytes = gzip.decompress(raw_resp_bytes)
            except Exception:
                pass

        explicit_sid = hdict.get("x-ctxflame-session")
        self._spawn_bg(
            self._ingest_captured_turn(
                provider=provider,
                endpoint=urlsplit(raw_target).path,
                status_code=status_code,
                request_bytes=body,
                response_bytes=raw_resp_bytes,
                response_content_type=resp_content_type,
                ttft_ms=ttft_ms,
                latency_ms=latency_ms,
                explicit_session_id=explicit_sid,
            )
        )

    async def _ingest_captured_turn(
        self,
        *,
        provider: str,
        endpoint: str,
        status_code: int,
        request_bytes: bytes,
        response_bytes: bytes,
        response_content_type: str,
        ttft_ms: float,
        latency_ms: float,
        explicit_session_id: str | None,
    ) -> None:
        try:
            def _parse_and_store() -> dict[str, Any]:
                parsed = parse_turn(
                    provider=provider,
                    endpoint=endpoint,
                    status_code=status_code,
                    request_bytes=request_bytes,
                    response_bytes=response_bytes,
                    response_content_type=response_content_type,
                )
                return self.store.record_turn(
                    parsed,
                    ttft_ms=ttft_ms,
                    latency_ms=latency_ms,
                    explicit_session_id=explicit_session_id,
                )

            summary = await asyncio.to_thread(_parse_and_store)
            if self.config.live_tail:
                print(format_live_tail_line(summary, color=sys.stdout.isatty()), flush=True)
            self.broadcast_event("turn_captured", summary)
        except Exception:
            pass
