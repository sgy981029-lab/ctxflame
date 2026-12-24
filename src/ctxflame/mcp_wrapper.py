"""Transparent MCP stdio JSON-RPC 2.0 wrapper (`ctxflame wrap -- <mcp-server-cmd>`).

Intercepts newline-delimited JSON-RPC AND LSP Content-Length framed stdio traffic
between an MCP Host/Agent and an MCP Server subprocess with zero protocol interference,
recording execution latency, payload token footprint, and errors into ctxflame SQLite.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from ctxflame.models import McpCallRecord
from ctxflame.parsers.base import flatten_content, preview_text, stable_json
from ctxflame.storage import DEFAULT_DB_PATH, TraceStore
from ctxflame.tokenizer import estimate_tokens


class _JsonRpcFrameParser:
    """Incremental parser supporting both newline-delimited JSON-RPC and Content-Length framing."""

    def __init__(self) -> None:
        self._buf = bytearray()

    def feed(self, chunk: bytes) -> list[dict[str, Any]]:
        self._buf.extend(chunk)
        messages: list[dict[str, Any]] = []

        while self._buf:
            # Skip leading whitespace/newlines
            stripped_idx = 0
            while stripped_idx < len(self._buf) and self._buf[stripped_idx] in (10, 13, 32, 9):
                stripped_idx += 1
            if stripped_idx:
                del self._buf[:stripped_idx]
            if not self._buf:
                break

            # Case 1: LSP-style Content-Length header framing
            if self._buf[:15].lower().startswith(b"content-length:"):
                sep = self._buf.find(b"\r\n\r\n")
                sep_len = 4
                if sep == -1:
                    sep = self._buf.find(b"\n\n")
                    sep_len = 2
                if sep == -1:
                    break  # Wait for complete headers
                header_text = bytes(self._buf[:sep]).decode("latin-1", errors="replace")
                content_len = 0
                for line in header_text.splitlines():
                    if line.lower().startswith("content-length:"):
                        try:
                            content_len = int(line.split(":", 1)[1].strip())
                        except ValueError:
                            content_len = 0
                body_start = sep + sep_len
                if len(self._buf) < body_start + content_len:
                    break  # Wait for full payload
                payload = bytes(self._buf[body_start : body_start + content_len])
                del self._buf[: body_start + content_len]
                self._try_append_json(payload, messages)
                continue

            # Case 2: Newline-delimited JSON-RPC (standard MCP stdio transport)
            nl = self._buf.find(b"\n")
            if nl == -1:
                # Could be a single complete JSON line at EOF; wait for newline unless flushed
                break
            line_bytes = bytes(self._buf[:nl]).strip()
            del self._buf[: nl + 1]
            if line_bytes:
                self._try_append_json(line_bytes, messages)

        return messages

    def flush(self) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        rem = bytes(self._buf).strip()
        self._buf.clear()
        if rem:
            self._try_append_json(rem, messages)
        return messages

    @staticmethod
    def _try_append_json(raw: bytes, out: list[dict[str, Any]]) -> None:
        try:
            obj = json.loads(raw.decode("utf-8", errors="replace"))
            if isinstance(obj, dict):
                out.append(obj)
            elif isinstance(obj, list):
                for item in obj:
                    if isinstance(item, dict):
                        out.append(item)
        except Exception:
            pass


class McpTrafficTracker:
    """Correlates JSON-RPC requests with responses to measure tool latency and payload size."""

    def __init__(
        self,
        *,
        server_name: str,
        store: TraceStore,
        notify_url: str | None = None,
    ) -> None:
        self.server_name = server_name
        self.store = store
        self.notify_url = notify_url.rstrip("/") if notify_url else None
        self._pending: dict[str, dict[str, Any]] = {}

    def on_client_message(self, msg: dict[str, Any]) -> None:
        rpc_id = msg.get("id")
        method = msg.get("method")
        if rpc_id is None or not method:
            return
        params = msg.get("params") or {}
        tool_name = str(params.get("name") or method) if method == "tools/call" else str(method)
        args_obj = params.get("arguments", params) if method == "tools/call" else params
        self._pending[str(rpc_id)] = {
            "method": str(method),
            "tool_name": tool_name,
            "arguments_preview": preview_text(stable_json(args_obj), limit=240),
            "t_start": time.perf_counter(),
        }

    def on_server_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        rpc_id = msg.get("id")
        if rpc_id is None:
            return None
        pending = self._pending.pop(str(rpc_id), None)
        if pending is None:
            return None

        duration_ms = (time.perf_counter() - pending["t_start"]) * 1000.0
        is_error = False
        err_msg: str | None = None
        result_text = ""

        if "error" in msg and msg["error"] is not None:
            is_error = True
            err = msg["error"]
            err_msg = str(err.get("message") if isinstance(err, dict) else err)
            result_text = stable_json(err)
        else:
            res = msg.get("result")
            if isinstance(res, dict):
                if res.get("isError"):
                    is_error = True
                if "content" in res:
                    result_text = flatten_content(res.get("content"))
                else:
                    result_text = stable_json(res)
                if is_error and not err_msg:
                    err_msg = preview_text(result_text, limit=200)
            else:
                result_text = stable_json(res)

        rec = McpCallRecord(
            server_name=self.server_name,
            method=pending["method"],
            tool_name=pending["tool_name"],
            rpc_id=str(rpc_id),
            arguments_preview=pending["arguments_preview"],
            result_preview=preview_text(result_text, limit=260),
            result_chars=len(result_text),
            result_tokens=estimate_tokens(result_text),
            duration_ms=duration_ms,
            is_error=is_error,
            error_message=err_msg,
        )
        saved = self.store.record_mcp_call(rec)
        if self.notify_url:
            self._notify_dashboard(saved)
        return saved

    def _notify_dashboard(self, payload: dict[str, Any]) -> None:
        try:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            req = urllib.request.Request(
                f"{self.notify_url}/api/mcp/notify",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=0.4):
                pass
        except Exception:
            pass


async def run_mcp_subprocess_bridge(
    *,
    command: list[str],
    server_name: str,
    store: TraceStore,
    client_input: asyncio.StreamReader,
    client_output: Any,
    notify_url: str | None = None,
) -> int:
    """Spawn MCP server command and transparently proxy stdio while tapping JSON-RPC frames."""
    proc = await asyncio.create_subprocess_exec(
        *command,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=sys.stderr,
    )
    assert proc.stdin is not None and proc.stdout is not None

    tracker = McpTrafficTracker(server_name=server_name, store=store, notify_url=notify_url)
    c2s_parser = _JsonRpcFrameParser()
    s2c_parser = _JsonRpcFrameParser()

    async def _pump_client_to_server() -> None:
        try:
            while True:
                chunk = await client_input.read(65536)
                if not chunk:
                    break
                proc.stdin.write(chunk)
                await proc.stdin.drain()
                for msg in c2s_parser.feed(chunk):
                    tracker.on_client_message(msg)
            for msg in c2s_parser.flush():
                tracker.on_client_message(msg)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass

    async def _pump_server_to_client() -> None:
        try:
            while True:
                chunk = await proc.stdout.read(65536)
                if not chunk:
                    break
                if hasattr(client_output, "buffer"):
                    client_output.buffer.write(chunk)
                    client_output.buffer.flush()
                else:
                    client_output.write(chunk)
                    if hasattr(client_output, "drain"):
                        await client_output.drain()
                    elif hasattr(client_output, "flush"):
                        client_output.flush()
                for msg in s2c_parser.feed(chunk):
                    await asyncio.to_thread(tracker.on_server_message, msg)
            for msg in s2c_parser.flush():
                await asyncio.to_thread(tracker.on_server_message, msg)
        except (BrokenPipeError, ConnectionResetError):
            pass

    await asyncio.gather(_pump_client_to_server(), _pump_server_to_client())
    return await proc.wait()


async def wrap_mcp_stdio(
    *,
    command: list[str],
    server_name: str | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
    notify_url: str | None = "http://127.0.0.1:8787",
) -> int:
    """CLI entrypoint wrapper connecting process stdin/stdout to a wrapped MCP Server subprocess."""
    if not command:
        print("Error: specify an MCP server command after `--`", file=sys.stderr)
        return 2
    name = server_name or Path(command[0]).stem
    store = TraceStore(db_path)

    # Read sys.stdin.buffer in a worker thread so it works cleanly on Windows and POSIX alike.
    reader = asyncio.StreamReader()
    loop = asyncio.get_running_loop()

    def _stdin_thread() -> None:
        stdin_buf = sys.stdin.buffer
        try:
            while True:
                data = stdin_buf.read1(65536) if hasattr(stdin_buf, "read1") else stdin_buf.read(65536)
                if not data:
                    break
                loop.call_soon_threadsafe(reader.feed_data, data)
        except Exception:
            pass
        finally:
            loop.call_soon_threadsafe(reader.feed_eof)

    stdin_task = asyncio.create_task(asyncio.to_thread(_stdin_thread))
    try:
        rc = await run_mcp_subprocess_bridge(
            command=command,
            server_name=name,
            store=store,
            client_input=reader,
            client_output=sys.stdout,
            notify_url=notify_url,
        )
        return rc
    finally:
        stdin_task.cancel()
        store.close()
