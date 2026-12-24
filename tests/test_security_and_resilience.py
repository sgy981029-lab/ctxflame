"""Tests for local security hardening, keep-alive pooling, stream resilience, and custom pricing."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ctxflame.mcp_wrapper import _JsonRpcFrameParser
from ctxflame.pricing import lookup_price
from ctxflame.proxy import CtxFlameServer, ProxyConfig
from ctxflame.storage import TraceStore


async def _raw_http_exchange(host: str, port: int, raw_request: bytes) -> tuple[int, dict[str, str], bytes]:
    reader, writer = await asyncio.open_connection(host, port)
    try:
        writer.write(raw_request)
        await writer.drain()
        raw_resp = await reader.read()
    finally:
        writer.close()
        await writer.wait_closed()

    head, _, body = raw_resp.partition(b"\r\n\r\n")
    lines = head.decode("latin-1", errors="replace").splitlines()
    status = int(lines[0].split(" ", 2)[1]) if lines else 0
    headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return status, headers, body


class TestSecurityAndResilience(unittest.IsolatedAsyncioTestCase):
    async def test_dashboard_rejects_bad_host_cross_origin_and_options(self) -> None:
        store = TraceStore(":memory:")
        proxy = CtxFlameServer(store, ProxyConfig(host="127.0.0.1", port=0))
        await proxy.start()
        port = proxy.bound_port
        try:
            # 1. Valid local Host succeeds and does NOT emit wildcard CORS
            st, hdrs, _ = await _raw_http_exchange(
                "127.0.0.1",
                port,
                f"GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n".encode(),
            )
            self.assertEqual(st, 200)
            self.assertNotIn("access-control-allow-origin", hdrs)

            # 2. DNS rebinding / arbitrary Host is rejected with 403
            st_rebind, _, _ = await _raw_http_exchange(
                "127.0.0.1",
                port,
                b"GET /api/sessions HTTP/1.1\r\nHost: evil.attacker.example\r\nConnection: close\r\n\r\n",
            )
            self.assertEqual(st_rebind, 403)

            # 3. Cross-origin browser request is rejected with 403
            st_cors, _, _ = await _raw_http_exchange(
                "127.0.0.1",
                port,
                (
                    f"DELETE /api/sessions HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{port}\r\n"
                    f"Origin: https://evil.example\r\n"
                    f"Connection: close\r\n\r\n"
                ).encode(),
            )
            self.assertEqual(st_cors, 403)

            # 4. OPTIONS preflight is rejected with 405
            st_opt, _, _ = await _raw_http_exchange(
                "127.0.0.1",
                port,
                f"OPTIONS /api/sessions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n".encode(),
            )
            self.assertEqual(st_opt, 405)
        finally:
            await proxy.stop()
            store.close()

    async def test_replay_ignores_arbitrary_upstream_url_ssrf(self) -> None:
        trap_hits = 0

        async def _trap_server(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            nonlocal trap_hits
            trap_hits += 1
            await reader.read(1024)
            writer.close()
            await writer.wait_closed()

        async def _trusted_upstream(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            await reader.readline()
            cl = 0
            while True:
                ln = await reader.readline()
                if not ln or ln in (b"\r\n", b"\n"):
                    break
                if ln.lower().startswith(b"content-length:"):
                    cl = int(ln.split(b":", 1)[1].strip())
            if cl:
                await reader.readexactly(cl)
            payload = (
                b'{"id":"ok","model":"gpt-6-luna","choices":[{"index":0,'
                b'"message":{"role":"assistant","content":"from trusted"}}],'
                b'"usage":{"prompt_tokens":50,"completion_tokens":5}}'
            )
            writer.write(
                f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n".encode()
                + payload
            )
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        trap = await asyncio.start_server(_trap_server, "127.0.0.1", 0)
        trap_port = trap.sockets[0].getsockname()[1]
        trusted = await asyncio.start_server(_trusted_upstream, "127.0.0.1", 0)
        trusted_port = trusted.sockets[0].getsockname()[1]

        store = TraceStore(":memory:")
        from ctxflame.demo import seed_demo_traces

        seed_demo_traces(store)
        req_id = store.get_session_detail("demo_healthy_agent")["turns"][0]["id"]  # type: ignore[index]

        proxy = CtxFlameServer(
            store,
            ProxyConfig(
                host="127.0.0.1",
                port=0,
                openai_upstream=f"http://127.0.0.1:{trusted_port}",
            ),
        )
        await proxy.start()
        try:
            body = json.dumps(
                {
                    "request_id": req_id,
                    "mode": "live",
                    "upstream_url": f"http://127.0.0.1:{trap_port}",
                }
            ).encode()
            req = (
                f"POST /api/replay HTTP/1.1\r\nHost: 127.0.0.1:{proxy.bound_port}\r\n"
                f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode() + body
            st, _, resp_body = await _raw_http_exchange("127.0.0.1", proxy.bound_port, req)
            self.assertEqual(st, 200)
            self.assertEqual(trap_hits, 0)
            data = json.loads(resp_body)
            self.assertEqual(data["after"]["assistant_text"], "from trusted")
        finally:
            await proxy.stop()
            store.close()
            trap.close()
            await trap.wait_closed()
            trusted.close()
            await trusted.wait_closed()

    async def test_upstream_keep_alive_connection_reuse(self) -> None:
        upstream_conns = 0

        async def _keepalive_upstream(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            nonlocal upstream_conns
            upstream_conns += 1
            try:
                while True:
                    line = await reader.readline()
                    if not line:
                        break
                    cl = 0
                    while True:
                        h = await reader.readline()
                        if not h or h in (b"\r\n", b"\n"):
                            break
                        if h.lower().startswith(b"content-length:"):
                            cl = int(h.split(b":", 1)[1].strip())
                    if cl:
                        await reader.readexactly(cl)
                    payload = (
                        b'{"id":"ka","model":"gpt-6.2-sol","choices":[{"index":0,'
                        b'"message":{"role":"assistant","content":"ok"}}],'
                        b'"usage":{"prompt_tokens":20,"completion_tokens":2}}'
                    )
                    writer.write(
                        f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                        f"Content-Length: {len(payload)}\r\nConnection: keep-alive\r\n\r\n".encode()
                        + payload
                    )
                    await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        upstream = await asyncio.start_server(_keepalive_upstream, "127.0.0.1", 0)
        up_port = upstream.sockets[0].getsockname()[1]
        store = TraceStore(":memory:")
        proxy = CtxFlameServer(
            store,
            ProxyConfig(
                host="127.0.0.1",
                port=0,
                openai_upstream=f"http://127.0.0.1:{up_port}",
            ),
        )
        await proxy.start()
        try:
            body = json.dumps(
                {"model": "gpt-6.2-sol", "messages": [{"role": "user", "content": "ping"}]}
            ).encode()
            for _ in range(4):
                req = (
                    f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{proxy.bound_port}\r\n"
                    f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
                    f"Connection: close\r\n\r\n"
                ).encode() + body
                st, _, _ = await _raw_http_exchange("127.0.0.1", proxy.bound_port, req)
                self.assertEqual(st, 200)

            self.assertEqual(upstream_conns, 1)
            self.assertEqual(proxy._pool.connections_created, 1)
            self.assertGreaterEqual(proxy._pool.connections_reused, 3)
        finally:
            await proxy.stop()
            store.close()
            upstream.close()
            await upstream.wait_closed()

    async def test_mid_stream_upstream_abort_does_not_append_502_json(self) -> None:
        async def _flaky_upstream(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            await reader.readline()
            cl = 0
            while True:
                h = await reader.readline()
                if not h or h in (b"\r\n", b"\n"):
                    break
                if h.lower().startswith(b"content-length:"):
                    cl = int(h.split(b":", 1)[1].strip())
            if cl:
                await reader.readexactly(cl)
            # Send valid 200 headers + partial chunk, then abruptly drop mid-chunk
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n"
                b"10\r\ndata: partial"
            )
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        upstream = await asyncio.start_server(_flaky_upstream, "127.0.0.1", 0)
        up_port = upstream.sockets[0].getsockname()[1]
        store = TraceStore(":memory:")
        proxy = CtxFlameServer(
            store,
            ProxyConfig(
                host="127.0.0.1",
                port=0,
                openai_upstream=f"http://127.0.0.1:{up_port}",
            ),
        )
        await proxy.start()
        try:
            body = b'{"model":"gpt-6.2-sol","stream":true,"messages":[{"role":"user","content":"hi"}]}'
            req = (
                f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{proxy.bound_port}\r\n"
                f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode() + body
            st, _, raw_body = await _raw_http_exchange("127.0.0.1", proxy.bound_port, req)
            self.assertEqual(st, 200)
            self.assertNotIn(b"502 Bad Gateway", raw_body)
            self.assertNotIn(b"ctxflame proxy error", raw_body)
        finally:
            await proxy.stop()
            store.close()
            upstream.close()
            await upstream.wait_closed()

    async def test_ingest_failure_logs_and_increments_error_counter(self) -> None:
        store = TraceStore(":memory:")
        proxy = CtxFlameServer(store, ProxyConfig(host="127.0.0.1", port=0))
        try:
            with (
                patch.object(store, "record_turn", side_effect=RuntimeError("disk full")),
                self.assertLogs("ctxflame.proxy", level="ERROR") as cm,
            ):
                await proxy._ingest_captured_turn(
                    provider="openai",
                    endpoint="/v1/chat/completions",
                    status_code=200,
                    request_bytes=b'{"model":"gpt-6.2-sol","messages":[]}',
                    response_bytes=b"{}",
                    response_content_type="application/json",
                    ttft_ms=10.0,
                    latency_ms=20.0,
                    explicit_session_id=None,
                )
            self.assertEqual(proxy.ingest_error_count, 1)
            self.assertTrue(any("disk full" in msg for msg in cm.output))
        finally:
            store.close()


class TestFramingAndPricingOverrides(unittest.TestCase):
    def test_mcp_content_length_framing_parser(self) -> None:
        parser = _JsonRpcFrameParser()
        msg1 = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).encode()
        msg2 = json.dumps({"jsonrpc": "2.0", "id": 2, "result": {"ok": True}}).encode()
        wire = (
            f"Content-Length: {len(msg1)}\r\n\r\n".encode()
            + msg1
            + f"Content-Length: {len(msg2)}\r\n\r\n".encode()
            + msg2
        )
        # Feed in small arbitrary chunks to test incremental reassembly
        parsed: list[dict] = []
        for i in range(0, len(wire), 7):
            parsed.extend(parser.feed(wire[i : i + 7]))
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["id"], 1)
        self.assertEqual(parsed[1]["id"], 2)

    def test_custom_pricing_override_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pfile = Path(td) / "prices.json"
            pfile.write_text(
                json.dumps(
                    {
                        "my-custom-model": {
                            "input_per_m": 1.23,
                            "output_per_m": 4.56,
                            "cached_input_per_m": 0.12,
                        }
                    }
                ),
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"CTXFLAME_PRICING_FILE": str(pfile)}):
                price = lookup_price("my-custom-model-v2")
                self.assertAlmostEqual(price.input_per_m, 1.23)
                self.assertAlmostEqual(price.output_per_m, 4.56)
                self.assertAlmostEqual(price.cached_input_per_m, 0.12)


if __name__ == "__main__":
    unittest.main()
