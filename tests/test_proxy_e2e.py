"""End-to-end tests: real asyncio streaming proxy + local mock LLM upstream + Dashboard APIs."""

from __future__ import annotations

import asyncio
import json
import unittest
import urllib.request

from ctxflame.proxy import CtxFlameServer, ProxyConfig
from ctxflame.storage import TraceStore


async def _mock_upstream_handler(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter
) -> None:
    try:
        line = await reader.readline()
        if not line:
            return
        parts = line.decode("latin-1").strip().split(" ")
        path = parts[1] if len(parts) > 1 else "/"
        headers: dict[str, str] = {}
        while True:
            h = await reader.readline()
            if not h or h in (b"\r\n", b"\n"):
                break
            if b":" in h:
                k, v = h.split(b":", 1)
                headers[k.decode("latin-1").strip().lower()] = v.decode("latin-1").strip()
        cl = int(headers.get("content-length", "0"))
        body = await reader.readexactly(cl) if cl > 0 else b""
        req = json.loads(body.decode("utf-8")) if body else {}

        if path.startswith("/v1/messages"):
            resp = json.dumps(
                {
                    "id": "msg_mock_1",
                    "type": "message",
                    "role": "assistant",
                    "model": req.get("model", "claude-sonnet-5-6"),
                    "content": [{"type": "text", "text": "Anthropic mock reply"}],
                    "usage": {"input_tokens": 120, "cache_read_input_tokens": 60, "output_tokens": 18},
                }
            ).encode("utf-8")
            head = (
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(resp)}\r\n"
                "Connection: close\r\n\r\n"
            ).encode("latin-1")
            writer.write(head + resp)
            await writer.drain()
            return

        if req.get("stream"):
            # True HTTP/1.1 chunked SSE streaming response
            head = (
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Transfer-Encoding: chunked\r\n"
                "Connection: close\r\n\r\n"
            ).encode("latin-1")
            writer.write(head)
            await writer.drain()
            chunks = [
                b'data: {"id":"cmpl_1","choices":[{"delta":{"content":"Hello "}}]}\n\n',
                b'data: {"id":"cmpl_1","choices":[{"delta":{"content":"streaming!"}}]}\n\n',
                (
                    b'data: {"id":"cmpl_1","choices":[],"usage":{"prompt_tokens":210,'
                    b'"completion_tokens":12,"prompt_tokens_details":{"cached_tokens":100}}}\n\n'
                ),
                b"data: [DONE]\n\n",
            ]
            for ch in chunks:
                writer.write(f"{len(ch):x}\r\n".encode("ascii") + ch + b"\r\n")
                await writer.drain()
                await asyncio.sleep(0.005)
            writer.write(b"0\r\n\r\n")
            await writer.drain()
        else:
            resp = json.dumps(
                {
                    "id": "cmpl_2",
                    "model": req.get("model", "gpt-6.2-sol"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Non-stream reply"}}],
                    "usage": {"prompt_tokens": 180, "completion_tokens": 15},
                }
            ).encode("utf-8")
            head = (
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(resp)}\r\n"
                "Connection: close\r\n\r\n"
            ).encode("latin-1")
            writer.write(head + resp)
            await writer.drain()
    finally:
        writer.close()
        await writer.wait_closed()


def _http_call(
    url: str,
    method: str = "GET",
    body: dict | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, bytes]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = {"Content-Type": "application/json"} if body is not None else {}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status, resp.read()


class TestProxyEndToEnd(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.upstream = await asyncio.start_server(_mock_upstream_handler, "127.0.0.1", 0)
        up_port = self.upstream.sockets[0].getsockname()[1]
        self.store = TraceStore(":memory:")
        self.proxy = CtxFlameServer(
            self.store,
            ProxyConfig(
                host="127.0.0.1",
                port=0,
                openai_upstream=f"http://127.0.0.1:{up_port}",
                anthropic_upstream=f"http://127.0.0.1:{up_port}",
            ),
        )
        await self.proxy.start()
        self.base_url = f"http://127.0.0.1:{self.proxy.bound_port}"

    async def asyncTearDown(self) -> None:
        await self.proxy.stop()
        self.store.close()
        self.upstream.close()
        await self.upstream.wait_closed()

    async def test_streaming_openai_and_anthropic_passthrough_and_dashboard_api(self) -> None:
        # 1. OpenAI SSE streaming turn
        status, raw_sse = await asyncio.to_thread(
            _http_call,
            f"{self.base_url}/v1/chat/completions",
            "POST",
            {
                "model": "gpt-6.2-sol",
                "stream": True,
                "messages": [
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": "Say hi"},
                ],
            },
        )
        self.assertEqual(status, 200)
        self.assertIn(b"Hello ", raw_sse)
        self.assertIn(b"streaming!", raw_sse)
        self.assertIn(b"[DONE]", raw_sse)

        # 2. Anthropic Messages API turn
        status2, raw_anth = await asyncio.to_thread(
            _http_call,
            f"{self.base_url}/v1/messages",
            "POST",
            {
                "model": "claude-sonnet-5-6",
                "max_tokens": 256,
                "system": "Be concise.",
                "messages": [{"role": "user", "content": "Ping"}],
            },
            {"anthropic-version": "2023-06-01"},
        )
        self.assertEqual(status2, 200)
        self.assertIn(b"Anthropic mock reply", raw_anth)

        # Allow background ingestion tasks to finish
        await asyncio.sleep(0.08)

        # 3. Verify Dashboard UI + REST APIs
        st_ui, ui_html = await asyncio.to_thread(_http_call, f"{self.base_url}/")
        self.assertEqual(st_ui, 200)
        self.assertIn(b"ctxflame", ui_html)

        st_ov, ov_bytes = await asyncio.to_thread(_http_call, f"{self.base_url}/api/overview")
        self.assertEqual(st_ov, 200)
        ov = json.loads(ov_bytes)
        self.assertEqual(ov["stats"]["session_count"], 2)
        self.assertEqual(ov["stats"]["total_requests"], 2)
        self.assertEqual(ov["stats"]["total_input_tokens"], 210 + 180)

        # 4. Verify live Replay endpoint against mock upstream
        st_sess, sess_bytes = await asyncio.to_thread(_http_call, f"{self.base_url}/api/sessions")
        self.assertEqual(st_sess, 200)
        sessions = json.loads(sess_bytes)["sessions"]
        sid = sessions[0]["id"]

        st_det, det_bytes = await asyncio.to_thread(_http_call, f"{self.base_url}/api/sessions/{sid}")
        self.assertEqual(st_det, 200)
        req_id = json.loads(det_bytes)["turns"][0]["id"]

        st_rep, rep_bytes = await asyncio.to_thread(
            _http_call,
            f"{self.base_url}/api/replay",
            "POST",
            {"request_id": req_id, "model_override": "gpt-6-luna", "mode": "live"},
        )
        self.assertEqual(st_rep, 200)
        rep = json.loads(rep_bytes)
        self.assertEqual(rep["mode"], "live")
        self.assertEqual(rep["after"]["status_code"], 200)


if __name__ == "__main__":
    unittest.main()
