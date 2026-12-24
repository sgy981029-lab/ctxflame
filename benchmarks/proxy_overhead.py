"""Benchmark measuring ctxflame streaming proxy passthrough latency overhead (p50/p95/p99)."""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ctxflame.proxy import CtxFlameServer, ProxyConfig  # noqa: E402
from ctxflame.storage import TraceStore  # noqa: E402


async def _fast_mock_upstream(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        await reader.readline()
        cl = 0
        while True:
            line = await reader.readline()
            if not line or line in (b"\r\n", b"\n"):
                break
            if line.lower().startswith(b"content-length:"):
                cl = int(line.split(b":", 1)[1].strip())
        if cl:
            await reader.readexactly(cl)

        payload = (
            b'{"id":"bench","model":"gpt-4o","choices":[{"index":0,'
            b'"message":{"role":"assistant","content":"ok"}}],'
            b'"usage":{"prompt_tokens":320,"completion_tokens":8}}'
        )
        resp = (
            f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n"
        ).encode("latin-1") + payload
        writer.write(resp)
        await writer.drain()
    finally:
        writer.close()
        await writer.wait_closed()


async def _single_post(host: str, port: int, body: bytes) -> float:
    t0 = time.perf_counter()
    reader, writer = await asyncio.open_connection(host, port)
    try:
        req = (
            f"POST /v1/chat/completions HTTP/1.1\r\nHost: {host}:{port}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n"
        ).encode("latin-1") + body
        writer.write(req)
        await writer.drain()
        await reader.read()
        return (time.perf_counter() - t0) * 1000.0
    finally:
        writer.close()
        await writer.wait_closed()


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


async def run_benchmark(num_requests: int) -> None:
    upstream = await asyncio.start_server(_fast_mock_upstream, "127.0.0.1", 0)
    up_port = upstream.sockets[0].getsockname()[1]

    store = TraceStore(":memory:")
    proxy = CtxFlameServer(
        store,
        ProxyConfig(
            host="127.0.0.1",
            port=0,
            openai_upstream=f"http://127.0.0.1:{up_port}",
            anthropic_upstream=f"http://127.0.0.1:{up_port}",
        ),
    )
    await proxy.start()
    px_port = proxy.bound_port

    sample_body = json.dumps(
        {
            "model": "gpt-6.2-sol",
            "messages": [
                {"role": "system", "content": "You are a benchmark assistant."},
                {"role": "user", "content": "Return ok." * 20},
            ],
        }
    ).encode("utf-8")

    try:
        # Warmup
        for _ in range(10):
            await _single_post("127.0.0.1", up_port, sample_body)
            await _single_post("127.0.0.1", px_port, sample_body)

        direct_ms = [await _single_post("127.0.0.1", up_port, sample_body) for _ in range(num_requests)]
        proxied_ms = [await _single_post("127.0.0.1", px_port, sample_body) for _ in range(num_requests)]

        # Wait for async ingestion tasks
        await asyncio.sleep(0.1)

        d_p50, d_p95, d_p99 = _percentile(direct_ms, 50), _percentile(direct_ms, 95), _percentile(direct_ms, 99)
        p_p50, p_p95, p_p99 = _percentile(proxied_ms, 50), _percentile(proxied_ms, 95), _percentile(proxied_ms, 99)

        print(f"\nctxflame Streaming Proxy Overhead Benchmark ({num_requests} requests)\n")
        print("| Metric | Direct Upstream | Via ctxflame Proxy | Overhead |")
        print("|---|---:|---:|---:|")
        print(f"| p50 latency | {d_p50:.2f} ms | {p_p50:.2f} ms | +{max(0.0, p_p50 - d_p50):.2f} ms |")
        print(f"| p95 latency | {d_p95:.2f} ms | {p_p95:.2f} ms | +{max(0.0, p_p95 - d_p95):.2f} ms |")
        print(f"| p99 latency | {d_p99:.2f} ms | {p_p99:.2f} ms | +{max(0.0, p_p99 - d_p99):.2f} ms |")
        d_mean = statistics.mean(direct_ms)
        p_mean = statistics.mean(proxied_ms)
        print(
            f"| mean latency | {d_mean:.2f} ms | {p_mean:.2f} ms | "
            f"+{max(0.0, p_mean - d_mean):.2f} ms |"
        )
    finally:
        await proxy.stop()
        store.close()
        upstream.close()
        await upstream.wait_closed()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ctxflame proxy latency overhead.")
    parser.add_argument("--requests", type=int, default=200)
    args = parser.parse_args()
    asyncio.run(run_benchmark(args.requests))


if __name__ == "__main__":
    main()
