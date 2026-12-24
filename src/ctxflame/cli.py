"""Command-line interface for ctxflame (start, demo, wrap, check, export, sessions, report)."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import webbrowser
from pathlib import Path

from ctxflame import __version__
from ctxflame.check import GateConfig, evaluate_sessions_gate, format_gate_result
from ctxflame.demo import seed_demo_traces
from ctxflame.exporter import export_standalone_html
from ctxflame.mcp_wrapper import wrap_mcp_stdio
from ctxflame.proxy import CtxFlameServer, ProxyConfig
from ctxflame.storage import DEFAULT_DB_PATH, TraceStore


def _print_banner(
    host: str, port: int, openai_up: str, anthropic_up: str, gemini_up: str, db_path: str
) -> None:
    url = f"http://{host}:{port}"
    print(
        f"""
  🔥 ctxflame v{__version__} — Local Agent Traffic Inspector & Context Flamegraph
  ─────────────────────────────────────────────────────────────────────────────
  Dashboard UI       : {url}
  OpenAI Proxy Base  : {url}/v1   → {openai_up}
  Anthropic Base     : {url}      → {anthropic_up}
  Gemini Base        : {url}      → {gemini_up}
  SQLite Trace DB    : {db_path}

  Quick Start (point your agent/SDK to ctxflame):
    export OPENAI_BASE_URL="{url}/v1"
    export ANTHROPIC_BASE_URL="{url}"
    export GEMINI_API_BASE_URL="{url}"

  Wrap any stdio MCP Server:
    ctxflame wrap --name my-mcp -- python my_mcp_server.py

  Live traffic tail enabled (use --quiet to silence). Press Ctrl+C to stop.
"""
    )


async def _run_server(args: argparse.Namespace) -> int:
    store = TraceStore(args.db)
    if args.demo:
        seed_demo_traces(store)

    config = ProxyConfig(
        host=args.host,
        port=args.port,
        openai_upstream=args.openai_upstream,
        anthropic_upstream=args.anthropic_upstream,
        gemini_upstream=args.gemini_upstream,
        live_tail=not getattr(args, "quiet", False),
    )
    server = CtxFlameServer(store, config)
    await server.start()
    actual_port = server.bound_port
    _print_banner(
        args.host,
        actual_port,
        config.openai_upstream,
        config.anthropic_upstream,
        config.gemini_upstream,
        str(args.db),
    )

    if args.open:
        webbrowser.open(f"http://{args.host}:{actual_port}")

    try:
        while True:
            await asyncio.sleep(3600)
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("\nShutting down ctxflame...")
    finally:
        await server.stop()
        store.close()
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    store = TraceStore(args.db)
    try:
        sid = args.session_id
        if not sid:
            sessions = store.list_sessions(limit=1)
            if not sessions:
                print("No sessions recorded yet. Run `ctxflame demo` to try with sample traces.", file=sys.stderr)
                return 1
            sid = sessions[0]["id"]
        md = store.export_markdown_report(sid)
        if md is None:
            print(f"Session not found: {sid}", file=sys.stderr)
            return 1
        if args.output:
            Path(args.output).write_text(md, encoding="utf-8")
            print(f"Report written to {args.output}")
        else:
            print(md)
        return 0
    finally:
        store.close()


def _cmd_export(args: argparse.Namespace) -> int:
    store = TraceStore(args.db)
    try:
        if args.format == "markdown":
            return _cmd_report(args)

        sid = None if args.all else args.session_id
        if not args.all and not sid:
            sessions = store.list_sessions(limit=1)
            if not sessions:
                print("No sessions recorded yet.", file=sys.stderr)
                return 1
            sid = sessions[0]["id"]

        html = export_standalone_html(store, session_id=sid, include_all_sessions=args.all)
        out_path = Path(args.output or (f"ctxflame-{'all' if args.all else sid}.html"))
        out_path.write_text(html, encoding="utf-8")
        print(f"Standalone interactive HTML report written to {out_path} ({len(html):,} bytes)")
        return 0
    finally:
        store.close()


def _cmd_check(args: argparse.Namespace) -> int:
    store = TraceStore(args.db)
    try:
        cfg = GateConfig(
            max_cost_usd=args.max_cost,
            max_tokens=args.max_tokens,
            max_turns=args.max_turns,
            min_cache_hit_pct=args.min_cache_hit,
            fail_on=args.fail_on,
        )
        session_ids = [args.session] if args.session else None
        result = evaluate_sessions_gate(
            store, session_ids=session_ids, check_all=args.all, config=cfg
        )
        print(format_gate_result(result, fmt=args.format))
        return 0 if result.passed else 1
    finally:
        store.close()


def _cmd_sessions(args: argparse.Namespace) -> int:
    store = TraceStore(args.db)
    try:
        sessions = store.list_sessions(limit=args.limit)
        if not sessions:
            print("No sessions recorded.")
            return 0
        print(
            f"{'SESSION ID':<22} {'PROVIDER':<10} {'MODEL':<24} {'TURNS':>5} "
            f"{'TOKENS':>10} {'THINK':>7} {'COST':>10} {'ALERTS':>6}"
        )
        print("-" * 103)
        for s in sessions:
            tot = int(s["total_input_tokens"]) + int(s["total_output_tokens"])
            think = int(s.get("total_reasoning_tokens") or 0)
            print(
                f"{s['id']:<22} {s['provider']:<10} {s['model'][:23]:<24} "
                f"{s['turn_count']:>5} {tot:>10,} {think:>7,} ${s['total_cost_usd']:>9.5f} {s['alert_count']:>6}"
            )
        return 0
    finally:
        store.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ctxflame",
        description="Zero-setup local LLM & Agent traffic inspector with cumulative context flamegraphs.",
    )
    parser.add_argument("--version", action="version", version=f"ctxflame {__version__}")

    sub = parser.add_subparsers(dest="command")

    # start
    p_start = sub.add_parser("start", help="Start local reverse proxy, Live Tail, and interactive Web dashboard")
    p_start.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_start.add_argument("--port", type=int, default=8787, help="Bind port (default: 8787)")
    p_start.add_argument(
        "--openai-upstream",
        default=os.environ.get("CTXFLAME_OPENAI_UPSTREAM", "https://api.openai.com"),
        help="Upstream OpenAI-compatible base URL (supports DeepSeek, Ollama, vLLM, etc.)",
    )
    p_start.add_argument(
        "--anthropic-upstream",
        default=os.environ.get("CTXFLAME_ANTHROPIC_UPSTREAM", "https://api.anthropic.com"),
        help="Upstream Anthropic base URL",
    )
    p_start.add_argument(
        "--gemini-upstream",
        default=os.environ.get("CTXFLAME_GEMINI_UPSTREAM", "https://generativelanguage.googleapis.com"),
        help="Upstream Google Gemini base URL",
    )
    p_start.add_argument("--db", default=str(DEFAULT_DB_PATH), help="Path to SQLite trace database")
    p_start.add_argument("--demo", action="store_true", help="Pre-populate realistic demo agent sessions")
    p_start.add_argument("--open", action="store_true", help="Automatically open the dashboard in your browser")
    p_start.add_argument("--quiet", action="store_true", help="Disable terminal colorized live tail logs")

    # demo
    p_demo = sub.add_parser("demo", help="Start ctxflame pre-loaded with 4 realistic demo sessions + MCP calls")
    p_demo.add_argument("--host", default="127.0.0.1")
    p_demo.add_argument("--port", type=int, default=8787)
    p_demo.add_argument("--db", default=str(DEFAULT_DB_PATH))
    p_demo.add_argument("--open", action="store_true")
    p_demo.add_argument("--quiet", action="store_true")

    # wrap (MCP stdio)
    p_wrap = sub.add_parser("wrap", help="Transparently wrap any stdio MCP server to trace JSON-RPC tool calls")
    p_wrap.add_argument("--name", default=None, help="Logical MCP server name (default: binary stem)")
    p_wrap.add_argument("--db", default=str(DEFAULT_DB_PATH), help="Path to SQLite trace database")
    p_wrap.add_argument(
        "--notify-url",
        default="http://127.0.0.1:8787",
        help="Running ctxflame dashboard URL to notify via SSE (set empty to disable)",
    )
    p_wrap.add_argument("cmd", nargs=argparse.REMAINDER, help="MCP server command (prefix with `--`)")

    # check (CI/CD gate)
    p_check = sub.add_parser("check", help="CI/CD cost, token budget, and anomaly gate (exits non-zero on failure)")
    p_check.add_argument("--session", default=None, help="Specific session ID to evaluate (default: latest)")
    p_check.add_argument("--all", action="store_true", help="Evaluate all sessions in the database")
    p_check.add_argument("--max-cost", type=float, default=None, help="Maximum allowed USD cost per session")
    p_check.add_argument("--max-tokens", type=int, default=None, help="Maximum allowed total tokens per session")
    p_check.add_argument("--max-turns", type=int, default=None, help="Maximum allowed turns per session")
    p_check.add_argument("--min-cache-hit", type=float, default=None, help="Minimum prompt cache hit %% (multi-turn)")
    p_check.add_argument(
        "--fail-on",
        choices=["critical", "warning", "any", "none"],
        default="critical",
        help="Diagnostic severity threshold that fails the gate (default: critical)",
    )
    p_check.add_argument("--format", choices=["text", "markdown", "json"], default="text")
    p_check.add_argument("--db", default=str(DEFAULT_DB_PATH))

    # export (standalone HTML / Markdown)
    p_exp = sub.add_parser(
        "export",
        help="Export a self-contained offline HTML interactive flamegraph (GitHub Pages ready)",
    )
    p_exp.add_argument("session_id", nargs="?", default=None, help="Session ID (defaults to latest)")
    p_exp.add_argument(
        "--all",
        action="store_true",
        help="Bundle all sessions into one interactive offline showcase HTML",
    )
    p_exp.add_argument("--format", choices=["html", "markdown"], default="html")
    p_exp.add_argument("-o", "--output", default=None, help="Output file path")
    p_exp.add_argument("--db", default=str(DEFAULT_DB_PATH))

    # sessions
    p_sess = sub.add_parser("sessions", help="List captured agent sessions in the terminal")
    p_sess.add_argument("--db", default=str(DEFAULT_DB_PATH))
    p_sess.add_argument("--limit", type=int, default=20)

    # report
    p_rep = sub.add_parser("report", help="Export a GitHub-ready Markdown audit report for a session")
    p_rep.add_argument("session_id", nargs="?", default=None, help="Session ID (defaults to latest session)")
    p_rep.add_argument("-o", "--output", default=None, help="Write Markdown output to file")
    p_rep.add_argument("--db", default=str(DEFAULT_DB_PATH))

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        args = parser.parse_args(["start"])

    if args.command == "demo":
        args.demo = True
        args.openai_upstream = os.environ.get("CTXFLAME_OPENAI_UPSTREAM", "https://api.openai.com")
        args.anthropic_upstream = os.environ.get("CTXFLAME_ANTHROPIC_UPSTREAM", "https://api.anthropic.com")
        args.gemini_upstream = os.environ.get("CTXFLAME_GEMINI_UPSTREAM", "https://generativelanguage.googleapis.com")
        return asyncio.run(_run_server(args))

    if args.command == "start":
        return asyncio.run(_run_server(args))

    if args.command == "wrap":
        cmd = list(args.cmd)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        return asyncio.run(
            wrap_mcp_stdio(
                command=cmd,
                server_name=args.name,
                db_path=args.db,
                notify_url=args.notify_url or None,
            )
        )

    if args.command == "check":
        return _cmd_check(args)

    if args.command == "export":
        return _cmd_export(args)

    if args.command == "sessions":
        return _cmd_sessions(args)

    if args.command == "report":
        return _cmd_report(args)

    parser.print_help()
    return 0
