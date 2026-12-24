"""Reproducible real-agent A/B Case Study harness routed through ctxflame.

Runs a real multi-turn tool-use coding agent against this repository in two modes:
  1. `naive`:     untruncated grep output, dynamic timestamp in system prompt, 10 tools attached
  2. `optimized`: truncated tool output, stable system prompt prefix, 3 relevant tools only

Both runs route real LLM API traffic through a local `ctxflame` proxy and print the
resulting side-by-side comparison table (tokens, estimated cost, cache hit, diagnostics).

Usage examples:
  # OpenAI
  export OPENAI_API_KEY="sk-..."
  python examples/real_agent_case_study.py --upstream https://api.openai.com --model gpt-4o-mini

  # DeepSeek
  export OPENAI_API_KEY="sk-..."
  python examples/real_agent_case_study.py --upstream https://api.deepseek.com --model deepseek-chat

  # Local Ollama (no API key needed)
  python examples/real_agent_case_study.py \
    --upstream http://127.0.0.1:11434 --model qwen2.5:7b --api-key ollama
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ctxflame.check import GateConfig, evaluate_sessions_gate  # noqa: E402
from ctxflame.proxy import CtxFlameServer, ProxyConfig  # noqa: E402
from ctxflame.storage import TraceStore  # noqa: E402

TASK_PROMPT = (
    "Inspect this repository to find where `ctxflame` validates the local HTTP `Host` header "
    "and rejects cross-origin browser requests. Use the provided tools to verify the exact file "
    "path, method names, and HTTP status codes, then answer concisely in 3-4 sentences."
)


def _tool_list_files(subdir: str = "src") -> str:
    base = (REPO_ROOT / subdir).resolve()
    if not base.exists() or not str(base).startswith(str(REPO_ROOT)):
        return f"Error: invalid path {subdir}"
    files = sorted(str(p.relative_to(REPO_ROOT)) for p in base.rglob("*.py"))
    return "\n".join(files)


def _tool_grep_repo(query: str, *, max_chars: int | None = None) -> str:
    matches: list[str] = []
    q = query.lower()
    for p in sorted((REPO_ROOT / "src").rglob("*.py")):
        rel = p.relative_to(REPO_ROOT)
        for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if q in line.lower():
                matches.append(f"{rel}:{lineno}: {line.strip()}")
    if not matches:
        return f"No matches for '{query}'."
    if max_chars is None:
        # Naive mode: also dumps surrounding file context + full file inventory
        header = f"Found {len(matches)} matches for '{query}':\n"
        full_dump = header + "\n".join(matches)
        # Attach full source of first matched file (typical unpaginated tool bug)
        first_rel = matches[0].split(":", 1)[0]
        first_path = REPO_ROOT / first_rel
        if first_path.is_file():
            full_dump += f"\n\n--- Full file dump of {first_rel} ---\n"
            full_dump += first_path.read_text(encoding="utf-8")
        return full_dump

    # Optimized mode: bounded compact snippet
    out = f"Found {len(matches)} matches (showing top 15):\n" + "\n".join(matches[:15])
    if len(out) > max_chars:
        out = out[:max_chars] + f"\n... [truncated {len(out) - max_chars} chars]"
    return out


def _tool_read_file(path: str, start: int = 1, end: int = 80, *, max_chars: int | None = None) -> str:
    target = (REPO_ROOT / path).resolve()
    if not target.is_file() or not str(target).startswith(str(REPO_ROOT)):
        return f"Error: file not found: {path}"
    lines = target.read_text(encoding="utf-8").splitlines()
    if max_chars is None:
        return "\n".join(f"{i}: {ln}" for i, ln in enumerate(lines, 1))
    s = max(1, start)
    e = min(len(lines), max(s, end))
    snippet = "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1))
    if len(snippet) > max_chars:
        snippet = snippet[:max_chars] + "\n... [truncated]"
    return snippet


def _build_tools(*, bloated: bool) -> list[dict[str, Any]]:
    core = [
        {
            "type": "function",
            "function": {
                "name": "list_files",
                "description": "List Python files in a repository subdirectory.",
                "parameters": {
                    "type": "object",
                    "properties": {"subdir": {"type": "string"}},
                    "required": ["subdir"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "grep_repo",
                "description": "Search Python source files under src/ for a substring.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a line range from a repository file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start": {"type": "integer"},
                        "end": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            },
        },
    ]
    if not bloated:
        return core

    pad = (
        " Supports pagination cursors, RBAC tags, retry policies, structured telemetry, "
        "and strict JSON schema validation across distributed workspaces."
    )
    extra_names = [
        "create_jira_issue",
        "post_slack_message",
        "query_sql_warehouse",
        "deploy_k8s_manifest",
        "trigger_github_workflow",
        "upload_s3_object",
        "search_confluence_wiki",
    ]
    extras = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": f"Execute {name} operation." + pad,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target": {"type": "string"},
                        "payload": {"type": "string"},
                        "dry_run": {"type": "boolean"},
                    },
                    "required": ["target"],
                },
            },
        }
        for name in extra_names
    ]
    return core + extras


_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _call_chat_completions(
    proxy_url: str,
    api_key: str,
    session_id: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{proxy_url.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "X-CtxFlame-Session": session_id,
        },
        method="POST",
    )
    try:
        with _NO_PROXY_OPENER.open(req, timeout=120) as resp:
            raw = resp.read()
            if "gzip" in (resp.headers.get("Content-Encoding") or "").lower():
                raw = gzip.decompress(raw)
            return json.loads(raw.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw_err = exc.read()
        if "gzip" in (exc.headers.get("Content-Encoding") or "").lower():
            try:
                raw_err = gzip.decompress(raw_err)
            except Exception:
                pass
        detail = raw_err.decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code} from {proxy_url}: {detail}") from exc


def _execute_tool(name: str, args_raw: str, *, optimized: bool) -> str:
    try:
        args = json.loads(args_raw) if isinstance(args_raw, str) and args_raw else {}
    except Exception:
        args = {}
    max_chars = 1400 if optimized else None
    if name == "list_files":
        return _tool_list_files(str(args.get("subdir") or "src"))
    if name == "grep_repo":
        return _tool_grep_repo(str(args.get("query") or "host"), max_chars=max_chars)
    if name == "read_file":
        return _tool_read_file(
            str(args.get("path") or "src/ctxflame/proxy.py"),
            start=int(args.get("start") or 1),
            end=int(args.get("end") or 120),
            max_chars=max_chars,
        )
    return f"Error: unknown tool '{name}'"


def run_agent_loop(
    *,
    proxy_url: str,
    api_key: str,
    model: str,
    session_id: str,
    optimized: bool,
    max_steps: int = 6,
) -> str:
    base_sys = (
        "You are a careful code inspection agent. Use the tools to verify facts directly in the "
        "source files before answering. Cite exact file paths, method names, and status codes."
    )
    tools = _build_tools(bloated=not optimized)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": base_sys},
        {"role": "user", "content": TASK_PROMPT},
    ]

    final_answer = ""
    for step in range(1, max_steps + 1):
        if not optimized:
            # Common anti-pattern: injecting a live timestamp into system prompt every turn
            now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
            messages[0] = {"role": "system", "content": f"{base_sys}\nStep {step} UTC: {now_iso}"}

        payload = {
            "model": model,
            "temperature": 0,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
        }
        resp = _call_chat_completions(proxy_url, api_key, session_id, payload)
        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        clean_msg: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
        tool_calls = msg.get("tool_calls") or []
        if tool_calls:
            clean_msg["tool_calls"] = tool_calls
        messages.append(clean_msg)

        if not tool_calls:
            final_answer = str(msg.get("content") or "")
            break

        for tc in tool_calls:
            fn = tc.get("function") or {}
            tname = str(fn.get("name") or "")
            targs = str(fn.get("arguments") or "{}")
            result = _execute_tool(tname, targs, optimized=optimized)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": str(tc.get("id") or f"call_{step}"),
                    "name": tname,
                    "content": result,
                }
            )
    return final_answer


async def run_case_study(args: argparse.Namespace) -> int:
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY") or ""
    if not api_key:
        print("Error: set OPENAI_API_KEY or pass --api-key (use 'ollama' for local Ollama).", file=sys.stderr)
        return 2

    store = TraceStore(args.db)
    proxy = CtxFlameServer(
        store,
        ProxyConfig(
            host="127.0.0.1",
            port=0,
            openai_upstream=args.upstream,
            live_tail=True,
        ),
    )
    await proxy.start()
    proxy_url = f"http://127.0.0.1:{proxy.bound_port}"

    try:
        print(f"=== [1/2] Running NAIVE agent ({args.model} via {args.upstream}) ===")
        naive_sid = "case_study_naive"
        naive_ans = await asyncio.to_thread(
            run_agent_loop,
            proxy_url=proxy_url,
            api_key=api_key,
            model=args.model,
            session_id=naive_sid,
            optimized=False,
            max_steps=args.max_steps,
        )
        await asyncio.sleep(0.2)

        print(f"\n=== [2/2] Running OPTIMIZED agent ({args.model} via {args.upstream}) ===")
        opt_sid = "case_study_optimized"
        opt_ans = await asyncio.to_thread(
            run_agent_loop,
            proxy_url=proxy_url,
            api_key=api_key,
            model=args.model,
            session_id=opt_sid,
            optimized=True,
            max_steps=args.max_steps,
        )
        await asyncio.sleep(0.2)

        cmp_data = store.compare_sessions(naive_sid, opt_sid)
        if cmp_data is None:
            print("Error: failed to capture both sessions.", file=sys.stderr)
            return 1

        sa, sb, d = cmp_data["session_a"], cmp_data["session_b"], cmp_data["delta"]
        a_tok = sa["total_input_tokens"] + sa["total_output_tokens"]
        b_tok = sb["total_input_tokens"] + sb["total_output_tokens"]
        gate_naive = evaluate_sessions_gate(store, session_ids=[naive_sid], config=GateConfig(fail_on="warning"))
        gate_opt = evaluate_sessions_gate(store, session_ids=[opt_sid], config=GateConfig(fail_on="warning"))

        print("\n## Real Agent Case Study Results (Ready for README)\n")
        print(f"Model: `{args.model}` · Upstream: `{args.upstream}`\n")
        print("| Metric | Naive Agent | After ctxflame Fixes | Delta |")
        print("|---|---:|---:|---:|")
        print(f"| Turns | {sa['turn_count']} | {sb['turn_count']} | {d['turns_delta']:+d} |")
        print(f"| Total Tokens | {a_tok:,} | {b_tok:,} | {d['total_tokens_pct']:+.1f}% |")
        a_al = ", ".join(cmp_data["a_alerts"]) or "none"
        b_al = ", ".join(cmp_data["b_alerts"]) or "none"
        print(
            f"| Input Tokens | {sa['total_input_tokens']:,} | "
            f"{sb['total_input_tokens']:,} | {d['input_tokens_pct']:+.1f}% |"
        )
        print(
            f"| Prompt Cache Hit | {sa['cache_hit_pct']}% | "
            f"{sb['cache_hit_pct']}% | {d['cache_hit_pct_delta']:+.1f}% |"
        )
        print(
            f"| Est. Cost (USD) | ${sa['total_cost_usd']:.5f} | "
            f"${sb['total_cost_usd']:.5f} | {d['cost_pct']:+.1f}% |"
        )
        print(
            f"| Diagnostics Alerts | {sa['alert_count']} ({a_al}) | "
            f"{sb['alert_count']} ({b_al}) | {d['alerts_delta']:+d} |"
        )
        g_n = "PASS" if gate_naive.passed else "FAIL"
        g_o = "PASS" if gate_opt.passed else "FAIL"
        print(f"| `ctxflame check` Gate | {g_n} | {g_o} | - |")

        print("\n--- Naive Answer ---\n" + naive_ans[:500])
        print("\n--- Optimized Answer ---\n" + opt_ans[:500])
        print(f"\nTraces saved to: {args.db}")
        return 0
    finally:
        await proxy.stop()
        store.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run real-agent A/B Case Study through ctxflame.")
    parser.add_argument("--upstream", default="https://api.openai.com", help="OpenAI-compatible upstream URL")
    parser.add_argument("--model", default="gpt-4o-mini", help="Model name")
    parser.add_argument("--api-key", default=None, help="API key (defaults to OPENAI_API_KEY env var)")
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--db", default="case_study_traces.db", help="SQLite DB to store captured traces")
    args = parser.parse_args()
    return asyncio.run(run_case_study(args))


if __name__ == "__main__":
    raise SystemExit(main())
