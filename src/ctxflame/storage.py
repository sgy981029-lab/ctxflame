"""SQLite (WAL) local trace storage for LLM sessions, MCP calls, session comparison, and reports."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

from ctxflame.analyzer.diagnostics import run_session_diagnostics
from ctxflame.analyzer.flamegraph import (
    build_session_cumulative_flamegraph,
    build_turn_flamegraph,
)
from ctxflame.analyzer.session_linker import match_existing_session
from ctxflame.models import DiagnosticFinding, McpCallRecord, ParsedTurn
from ctxflame.pricing import compute_cost_usd

DEFAULT_DB_PATH = Path.home() / ".ctxflame" / "traces.db"


class TraceStore:
    """Thread-safe local SQLite store for captured sessions, turns, diagnostics, and MCP calls."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _ensure_column(self, cur: sqlite3.Cursor, table: str, column: str, ddl: str) -> None:
        cols = {row["name"] for row in cur.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in cols:
            cur.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            if self.db_path != ":memory:":
                cur.execute("PRAGMA journal_mode=WAL;")
                cur.execute("PRAGMA synchronous=NORMAL;")
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    turn_count INTEGER NOT NULL DEFAULT 0,
                    total_input_tokens INTEGER NOT NULL DEFAULT 0,
                    total_output_tokens INTEGER NOT NULL DEFAULT 0,
                    total_cached_tokens INTEGER NOT NULL DEFAULT 0,
                    total_reasoning_tokens INTEGER NOT NULL DEFAULT 0,
                    total_cost_usd REAL NOT NULL DEFAULT 0.0,
                    cache_savings_usd REAL NOT NULL DEFAULT 0.0,
                    alert_count INTEGER NOT NULL DEFAULT 0,
                    critical_count INTEGER NOT NULL DEFAULT 0,
                    last_system_hash TEXT NOT NULL DEFAULT '',
                    last_tools_hash TEXT NOT NULL DEFAULT '',
                    last_message_signatures_json TEXT NOT NULL DEFAULT '[]'
                );

                CREATE TABLE IF NOT EXISTS requests (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    turn_index INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    provider TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    model TEXT NOT NULL,
                    stream INTEGER NOT NULL DEFAULT 0,
                    status_code INTEGER NOT NULL,
                    ttft_ms REAL NOT NULL DEFAULT 0.0,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    cached_input_tokens INTEGER NOT NULL DEFAULT 0,
                    cache_creation_tokens INTEGER NOT NULL DEFAULT 0,
                    reasoning_tokens INTEGER NOT NULL DEFAULT 0,
                    cost_usd REAL NOT NULL DEFAULT 0.0,
                    cache_savings_usd REAL NOT NULL DEFAULT 0.0,
                    system_hash TEXT NOT NULL DEFAULT '',
                    tools_hash TEXT NOT NULL DEFAULT '',
                    tool_count INTEGER NOT NULL DEFAULT 0,
                    assistant_text TEXT NOT NULL DEFAULT '',
                    error_message TEXT,
                    segments_json TEXT NOT NULL DEFAULT '[]',
                    tool_calls_json TEXT NOT NULL DEFAULT '[]',
                    message_signatures_json TEXT NOT NULL DEFAULT '[]',
                    raw_request_json TEXT NOT NULL DEFAULT '{}',
                    raw_response_json TEXT NOT NULL DEFAULT 'null',
                    FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_requests_session_turn
                    ON requests(session_id, turn_index);

                CREATE TABLE IF NOT EXISTS diagnostics (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    rule_id TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    recommendation TEXT NOT NULL,
                    turn_index INTEGER,
                    request_id TEXT,
                    wasted_tokens INTEGER NOT NULL DEFAULT 0,
                    estimated_savings_usd REAL NOT NULL DEFAULT 0.0,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_diagnostics_session
                    ON diagnostics(session_id);

                CREATE TABLE IF NOT EXISTS mcp_calls (
                    id TEXT PRIMARY KEY,
                    created_at REAL NOT NULL,
                    server_name TEXT NOT NULL,
                    method TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    rpc_id TEXT NOT NULL,
                    arguments_preview TEXT NOT NULL DEFAULT '',
                    result_preview TEXT NOT NULL DEFAULT '',
                    result_chars INTEGER NOT NULL DEFAULT 0,
                    result_tokens INTEGER NOT NULL DEFAULT 0,
                    duration_ms REAL NOT NULL DEFAULT 0.0,
                    is_error INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_mcp_calls_created
                    ON mcp_calls(created_at DESC);
                """
            )
            # Seamless schema upgrade for pre-v0.2 DB files
            self._ensure_column(cur, "sessions", "total_reasoning_tokens", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column(cur, "requests", "reasoning_tokens", "INTEGER NOT NULL DEFAULT 0")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def clear_all(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("DELETE FROM diagnostics;")
            cur.execute("DELETE FROM requests;")
            cur.execute("DELETE FROM sessions;")
            cur.execute("DELETE FROM mcp_calls;")
            self._conn.commit()

    def _derive_session_title(self, parsed: ParsedTurn, custom_title: str | None = None) -> str:
        if custom_title:
            return custom_title
        for seg in parsed.segments:
            if seg.category == "user" and seg.content_preview:
                text = seg.content_preview.strip()
                return text[:72] + ("…" if len(text) > 72 else "")
        return f"{parsed.provider.upper()} · {parsed.model}"

    def record_turn(
        self,
        parsed: ParsedTurn,
        *,
        ttft_ms: float = 0.0,
        latency_ms: float = 0.0,
        explicit_session_id: str | None = None,
        session_title: str | None = None,
        timestamp: float | None = None,
    ) -> dict[str, Any]:
        """Persist a parsed turn, cluster into a session, and recompute session diagnostics."""
        now = timestamp if timestamp is not None else time.time()
        req_id = f"req_{uuid.uuid4().hex[:12]}"
        cost_usd, cache_savings_usd = compute_cost_usd(parsed.model, parsed.usage)

        with self._lock:
            cur = self._conn.cursor()
            recent_rows = cur.execute(
                """
                SELECT id, provider, model, last_system_hash, last_message_signatures_json
                FROM sessions
                ORDER BY updated_at DESC
                LIMIT 25
                """
            ).fetchall()
            candidates = [
                {
                    "session_id": r["id"],
                    "provider": r["provider"],
                    "model": r["model"],
                    "last_system_hash": r["last_system_hash"],
                    "last_message_signatures": json.loads(r["last_message_signatures_json"] or "[]"),
                }
                for r in recent_rows
            ]

            matched_sid = match_existing_session(
                explicit_session_id=explicit_session_id,
                provider=parsed.provider,
                model=parsed.model,
                message_signatures=parsed.message_signatures,
                has_system=bool(parsed.system_hash),
                recent_candidates=candidates,
            )

            existing = (
                cur.execute("SELECT id, turn_count FROM sessions WHERE id = ?", (matched_sid,)).fetchone()
                if matched_sid
                else None
            )

            if existing is None:
                session_id = matched_sid or f"sess_{uuid.uuid4().hex[:10]}"
                turn_index = 1
                title = self._derive_session_title(parsed, session_title)
                cur.execute(
                    """
                    INSERT INTO sessions (
                        id, title, provider, model, created_at, updated_at,
                        turn_count, last_system_hash, last_tools_hash, last_message_signatures_json
                    ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                    """,
                    (
                        session_id,
                        title,
                        parsed.provider,
                        parsed.model,
                        now,
                        now,
                        parsed.system_hash,
                        parsed.tools_hash,
                        json.dumps(parsed.message_signatures),
                    ),
                )
            else:
                session_id = existing["id"]
                turn_index = int(existing["turn_count"]) + 1

            raw_req_str = json.dumps(parsed.raw_request, ensure_ascii=False)
            raw_resp_str = json.dumps(parsed.raw_response, ensure_ascii=False)
            cur.execute(
                """
                INSERT INTO requests (
                    id, session_id, turn_index, created_at, provider, endpoint, model,
                    stream, status_code, ttft_ms, latency_ms,
                    input_tokens, output_tokens, cached_input_tokens, cache_creation_tokens,
                    reasoning_tokens, cost_usd, cache_savings_usd,
                    system_hash, tools_hash, tool_count,
                    assistant_text, error_message, segments_json, tool_calls_json,
                    message_signatures_json, raw_request_json, raw_response_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    req_id,
                    session_id,
                    turn_index,
                    now,
                    parsed.provider,
                    parsed.endpoint,
                    parsed.model,
                    1 if parsed.stream else 0,
                    parsed.status_code,
                    round(ttft_ms, 2),
                    round(latency_ms, 2),
                    parsed.usage.input_tokens,
                    parsed.usage.output_tokens,
                    parsed.usage.cached_input_tokens,
                    parsed.usage.cache_creation_tokens,
                    parsed.usage.reasoning_tokens,
                    cost_usd,
                    cache_savings_usd,
                    parsed.system_hash,
                    parsed.tools_hash,
                    parsed.tool_count,
                    parsed.assistant_text,
                    parsed.error_message,
                    json.dumps([s.to_dict() for s in parsed.segments], ensure_ascii=False),
                    json.dumps([tc.to_dict() for tc in parsed.tool_calls], ensure_ascii=False),
                    json.dumps(parsed.message_signatures),
                    raw_req_str,
                    raw_resp_str,
                ),
            )

            turns = self._load_session_turns_unlocked(session_id)
            findings = run_session_diagnostics(turns)
            self._replace_diagnostics_unlocked(session_id, findings)

            total_in = sum(t["input_tokens"] for t in turns)
            total_out = sum(t["output_tokens"] for t in turns)
            total_cached = sum(t["cached_input_tokens"] for t in turns)
            total_reasoning = sum(t["reasoning_tokens"] for t in turns)
            total_cost = round(sum(t["cost_usd"] for t in turns), 6)
            total_savings = round(sum(t["cache_savings_usd"] for t in turns), 6)
            alert_count = len(findings)
            critical_count = sum(1 for f in findings if f.severity == "critical")

            cur.execute(
                """
                UPDATE sessions
                SET updated_at = ?, model = ?, turn_count = ?,
                    total_input_tokens = ?, total_output_tokens = ?, total_cached_tokens = ?,
                    total_reasoning_tokens = ?, total_cost_usd = ?, cache_savings_usd = ?,
                    alert_count = ?, critical_count = ?,
                    last_system_hash = ?, last_tools_hash = ?, last_message_signatures_json = ?
                WHERE id = ?
                """,
                (
                    now,
                    parsed.model,
                    len(turns),
                    total_in,
                    total_out,
                    total_cached,
                    total_reasoning,
                    total_cost,
                    total_savings,
                    alert_count,
                    critical_count,
                    parsed.system_hash,
                    parsed.tools_hash,
                    json.dumps(parsed.message_signatures),
                    session_id,
                ),
            )
            self._conn.commit()

        return {
            "request_id": req_id,
            "session_id": session_id,
            "turn_index": turn_index,
            "model": parsed.model,
            "provider": parsed.provider,
            "status_code": parsed.status_code,
            "input_tokens": parsed.usage.input_tokens,
            "output_tokens": parsed.usage.output_tokens,
            "cached_input_tokens": parsed.usage.cached_input_tokens,
            "reasoning_tokens": parsed.usage.reasoning_tokens,
            "ttft_ms": round(ttft_ms, 1),
            "latency_ms": round(latency_ms, 1),
            "cost_usd": cost_usd,
            "alert_count": alert_count,
            "alert_rules": [f.rule_id for f in findings],
            "critical_rules": [f.rule_id for f in findings if f.severity == "critical"],
        }

    def record_mcp_call(
        self, record: McpCallRecord, *, timestamp: float | None = None
    ) -> dict[str, Any]:
        """Persist an intercepted MCP stdio JSON-RPC call."""
        now = timestamp if timestamp is not None else time.time()
        cid = f"mcp_{uuid.uuid4().hex[:10]}"
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO mcp_calls (
                    id, created_at, server_name, method, tool_name, rpc_id,
                    arguments_preview, result_preview, result_chars, result_tokens,
                    duration_ms, is_error, error_message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cid,
                    now,
                    record.server_name,
                    record.method,
                    record.tool_name,
                    record.rpc_id,
                    record.arguments_preview,
                    record.result_preview,
                    record.result_chars,
                    record.result_tokens,
                    round(record.duration_ms, 2),
                    1 if record.is_error else 0,
                    record.error_message,
                ),
            )
            self._conn.commit()
        return {"id": cid, "created_at": now, **record.to_dict()}

    def list_mcp_calls(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM mcp_calls ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["is_error"] = bool(d["is_error"])
            out.append(d)
        return out

    def get_mcp_summary(self) -> dict[str, Any]:
        calls = self.list_mcp_calls(limit=500)
        by_tool: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for c in calls:
            by_tool[(c["server_name"], c["tool_name"] or c["method"])].append(c)

        tools_summary = []
        for (srv, tool), items in by_tool.items():
            durs = sorted(float(x["duration_ms"]) for x in items)
            errs = sum(1 for x in items if x["is_error"])
            tot_tok = sum(int(x["result_tokens"]) for x in items)
            p95_idx = min(len(durs) - 1, int(round(0.95 * (len(durs) - 1))))
            tools_summary.append(
                {
                    "server_name": srv,
                    "tool_name": tool,
                    "call_count": len(items),
                    "error_count": errs,
                    "error_rate_pct": round(errs / len(items) * 100.0, 1),
                    "avg_duration_ms": round(sum(durs) / len(durs), 1),
                    "p95_duration_ms": round(durs[p95_idx], 1),
                    "total_result_tokens": tot_tok,
                    "max_result_tokens": max(int(x["result_tokens"]) for x in items),
                }
            )
        tools_summary.sort(key=lambda x: (-x["total_result_tokens"], -x["call_count"]))
        return {
            "total_calls": len(calls),
            "total_errors": sum(1 for c in calls if c["is_error"]),
            "total_result_tokens": sum(int(c["result_tokens"]) for c in calls),
            "by_tool": tools_summary,
            "recent_calls": calls[:80],
        }

    def _replace_diagnostics_unlocked(
        self, session_id: str, findings: list[DiagnosticFinding]
    ) -> None:
        cur = self._conn.cursor()
        cur.execute("DELETE FROM diagnostics WHERE session_id = ?", (session_id,))
        for f in findings:
            cur.execute(
                """
                INSERT INTO diagnostics (
                    id, session_id, rule_id, severity, title, summary, recommendation,
                    turn_index, request_id, wasted_tokens, estimated_savings_usd, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"diag_{uuid.uuid4().hex[:10]}",
                    session_id,
                    f.rule_id,
                    f.severity,
                    f.title,
                    f.summary,
                    f.recommendation,
                    f.turn_index,
                    f.request_id,
                    f.wasted_tokens,
                    f.estimated_savings_usd,
                    json.dumps(f.metadata, ensure_ascii=False),
                ),
            )

    def _row_to_turn(self, row: sqlite3.Row, *, include_raw: bool = False) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": row["id"],
            "session_id": row["session_id"],
            "turn_index": row["turn_index"],
            "created_at": row["created_at"],
            "provider": row["provider"],
            "endpoint": row["endpoint"],
            "model": row["model"],
            "stream": bool(row["stream"]),
            "status_code": row["status_code"],
            "ttft_ms": row["ttft_ms"],
            "latency_ms": row["latency_ms"],
            "input_tokens": row["input_tokens"],
            "output_tokens": row["output_tokens"],
            "cached_input_tokens": row["cached_input_tokens"],
            "cache_creation_tokens": row["cache_creation_tokens"],
            "reasoning_tokens": row["reasoning_tokens"],
            "cost_usd": row["cost_usd"],
            "cache_savings_usd": row["cache_savings_usd"],
            "system_hash": row["system_hash"],
            "tools_hash": row["tools_hash"],
            "tool_count": row["tool_count"],
            "assistant_text": row["assistant_text"],
            "error_message": row["error_message"],
            "segments": json.loads(row["segments_json"] or "[]"),
            "tool_calls": json.loads(row["tool_calls_json"] or "[]"),
        }
        if include_raw:
            d["raw_request"] = json.loads(row["raw_request_json"] or "{}")
            d["raw_response"] = json.loads(row["raw_response_json"] or "null")
        return d

    def _load_session_turns_unlocked(
        self, session_id: str, *, include_raw: bool = False
    ) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM requests WHERE session_id = ? ORDER BY turn_index ASC, created_at ASC",
            (session_id,),
        ).fetchall()
        return [self._row_to_turn(r, include_raw=include_raw) for r in rows]

    def get_overview_stats(self) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS session_count,
                    COALESCE(SUM(turn_count), 0) AS total_requests,
                    COALESCE(SUM(total_input_tokens), 0) AS total_input_tokens,
                    COALESCE(SUM(total_output_tokens), 0) AS total_output_tokens,
                    COALESCE(SUM(total_cached_tokens), 0) AS total_cached_tokens,
                    COALESCE(SUM(total_reasoning_tokens), 0) AS total_reasoning_tokens,
                    COALESCE(SUM(total_cost_usd), 0.0) AS total_cost_usd,
                    COALESCE(SUM(cache_savings_usd), 0.0) AS cache_savings_usd,
                    COALESCE(SUM(alert_count), 0) AS total_alerts,
                    COALESCE(SUM(critical_count), 0) AS critical_alerts
                FROM sessions
                """
            ).fetchone()
            ttft_row = self._conn.execute(
                "SELECT AVG(ttft_ms) AS avg_ttft_ms FROM requests WHERE ttft_ms > 0"
            ).fetchone()
            wasted_row = self._conn.execute(
                "SELECT COALESCE(SUM(wasted_tokens), 0) AS wasted_tokens, "
                "COALESCE(SUM(estimated_savings_usd), 0.0) AS potential_savings_usd FROM diagnostics"
            ).fetchone()
            mcp_row = self._conn.execute("SELECT COUNT(*) AS cnt FROM mcp_calls").fetchone()

        total_in = int(row["total_input_tokens"])
        total_cached = int(row["total_cached_tokens"])
        return {
            "session_count": int(row["session_count"]),
            "total_requests": int(row["total_requests"]),
            "total_input_tokens": total_in,
            "total_output_tokens": int(row["total_output_tokens"]),
            "total_reasoning_tokens": int(row["total_reasoning_tokens"]),
            "total_tokens": total_in + int(row["total_output_tokens"]),
            "total_cached_tokens": total_cached,
            "cache_hit_pct": round((total_cached / total_in * 100.0), 1) if total_in > 0 else 0.0,
            "total_cost_usd": round(float(row["total_cost_usd"]), 5),
            "cache_savings_usd": round(float(row["cache_savings_usd"]), 5),
            "total_alerts": int(row["total_alerts"]),
            "critical_alerts": int(row["critical_alerts"]),
            "avg_ttft_ms": round(float(ttft_row["avg_ttft_ms"] or 0.0), 1),
            "wasted_tokens": int(wasted_row["wasted_tokens"]),
            "potential_savings_usd": round(float(wasted_row["potential_savings_usd"]), 5),
            "mcp_call_count": int(mcp_row["cnt"]),
        }

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, title, provider, model, created_at, updated_at, turn_count,
                       total_input_tokens, total_output_tokens, total_cached_tokens,
                       total_reasoning_tokens, total_cost_usd, cache_savings_usd,
                       alert_count, critical_count
                FROM sessions
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        results = []
        for r in rows:
            d = dict(r)
            in_tok = int(d["total_input_tokens"])
            d["cache_hit_pct"] = (
                round(int(d["total_cached_tokens"]) / in_tok * 100.0, 1) if in_tok > 0 else 0.0
            )
            results.append(d)
        return results

    def get_session_detail(self, session_id: str, *, include_raw: bool = False) -> dict[str, Any] | None:
        with self._lock:
            srow = self._conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
            if srow is None:
                return None
            turns = self._load_session_turns_unlocked(session_id, include_raw=include_raw)
            drows = self._conn.execute(
                "SELECT * FROM diagnostics WHERE session_id = ? ORDER BY wasted_tokens DESC",
                (session_id,),
            ).fetchall()

        diagnostics = []
        for r in drows:
            item = dict(r)
            item["metadata"] = json.loads(item.pop("metadata_json", "{}") or "{}")
            diagnostics.append(item)

        cumulative = build_session_cumulative_flamegraph(turns)
        session_dict = {
            k: srow[k]
            for k in (
                "id",
                "title",
                "provider",
                "model",
                "created_at",
                "updated_at",
                "turn_count",
                "total_input_tokens",
                "total_output_tokens",
                "total_cached_tokens",
                "total_reasoning_tokens",
                "total_cost_usd",
                "cache_savings_usd",
                "alert_count",
                "critical_count",
            )
        }
        in_tok = int(session_dict["total_input_tokens"])
        session_dict["cache_hit_pct"] = (
            round(int(session_dict["total_cached_tokens"]) / in_tok * 100.0, 1) if in_tok > 0 else 0.0
        )

        return {
            "session": session_dict,
            "turns": turns,
            "cumulative_flamegraph": cumulative["flamegraph"],
            "timeline": cumulative["timeline"],
            "top_culprits": cumulative["top_culprits"],
            "diagnostics": diagnostics,
        }

    def get_request_detail(self, request_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM requests WHERE id = ?", (request_id,)).fetchone()
            if row is None:
                return None
            turn = self._row_to_turn(row, include_raw=True)
        turn["turn_flamegraph"] = build_turn_flamegraph(turn)
        return turn

    def compare_sessions(self, session_a_id: str, session_b_id: str) -> dict[str, Any] | None:
        """Compare two sessions side-by-side (e.g., before vs after optimization)."""
        a = self.get_session_detail(session_a_id)
        b = self.get_session_detail(session_b_id)
        if a is None or b is None:
            return None

        sa, sb = a["session"], b["session"]

        def _cat_totals(detail: dict[str, Any]) -> dict[str, int]:
            totals: dict[str, int] = defaultdict(int)
            for node in detail["cumulative_flamegraph"].get("children") or []:
                totals[str(node.get("category") or "other")] += int(node.get("value") or 0)
            return dict(totals)

        a_tot = int(sa["total_input_tokens"]) + int(sa["total_output_tokens"])
        b_tot = int(sb["total_input_tokens"]) + int(sb["total_output_tokens"])
        a_cost = float(sa["total_cost_usd"])
        b_cost = float(sb["total_cost_usd"])

        def _pct_delta(old: float, new: float) -> float:
            if old <= 0:
                return 0.0
            return round((new - old) / old * 100.0, 1)

        cats_a = _cat_totals(a)
        cats_b = _cat_totals(b)
        all_cats = ["system", "tool_schema", "tool_result", "assistant", "user", "other"]
        category_diff = [
            {
                "category": c,
                "a_tokens": cats_a.get(c, 0),
                "b_tokens": cats_b.get(c, 0),
                "delta_tokens": cats_b.get(c, 0) - cats_a.get(c, 0),
                "delta_pct": _pct_delta(cats_a.get(c, 0), cats_b.get(c, 0)),
            }
            for c in all_cats
            if cats_a.get(c, 0) > 0 or cats_b.get(c, 0) > 0
        ]

        return {
            "session_a": sa,
            "session_b": sb,
            "delta": {
                "total_tokens": b_tot - a_tot,
                "total_tokens_pct": _pct_delta(a_tot, b_tot),
                "input_tokens": int(sb["total_input_tokens"]) - int(sa["total_input_tokens"]),
                "input_tokens_pct": _pct_delta(sa["total_input_tokens"], sb["total_input_tokens"]),
                "reasoning_tokens": int(sb["total_reasoning_tokens"]) - int(sa["total_reasoning_tokens"]),
                "cost_usd": round(b_cost - a_cost, 6),
                "cost_pct": _pct_delta(a_cost, b_cost),
                "cache_hit_pct_delta": round(float(sb["cache_hit_pct"]) - float(sa["cache_hit_pct"]), 1),
                "alerts_delta": int(sb["alert_count"]) - int(sa["alert_count"]),
                "turns_delta": int(sb["turn_count"]) - int(sa["turn_count"]),
            },
            "category_diff": category_diff,
            "a_alerts": [d["rule_id"] for d in a["diagnostics"]],
            "b_alerts": [d["rule_id"] for d in b["diagnostics"]],
        }

    def export_markdown_report(self, session_id: str) -> str | None:
        """Render a GitHub-ready Markdown audit report for a session."""
        detail = self.get_session_detail(session_id)
        if detail is None:
            return None

        s = detail["session"]
        reasoning_note = (
            f" ({s['total_reasoning_tokens']:,} thinking)" if s.get("total_reasoning_tokens") else ""
        )
        lines = [
            f"# ctxflame Context Audit Report — `{s['id']}`",
            "",
            f"- **Session**: {s['title']}",
            f"- **Provider / Model**: `{s['provider']}` / `{s['model']}`",
            f"- **Turns**: {s['turn_count']}",
            f"- **Total Tokens**: {s['total_input_tokens']:,} input "
            f"({s['cache_hit_pct']}% cached) + {s['total_output_tokens']:,} output{reasoning_note}",
            f"- **Estimated Cost**: `${s['total_cost_usd']:.5f}` (Cache saved `${s['cache_savings_usd']:.5f}`)",
            f"- **Alerts**: {s['alert_count']} ({s['critical_count']} critical)",
            "",
            "## Top Cumulative Context Culprits",
            "",
            "| Segment | Category | Self Tokens | Retransmits | Cumulative Tokens | Share | Est. Cost |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for c in detail["top_culprits"]:
            lines.append(
                f"| `{c['name']}` | {c['category']} | {c['self_tokens']:,} | {c['retransmits']}x "
                f"| {c['cumulative_tokens']:,} | {c['share_pct']}% | `${c['cumulative_cost_usd']:.5f}` |"
            )

        lines.extend(["", "## Automated Diagnostics", ""])
        if not detail["diagnostics"]:
            lines.append("No anomalies detected. Context efficiency looks healthy!")
        else:
            for d in detail["diagnostics"]:
                badge = d["severity"].upper()
                lines.extend(
                    [
                        f"### [{badge}] `{d['rule_id']}` — {d['title']}",
                        f"- **Finding**: {d['summary']}",
                        f"- **Recommendation**: {d['recommendation']}",
                        f"- **Estimated Waste**: {d['wasted_tokens']:,} tokens (`${d['estimated_savings_usd']:.5f}`)",
                        "",
                    ]
                )
        return "\n".join(lines)
