"""Self-contained single-file offline HTML interactive flamegraph exporter (GitHub Pages ready)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ctxflame.analyzer.flamegraph import build_turn_flamegraph
from ctxflame.storage import TraceStore

UI_INDEX_PATH = Path(__file__).parent / "ui" / "index.html"


def build_static_bundle(
    store: TraceStore,
    *,
    session_id: str | None = None,
    include_all_sessions: bool = False,
) -> dict[str, Any]:
    """Assemble a complete JSON snapshot so the dashboard runs 100% offline with zero backend."""
    if include_all_sessions or session_id is None:
        sessions = store.list_sessions(limit=50)
    else:
        all_s = store.list_sessions(limit=200)
        sessions = [s for s in all_s if s["id"] == session_id]

    session_details: dict[str, Any] = {}
    request_details: dict[str, Any] = {}
    for s in sessions:
        sid = s["id"]
        det = store.get_session_detail(sid, include_raw=True)
        if det is None:
            continue
        session_details[sid] = det
        for turn in det["turns"]:
            t_copy = dict(turn)
            t_copy["turn_flamegraph"] = build_turn_flamegraph(t_copy)
            request_details[turn["id"]] = t_copy

    return {
        "static_mode": True,
        "overview": {
            "stats": store.get_overview_stats(),
            "config": {
                "host": "offline-export",
                "port": 0,
                "openai_upstream": "offline",
                "anthropic_upstream": "offline",
                "gemini_upstream": "offline",
            },
        },
        "sessions": sessions,
        "session_details": session_details,
        "request_details": request_details,
        "mcp_summary": store.get_mcp_summary(),
    }


def export_standalone_html(
    store: TraceStore,
    *,
    session_id: str | None = None,
    include_all_sessions: bool = False,
) -> str:
    """Render a standalone, zero-dependency interactive HTML report suitable for GitHub Pages."""
    template = UI_INDEX_PATH.read_text(encoding="utf-8")
    bundle = build_static_bundle(
        store, session_id=session_id, include_all_sessions=include_all_sessions
    )
    # Safely escape </script> sequences inside JSON payload
    payload_json = json.dumps(bundle, ensure_ascii=False).replace("</", "<\\/")
    injection = f"<script>window.__CTXFLAME_STATIC_BUNDLE__ = {payload_json};</script>\n"
    marker = "<script>"
    idx = template.find(marker)
    if idx == -1:
        return template + "\n" + injection
    return template[:idx] + injection + template[idx:]
