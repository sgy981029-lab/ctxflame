"""Zero-instrumentation session clustering via message prefix matching."""

from __future__ import annotations

from typing import Any


def _strip_system_sig(sigs: list[str], has_system: bool) -> list[str]:
    if has_system and len(sigs) > 1:
        return sigs[1:]
    return sigs


def match_existing_session(
    *,
    explicit_session_id: str | None,
    provider: str,
    model: str,
    message_signatures: list[str],
    has_system: bool,
    recent_candidates: list[dict[str, Any]],
) -> str | None:
    """Match an incoming turn to an active session without requiring SDK instrumentation.

    A turn belongs to an existing session if:
    1. An explicit `X-CtxFlame-Session` header was provided and exists, OR
    2. Its message signature list extends a recent session's latest signature list
       (either strictly, or after ignoring a mutated system prompt so we can still
       catch `CACHE_BUST` anomalies within the same session).
    """
    if explicit_session_id:
        for cand in recent_candidates:
            if cand["session_id"] == explicit_session_id:
                return explicit_session_id
        return explicit_session_id

    if not message_signatures or not recent_candidates:
        return None

    new_no_sys = _strip_system_sig(message_signatures, has_system)
    best_session_id: str | None = None
    best_score = 0

    for cand in recent_candidates:
        if cand.get("provider") != provider:
            continue
        prev_sigs: list[str] = cand.get("last_message_signatures") or []
        if not prev_sigs:
            continue

        # Exact prefix extension (normal multi-turn conversation)
        if len(message_signatures) >= len(prev_sigs) and message_signatures[: len(prev_sigs)] == prev_sigs:
            score = len(prev_sigs) * 10 + (1 if cand.get("model") == model else 0)
            if score > best_score:
                best_score = score
                best_session_id = cand["session_id"]
            continue

        # System-mutated prefix extension (detects mid-session system prompt edits -> CACHE_BUST)
        prev_no_sys = _strip_system_sig(prev_sigs, bool(cand.get("last_system_hash")))
        if (
            prev_no_sys
            and len(new_no_sys) >= len(prev_no_sys)
            and new_no_sys[: len(prev_no_sys)] == prev_no_sys
        ):
            score = len(prev_no_sys) * 8 + (1 if cand.get("model") == model else 0)
            if score > best_score:
                best_score = score
                best_session_id = cand["session_id"]

    return best_session_id
