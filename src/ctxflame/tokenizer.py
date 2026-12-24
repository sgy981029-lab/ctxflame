"""Fast zero-dependency token estimation with optional tiktoken acceleration and usage calibration."""

from __future__ import annotations

import re
from collections.abc import Iterable
from functools import lru_cache

from ctxflame.models import ContextSegment

try:
    import tiktoken  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional dependency
    tiktoken = None

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_PUNCT_RE = re.compile(r"[^\w\s\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")


@lru_cache(maxsize=8)
def _get_tiktoken_encoding(model: str):  # pragma: no cover - optional dependency
    if tiktoken is None:
        return None
    try:
        return tiktoken.encoding_for_model(model)
    except Exception:
        try:
            return tiktoken.get_encoding("cl100k_base")
        except Exception:
            return None


def estimate_tokens(text: str, model: str = "gpt-6.2-sol") -> int:
    """Estimate token count for mixed English/code/JSON/CJK text.

    Uses `tiktoken` when installed; otherwise falls back to a calibrated
    zero-dependency heuristic that handles English prose, JSON punctuation,
    identifiers, and CJK characters accurately.
    """
    if not text:
        return 0

    enc = _get_tiktoken_encoding(model)
    if enc is not None:  # pragma: no cover - optional dependency
        return len(enc.encode(text, disallowed_special=()))

    cjk_count = len(_CJK_RE.findall(text))
    words = _WORD_RE.findall(text)
    word_tokens = 0.0
    for w in words:
        n = len(w)
        if n <= 4:
            word_tokens += 1.0
        else:
            word_tokens += n / 4.2

    punct_count = len(_PUNCT_RE.findall(text))
    newlines = text.count("\n")

    # CJK chars average ~1.4 tokens in BPE; JSON/code punctuation ~0.55 tokens each.
    total = cjk_count * 1.35 + word_tokens + punct_count * 0.55 + newlines * 0.35
    return max(1, int(round(total)))


def calibrate_segments(segments: Iterable[ContextSegment], actual_input_tokens: int) -> list[ContextSegment]:
    """Scale segment token estimates proportionally to match API-reported prompt_tokens.

    When actual usage is unavailable (e.g. failed request or missing stream usage),
    calibrated_tokens equals estimated_tokens.
    """
    seg_list = list(segments)
    est_total = sum(s.estimated_tokens for s in seg_list)
    if not seg_list:
        return seg_list

    if actual_input_tokens <= 0 or est_total <= 0:
        for s in seg_list:
            s.calibrated_tokens = s.estimated_tokens
        return seg_list

    ratio = actual_input_tokens / est_total
    running = 0
    for idx, seg in enumerate(seg_list):
        if idx == len(seg_list) - 1:
            seg.calibrated_tokens = max(0, actual_input_tokens - running)
        else:
            val = max(1 if seg.estimated_tokens > 0 else 0, int(round(seg.estimated_tokens * ratio)))
            seg.calibrated_tokens = val
            running += val
    return seg_list
