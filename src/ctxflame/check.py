"""CI/CD cost, token budget, and anomaly gate (`ctxflame check`)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

from ctxflame.storage import TraceStore


@dataclass(slots=True)
class GateConfig:
    max_cost_usd: float | None = None
    max_tokens: int | None = None
    max_turns: int | None = None
    min_cache_hit_pct: float | None = None
    fail_on: str = "critical"  # critical | warning | any | none


@dataclass(slots=True)
class GateViolation:
    session_id: str
    check: str
    severity: str  # fail | warn
    message: str


@dataclass(slots=True)
class GateResult:
    passed: bool
    sessions_checked: int
    violations: list[GateViolation] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "sessions_checked": self.sessions_checked,
            "violations": [asdict(v) for v in self.violations],
            "summary": self.summary,
        }


def evaluate_sessions_gate(
    store: TraceStore,
    *,
    session_ids: list[str] | None = None,
    check_all: bool = False,
    config: GateConfig | None = None,
) -> GateResult:
    """Evaluate captured sessions against CI/CD cost, token, cache, and diagnostic policies."""
    cfg = config or GateConfig()

    if session_ids:
        targets = session_ids
    elif check_all:
        targets = [s["id"] for s in store.list_sessions(limit=200)]
    else:
        latest = store.list_sessions(limit=1)
        targets = [latest[0]["id"]] if latest else []

    violations: list[GateViolation] = []
    checked = 0
    total_cost = 0.0
    total_tokens = 0

    for sid in targets:
        detail = store.get_session_detail(sid)
        if detail is None:
            violations.append(GateViolation(sid, "SESSION_EXISTS", "fail", f"Session `{sid}` not found in trace DB."))
            continue
        checked += 1
        s = detail["session"]
        diags = detail["diagnostics"]
        s_tokens = int(s["total_input_tokens"]) + int(s["total_output_tokens"])
        s_cost = float(s["total_cost_usd"])
        s_turns = int(s["turn_count"])
        s_cache = float(s["cache_hit_pct"])
        total_cost += s_cost
        total_tokens += s_tokens

        if cfg.max_cost_usd is not None and s_cost > cfg.max_cost_usd:
            violations.append(
                GateViolation(
                    sid,
                    "MAX_COST",
                    "fail",
                    f"Session cost `${s_cost:.5f}` exceeded budget `${cfg.max_cost_usd:.5f}`.",
                )
            )
        if cfg.max_tokens is not None and s_tokens > cfg.max_tokens:
            violations.append(
                GateViolation(
                    sid,
                    "MAX_TOKENS",
                    "fail",
                    f"Session tokens `{s_tokens:,}` exceeded budget `{cfg.max_tokens:,}`.",
                )
            )
        if cfg.max_turns is not None and s_turns > cfg.max_turns:
            violations.append(
                GateViolation(
                    sid,
                    "MAX_TURNS",
                    "fail",
                    f"Session turns `{s_turns}` exceeded max `{cfg.max_turns}`.",
                )
            )
        if cfg.min_cache_hit_pct is not None and s_turns >= 2 and s_cache < cfg.min_cache_hit_pct:
            violations.append(
                GateViolation(
                    sid,
                    "MIN_CACHE_HIT",
                    "fail",
                    f"Prompt cache hit `{s_cache:.1f}%` is below threshold `{cfg.min_cache_hit_pct:.1f}%`.",
                )
            )

        if cfg.fail_on != "none":
            for d in diags:
                sev = str(d.get("severity") or "info").lower()
                triggered = (
                    (cfg.fail_on == "critical" and sev == "critical")
                    or (cfg.fail_on == "warning" and sev in ("critical", "warning"))
                    or (cfg.fail_on == "any")
                )
                if triggered:
                    violations.append(
                        GateViolation(
                            sid,
                            f"DIAG:{d['rule_id']}",
                            "fail",
                            f"[{sev.upper()}] {d['title']}",
                        )
                    )

    passed = len(violations) == 0 and checked > 0
    if checked == 0 and not violations:
        violations.append(GateViolation("-", "NO_TRACES", "fail", "No sessions found to evaluate."))

    return GateResult(
        passed=passed,
        sessions_checked=checked,
        violations=violations,
        summary={
            "total_cost_usd": round(total_cost, 6),
            "total_tokens": total_tokens,
            "violation_count": len(violations),
            "fail_on": cfg.fail_on,
        },
    )


def format_gate_result(result: GateResult, fmt: str = "text") -> str:
    if fmt == "json":
        return json.dumps(result.to_dict(), indent=2, ensure_ascii=False)

    if fmt == "markdown":
        status = "✅ PASSED" if result.passed else "❌ FAILED"
        lines = [
            f"## 🔥 ctxflame CI Gate — {status}",
            "",
            f"- **Sessions Checked**: {result.sessions_checked}",
            f"- **Total Tokens**: {result.summary.get('total_tokens', 0):,}",
            f"- **Total Cost**: `${result.summary.get('total_cost_usd', 0.0):.5f}`",
            f"- **Violations**: {len(result.violations)}",
            "",
        ]
        if result.violations:
            lines.extend(["| Session | Check | Details |", "|---|---|---|"])
            for v in result.violations:
                lines.append(f"| `{v.session_id}` | `{v.check}` | {v.message} |")
        else:
            lines.append("All agent traces satisfied budget and anomaly thresholds.")
        return "\n".join(lines)

    status = "PASS" if result.passed else "FAIL"
    lines = [
        f"[ctxflame check] {status} — {result.sessions_checked} session(s) checked, "
        f"{result.summary.get('total_tokens', 0):,} tokens, "
        f"${result.summary.get('total_cost_usd', 0.0):.5f}, "
        f"{len(result.violations)} violation(s)",
    ]
    for v in result.violations:
        lines.append(f"  ✖ [{v.session_id}] {v.check}: {v.message}")
    return "\n".join(lines)
