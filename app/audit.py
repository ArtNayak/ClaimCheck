"""Audit log with an explicit field allowlist (MODULES M9, ADR-014). Never dump state."""

import datetime
import json
import re
import threading
from pathlib import Path

from app.schemas import ReviewRequest, load_config

_LOCK = threading.Lock()
_PATTERNS = [
    re.compile(r"\d{3}-\d{2}-\d{4}"),
    re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    re.compile(r"\+?\d[\d\s().-]{8,}\d"),
    re.compile(r"\d{4}-\d{2}-\d{2}"),
    re.compile(r"\d{1,2}/\d{1,2}/\d{2,4}"),
]


def redact(text: str, max_len: int) -> str:
    for p in _PATTERNS:
        text = p.sub("[REDACTED]", text)
    return text[:max_len]


def _ts() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def check_event(state: dict, backend: str, prompt_version: str, latency_ms: float) -> dict:
    report = state["report"]
    reqs = report["requirements"]
    return {
        "ts": _ts(),
        "event": "check",
        "thread_id": state["thread_id"],
        "case_id": report["case_id"],
        "policy_id": report["policy_id"],
        "policy_version": report["policy_version"],
        "llm_backend": backend,
        "prompt_version": prompt_version,
        "statuses": {r["id"]: r["status"] for r in reqs},
        "summary": report["summary"],
        "fallback_count": sum(r["fallback"] for r in reqs if "fallback" in r),
        "citation_flags": [r["id"] for r in reqs if r.get("citation_flag")],
        "latency_ms": latency_ms,
    }


def review_event(state: dict, review: ReviewRequest) -> dict:
    final = state["final_report"]
    by_id = {r["id"]: r for r in final["requirements"]}
    return {
        "ts": _ts(),
        "event": "review",
        "thread_id": review.thread_id,
        "case_id": final["case_id"],
        "decision": review.decision,
        "reviewer": redact(review.reviewer, 64),
        "overrides": [
            {
                "requirement_id": o.requirement_id,
                "from": by_id[o.requirement_id]["original_status"],
                "to": o.status,
                "reason": redact(o.reason, 500),
            }
            for o in review.overrides
        ],
        "final_summary": final["summary"],
    }


def write_event(record: dict, path: str | None = None) -> None:
    target = Path(path or load_config().audit.path)
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True) + "\n"
    with _LOCK, target.open("a", encoding="utf-8") as f:
        f.write(line)
