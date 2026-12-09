"""Prometheus metrics on the default registry (MODULES M10, ADR-015)."""

from prometheus_client import Counter, Histogram

from app.schemas import Report

CHECKS = Counter("claimcheck_checks_total", "Checks run", ["policy_id", "backend"])
REQ_STATUS = Counter(
    "claimcheck_requirement_status_total",
    "Requirement results",
    ["policy_id", "requirement_id", "status"],
)
FALLBACKS = Counter(
    "claimcheck_llm_fallback_total", "LLM fallbacks to NEEDS_REVIEW", ["requirement_id", "reason"]
)
REVIEWS = Counter("claimcheck_reviews_total", "Reviews submitted", ["decision"])
LATENCY = Histogram(
    "claimcheck_check_latency_seconds",
    "Check latency",
    ["backend"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30, 60, 120),
)


def observe_check(
    report: Report, backend: str, latency_s: float, fallback_reasons: list[tuple[str, str]]
) -> None:
    CHECKS.labels(report.policy_id, backend).inc()
    for r in report.requirements:
        REQ_STATUS.labels(report.policy_id, r.id, r.status).inc()
    for rid, reason in fallback_reasons:
        FALLBACKS.labels(rid, reason).inc()
    LATENCY.labels(backend).observe(latency_s)


def observe_review(decision: str) -> None:
    REVIEWS.labels(decision).inc()
