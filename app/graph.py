"""Orchestration with a human-review interrupt (MODULES M7, ADR-012)."""

import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict
from typing import Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from app import llm, rules
from app.retrieval import Retriever
from app.schemas import (
    AppConfig,
    Citation,
    Packet,
    Report,
    RequirementResult,
    Requirements,
    ReviewRequest,
    summarize,
)

log = logging.getLogger(__name__)


class CheckState(TypedDict, total=False):
    thread_id: str
    case_id: str
    packet: dict
    policy_id: str
    policy_version: str
    rule_results: list[dict]
    note_outcomes: list[dict]
    citations: dict[str, dict]
    report: dict
    review: dict
    final_report: dict
    finalized: bool
    timings_ms: dict[str, float]


class ThreadNotFound(Exception):
    pass


class AlreadyReviewed(Exception):
    pass


class InvalidOverride(Exception):
    pass


def _timed(name: str, fn: Callable[[CheckState], dict[str, Any]]):
    def node(state: CheckState) -> dict[str, Any]:
        t0 = time.perf_counter()
        out = fn(state)
        ms = round((time.perf_counter() - t0) * 1000, 1)
        return {**out, "timings_ms": {**state.get("timings_ms", {}), name: ms}}

    return node


def build_graph(
    reqs: Requirements, cfg: AppConfig, backend_name: str, backend, retriever: Retriever
):
    def load_case(state: CheckState) -> dict[str, Any]:
        packet = Packet.model_validate(state["packet"])
        return {"case_id": packet.case_id or f"packet-{uuid.uuid4().hex[:8]}"}

    def select_policy(state: CheckState) -> dict[str, Any]:
        pid = reqs.policy_for_service(Packet.model_validate(state["packet"]).requested_service)
        return {"policy_id": pid, "policy_version": retriever.policy_versions[pid]}

    def check_rules(state: CheckState) -> dict[str, Any]:
        packet = Packet.model_validate(state["packet"])
        results = rules.evaluate_rules(packet, reqs.for_policy(state["policy_id"]))
        return {"rule_results": [r.model_dump() for r in results]}

    def check_notes(state: CheckState) -> dict[str, Any]:
        packet = Packet.model_validate(state["packet"])
        note_reqs = [r for r in reqs.for_policy(state["policy_id"]) if r.check == "note"]
        field = reqs.policies[state["policy_id"]].note_field
        outcomes = llm.check_notes(packet, note_reqs, field, backend_name, backend, cfg.llm)
        return {"note_outcomes": [asdict(o) for o in outcomes]}

    def attach_citations(state: CheckState) -> dict[str, Any]:
        out = {}
        for r in reqs.for_policy(state["policy_id"]):
            cit, flag, top = retriever.cite(r)
            out[r.id] = {
                "citation": cit.model_dump() if cit else None,
                "flag": flag,
                "top3_texts": [p.text for p in top],
            }
        return {"citations": out}

    def assemble_report(state: CheckState) -> dict[str, Any]:
        by_id = {r["id"]: RequirementResult(**r) for r in state["rule_results"]}
        for o in state["note_outcomes"]:
            by_id[o["requirement_id"]] = RequirementResult(
                id=o["requirement_id"],
                description=next(r.text for r in reqs.requirements if r.id == o["requirement_id"]),
                status=o["status"],
                method=o["method"],
                evidence=o["evidence"],
                fallback=o["fallback"],
                fallback_reason=o["reason"],
                confidence=o["confidence"],
            )
        results = []
        for r in reqs.for_policy(state["policy_id"]):
            res = by_id[r.id]
            c = state["citations"][r.id]
            res.citation = Citation(**c["citation"]) if c["citation"] else None
            res.citation_flag = c["flag"]
            results.append(res)
        report = Report(
            case_id=state["case_id"],
            policy_id=state["policy_id"],
            policy_version=state["policy_version"],
            requested_service=Packet.model_validate(state["packet"]).requested_service,
            llm_backend=backend_name,
            summary=summarize(results),
            requirements=results,
            disclaimer=cfg.disclaimer,
        )
        return {"report": report.model_dump()}

    def finalize(state: CheckState) -> dict[str, Any]:
        report = Report.model_validate(state["report"])
        by_id = {o["requirement_id"]: o for o in state["review"]["overrides"]}
        for r in report.requirements:
            if o := by_id.get(r.id):
                r.original_status, r.status = r.status, o["status"]
                r.overridden, r.override_reason = True, o["reason"]
        report.summary = summarize(report.requirements)
        return {"final_report": report.model_dump(), "finalized": True}

    g = StateGraph(CheckState)
    steps = [
        ("load_case", load_case),
        ("select_policy", select_policy),
        ("check_rules", check_rules),
        ("check_notes", check_notes),
        ("attach_citations", attach_citations),
        ("assemble_report", assemble_report),
    ]
    for name, fn in steps:
        g.add_node(name, _timed(name, fn))
    g.add_node("finalize", finalize)
    g.add_edge(START, "load_case")
    for (a, _), (b, _) in zip(steps, steps[1:], strict=False):
        g.add_edge(a, b)
    g.add_edge("assemble_report", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=InMemorySaver(), interrupt_before=["finalize"])


def start_check(graph, packet: Packet) -> tuple[str, dict]:
    thread_id = "t-" + uuid.uuid4().hex[:12]
    config = {"configurable": {"thread_id": thread_id}}
    values = graph.invoke(
        {"thread_id": thread_id, "packet": packet.model_dump(mode="json")}, config
    )
    return thread_id, values


def submit_review(graph, review: ReviewRequest) -> dict:
    config = {"configurable": {"thread_id": review.thread_id}}
    snap = graph.get_state(config)
    if not snap.values:
        raise ThreadNotFound(review.thread_id)
    if not snap.next:
        raise AlreadyReviewed(review.thread_id)
    known = {r["id"] for r in snap.values["report"]["requirements"]}
    ids = [o.requirement_id for o in review.overrides]
    if review.decision == "approve" and ids:
        raise InvalidOverride("approve cannot carry overrides")
    if review.decision == "override" and not ids:
        raise InvalidOverride("override needs at least one override")
    if len(ids) != len(set(ids)):
        raise InvalidOverride("duplicate requirement ids in overrides")
    if unknown := set(ids) - known:
        raise InvalidOverride(f"unknown requirement ids: {sorted(unknown)}")
    graph.update_state(config, {"review": review.model_dump()})
    return graph.invoke(None, config)
