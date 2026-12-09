import pytest

from app.graph import (
    AlreadyReviewed,
    InvalidOverride,
    ThreadNotFound,
    build_graph,
    start_check,
    submit_review,
)
from app.llm import get_backend
from app.schemas import Override, Report, ReviewRequest

pytestmark = pytest.mark.slow


@pytest.fixture
def graph(cfg, reqs, retriever):
    return build_graph(reqs, cfg, "stub", get_backend("stub", cfg.llm), retriever)


@pytest.fixture(params=["bariatric_packet", "ldct_packet"])
def packet(request):
    return request.getfixturevalue(request.param)


def test_start_awaits_review_and_report_validates(graph, packet) -> None:
    tid, values = start_check(graph, packet)
    assert tid.startswith("t-") and len(tid) == 14
    snap = graph.get_state({"configurable": {"thread_id": tid}})
    assert snap.next == ("finalize",)
    assert "final_report" not in values
    report = Report.model_validate(values["report"])
    assert report.llm_backend == "stub"
    assert report.policy_id == packet.policy_id
    assert report.policy_version == {"ncd_100_1": "5", "ncd_210_14": "2"}[packet.policy_id]
    assert sum(report.summary.values()) == len(report.requirements)


def test_report_lists_each_requirement_once_in_catalogue_order(graph, packet, reqs) -> None:
    _, values = start_check(graph, packet)
    ids = [r["id"] for r in values["report"]["requirements"]]
    assert ids == [r.id for r in reqs.for_policy(packet.policy_id)]


def test_packet_without_case_id_gets_generated_one(graph, packet) -> None:
    _, values = start_check(graph, packet)
    assert values["case_id"].startswith("packet-")
    assert values["report"]["case_id"] == values["case_id"]


def test_timings_recorded_per_node(graph, packet) -> None:
    _, values = start_check(graph, packet)
    assert set(values["timings_ms"]) == {
        "load_case",
        "select_policy",
        "check_rules",
        "check_notes",
        "attach_citations",
        "assemble_report",
    }


def test_low_citation_score_sets_flag_but_not_status(retriever, packet, graph, monkeypatch) -> None:
    _, before = start_check(graph, packet)
    monkeypatch.setattr(retriever, "cfg", retriever.cfg.model_copy(update={"min_score": 2.0}))
    _, after = start_check(graph, packet)
    assert all(
        r["citation_flag"] and r["citation"] is None for r in after["report"]["requirements"]
    )
    assert [r["status"] for r in after["report"]["requirements"]] == [
        r["status"] for r in before["report"]["requirements"]
    ]


def _review(tid, decision="approve", overrides=()):
    return ReviewRequest(
        thread_id=tid, decision=decision, overrides=list(overrides), reviewer="dr-test"
    )


def _ov(rid, status="NOT_MET", reason="checked chart"):
    return Override(requirement_id=rid, status=status, reason=reason)


def test_approve_keeps_report_unchanged(graph, packet) -> None:
    tid, values = start_check(graph, packet)
    final = submit_review(graph, _review(tid))
    assert final["finalized"] is True
    assert final["final_report"] == values["report"]
    assert graph.get_state({"configurable": {"thread_id": tid}}).next == ()


def test_override_changes_status_keeps_original_and_recomputes_summary(graph, packet) -> None:
    tid, values = start_check(graph, packet)
    first = values["report"]["requirements"][0]
    new = "NOT_MET" if first["status"] != "NOT_MET" else "MET"
    final = submit_review(graph, _review(tid, "override", [_ov(first["id"], new)]))["final_report"]
    got = final["requirements"][0]
    assert (got["status"], got["original_status"], got["overridden"]) == (
        new,
        first["status"],
        True,
    )
    assert got["override_reason"] == "checked chart"
    assert all(not r["overridden"] for r in final["requirements"][1:])
    assert sum(final["summary"].values()) == len(final["requirements"])
    assert final["summary"][new] == sum(r["status"] == new for r in final["requirements"])
    assert final["summary"] != values["report"]["summary"]


def test_second_review_is_rejected(graph, packet) -> None:
    tid, _ = start_check(graph, packet)
    submit_review(graph, _review(tid))
    with pytest.raises(AlreadyReviewed):
        submit_review(graph, _review(tid))


def test_unknown_thread(graph) -> None:
    with pytest.raises(ThreadNotFound):
        submit_review(graph, _review("t-000000000000"))


def test_invalid_overrides_are_rejected_and_thread_stays_open(graph, packet) -> None:
    tid, values = start_check(graph, packet)
    rid = values["report"]["requirements"][0]["id"]
    bad = [
        _review(tid, "override", [_ov("ZZ")]),
        _review(tid, "override", [_ov(rid), _ov(rid, "MET")]),
        _review(tid, "approve", [_ov(rid)]),
        _review(tid, "override", []),
    ]
    for r in bad:
        with pytest.raises(InvalidOverride):
            submit_review(graph, r)
    assert graph.get_state({"configurable": {"thread_id": tid}}).next == ("finalize",)
    assert submit_review(graph, _review(tid))["finalized"] is True


def test_backend_failure_falls_back_instead_of_crashing(cfg, reqs, retriever, packet) -> None:
    class Boom:
        def complete(self, *a):
            raise RuntimeError("down")

    g = build_graph(reqs, cfg, "ollama", Boom(), retriever)
    _, values = start_check(g, packet)
    note_ids = {r.id for r in reqs.for_policy(packet.policy_id) if r.check == "note"}
    got = {r["id"]: r for r in values["report"]["requirements"]}
    assert all(
        got[i]["status"] == "NEEDS_REVIEW" and got[i]["fallback_reason"] == "backend_error"
        for i in note_ids
    )
    assert all(r["fallback"] is False for i, r in got.items() if i not in note_ids)
