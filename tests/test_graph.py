import pytest

from app.graph import build_graph, start_check
from app.llm import get_backend
from app.schemas import Report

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
