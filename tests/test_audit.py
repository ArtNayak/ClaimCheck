import json
import threading

import pytest

from app.audit import check_event, redact, review_event, write_event
from app.schemas import Override, ReviewRequest

CHECK_KEYS = {
    "ts",
    "event",
    "thread_id",
    "case_id",
    "policy_id",
    "policy_version",
    "llm_backend",
    "prompt_version",
    "statuses",
    "summary",
    "fallback_count",
    "citation_flags",
    "latency_ms",
}
REVIEW_KEYS = {
    "ts",
    "event",
    "thread_id",
    "case_id",
    "decision",
    "reviewer",
    "overrides",
    "final_summary",
}


def _req(rid, status, **kw):
    return {"id": rid, "status": status, "evidence": "SECRET QUOTE", **kw}


def _report(**kw):
    return {
        "case_id": "case-1",
        "policy_id": "ncd_100_1",
        "policy_version": "5",
        "llm_backend": "stub",
        "summary": {"MET": 1, "NOT_MET": 1, "MISSING": 0, "NEEDS_REVIEW": 0},
        "requirements": [
            _req("B1", "MET"),
            _req("B3", "NOT_MET", fallback=True, citation_flag=True),
        ],
        **kw,
    }


def _state(**kw):
    return {"thread_id": "t-1", "packet": {"patient": {"age": 55}}, "report": _report(), **kw}


def test_redact_removes_identifier_shapes() -> None:
    text = "ssn 123-45-6789 mail a.b@x.org call +1 (555) 123-4567 on 2026-01-15 and 1/2/2026"
    out = redact(text, 500)
    for leak in ("123-45-6789", "a.b@x.org", "555", "2026-01-15", "1/2/2026"):
        assert leak not in out
    assert out.count("[REDACTED]") == 5


def test_redact_truncates() -> None:
    assert redact("x" * 100, 64) == "x" * 64


def test_redact_keeps_plain_text() -> None:
    assert redact("checked the chart", 500) == "checked the chart"


def test_check_event_keys_equal_allowlist() -> None:
    ev = check_event(_state(), "stub", "v4", 12.3)
    assert set(ev) == CHECK_KEYS
    assert ev["event"] == "check" and ev["ts"].endswith("Z")
    assert ev["statuses"] == {"B1": "MET", "B3": "NOT_MET"}
    assert ev["fallback_count"] == 1 and ev["citation_flags"] == ["B3"]
    assert ev["latency_ms"] == 12.3


def test_review_event_keys_and_override_shape() -> None:
    final = _report(
        requirements=[
            _req("B1", "MET"),
            _req("B3", "MET", overridden=True, original_status="NOT_MET"),
        ],
        summary={"MET": 2, "NOT_MET": 0, "MISSING": 0, "NEEDS_REVIEW": 0},
    )
    review = ReviewRequest(
        thread_id="t-1",
        decision="override",
        overrides=[Override(requirement_id="B3", status="MET", reason="seen on 2026-01-15")],
        reviewer="dr-test",
    )
    ev = review_event({"final_report": final}, review)
    assert set(ev) == REVIEW_KEYS
    assert ev["overrides"] == [
        {"requirement_id": "B3", "from": "NOT_MET", "to": "MET", "reason": "seen on [REDACTED]"}
    ]
    assert ev["final_summary"]["MET"] == 2


def test_write_event_appends_json_lines(tmp_path) -> None:
    p = tmp_path / "sub" / "a.jsonl"
    write_event({"b": 1, "a": 2}, str(p))
    write_event({"c": 3}, str(p))
    lines = p.read_text(encoding="utf-8").splitlines()
    assert lines[0] == '{"a": 2, "b": 1}' and json.loads(lines[1]) == {"c": 3}


def test_write_event_default_path_from_env(tmp_path, monkeypatch) -> None:
    p = tmp_path / "env.jsonl"
    monkeypatch.setenv("CLAIMCHECK_AUDIT_PATH", str(p))
    write_event({"x": 1})
    assert json.loads(p.read_text(encoding="utf-8")) == {"x": 1}


def test_concurrent_writes_leave_whole_lines(tmp_path) -> None:
    p = str(tmp_path / "c.jsonl")

    def work() -> None:
        for i in range(50):
            write_event({"i": i, "pad": "y" * 200}, p)

    threads = [threading.Thread(target=work) for _ in range(2)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    lines = open(p, encoding="utf-8").read().splitlines()
    assert len(lines) == 100
    assert all(json.loads(ln)["pad"] == "y" * 200 for ln in lines)


@pytest.mark.parametrize("field", ["evidence", "packet", "age"])
def test_check_event_never_contains_note_content(field) -> None:
    blob = json.dumps(check_event(_state(), "stub", "v4", 1.0))
    assert "SECRET QUOTE" not in blob and field not in blob


@pytest.mark.slow
def test_full_api_flow_leaks_no_note_text(tmp_path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from app.cases import load_packet
    from app.main import app

    path = tmp_path / "audit.jsonl"
    monkeypatch.setenv("CLAIMCHECK_AUDIT_PATH", str(path))
    monkeypatch.setenv("CLAIMCHECK_API_KEYS", "dr-test:k")
    with TestClient(app, headers={"X-API-Key": "k"}) as c:
        cid = c.get("/cases", params={"policy_id": "ncd_210_14"}).json()[0]["case_id"]
        packet = load_packet(c.app.state.cfg.paths.cases_dir, cid)
        body = c.post("/check", json={"case_id": cid}).json()
        rid = body["report"]["requirements"][0]["id"]
        review = {
            "thread_id": body["thread_id"],
            "decision": "override",
            "reviewer": "dr-test",
            "overrides": [{"requirement_id": rid, "status": "MET", "reason": "mail a@b.org"}],
        }
        assert c.post("/review", json=review).status_code == 200
    log = path.read_text(encoding="utf-8")
    note = (packet.notes.visit or packet.notes.prior_treatment or "").strip()
    assert note and note[:40] not in log and "a@b.org" not in log
    for line in log.splitlines():
        assert not ({"packet", "notes", "evidence", "facts", "patient"} & set(json.loads(line)))
    assert [json.loads(ln)["event"] for ln in log.splitlines()] == ["check", "review"]
