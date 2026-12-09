import json

import pytest
from fastapi.testclient import TestClient

from app.main import app

pytestmark = pytest.mark.slow
KEY, OTHER = "k-test", "k-other"


@pytest.fixture(scope="module")
def audit_path(tmp_path_factory):
    return tmp_path_factory.mktemp("audit") / "audit.jsonl"


@pytest.fixture(scope="module")
def client(audit_path):
    mp = pytest.MonkeyPatch()
    mp.setenv("CLAIMCHECK_AUDIT_PATH", str(audit_path))
    mp.setenv("CLAIMCHECK_API_KEYS", f"dr-test:{KEY},dr-other:{OTHER}")
    with TestClient(app, headers={"X-API-Key": KEY}) as c:
        yield c
    mp.undo()


def _case(client, policy="ncd_210_14"):
    return client.get("/cases", params={"policy_id": policy}).json()[0]["case_id"]


def _check(client, **body):
    return client.post("/check", json=body or {"case_id": _case(client)})


def _code(r, status):
    assert r.status_code == status, r.text
    return r.json()["error"]["code"]


def test_health(client) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["llm_backend"] == "stub"
    assert set(body["policies"]) == {"ncd_100_1", "ncd_210_14"} and body["disclaimer"]


def test_cases_lists_and_filters(client) -> None:
    allc = client.get("/cases").json()
    only = client.get("/cases", params={"policy_id": "ncd_100_1"}).json()
    assert 0 < len(only) < len(allc) and {c["policy_id"] for c in only} == {"ncd_100_1"}


def test_check_returns_awaiting_review(client) -> None:
    r = _check(client)
    body = r.json()
    assert r.status_code == 200 and body["state"] == "awaiting_review"
    assert body["thread_id"].startswith("t-") and body["report"]["disclaimer"]


def test_check_accepts_inline_packet(client, bariatric_packet) -> None:
    r = _check(client, packet=bariatric_packet.model_dump(mode="json"))
    assert r.status_code == 200 and r.json()["report"]["case_id"].startswith("packet-")


def test_error_codes(client, bariatric_packet) -> None:
    packet = bariatric_packet.model_dump(mode="json")
    mismatch = {**packet, "requested_service": "ldct_screening"}
    extra = {**packet, "name": "x"}
    assert _code(client.get("/cases", params={"policy_id": "zzz"}), 422) == "invalid_filter"
    assert _code(client.post("/check", json={}), 422) == "invalid_request"
    assert (
        _code(client.post("/check", json={"case_id": "bar-0001", "packet": packet}), 422)
        == "invalid_request"
    )
    assert _code(client.post("/check", json={"packet": extra}), 422) == "validation_error"
    assert _code(client.post("/check", json={"packet": mismatch}), 422) == "policy_service_mismatch"
    assert _code(client.post("/check", json={"case_id": "bar-9999"}), 404) == "case_not_found"
    review = {"thread_id": "t-nope", "decision": "approve", "reviewer": "dr-test"}
    assert _code(client.post("/review", json=review), 404) == "thread_not_found"


def test_review_error_codes_and_flow(client) -> None:
    body = _check(client).json()
    tid, rid = body["thread_id"], body["report"]["requirements"][0]["id"]
    base = {"thread_id": tid, "reviewer": "dr-test"}
    ov = {"requirement_id": rid, "status": "MET", "reason": "checked chart"}
    for bad in (
        {"decision": "override", "overrides": []},
        {"decision": "override", "overrides": [{**ov, "requirement_id": "ZZ"}]},
        {"decision": "approve", "overrides": [ov]},
    ):
        assert _code(client.post("/review", json={**base, **bad}), 422) == "invalid_override"
    done = client.post("/review", json={**base, "decision": "override", "overrides": [ov]})
    assert done.status_code == 200 and done.json()["state"] == "final"
    first = done.json()["report"]["requirements"][0]
    assert first["status"] == "MET" and first["override_reason"] == "checked chart"
    again = client.post("/review", json={**base, "decision": "approve"})
    assert _code(again, 409) == "already_reviewed"


def test_metrics_after_check(client) -> None:
    _check(client)
    text = client.get("/metrics").text
    assert "claimcheck_checks_total" in text and "claimcheck_check_latency_seconds" in text


def test_audit_log_has_check_and_review_lines(client, audit_path) -> None:
    events = [json.loads(ln)["event"] for ln in audit_path.read_text(encoding="utf-8").splitlines()]
    assert "check" in events and "review" in events


def test_unknown_route_and_method_codes(client) -> None:
    assert _code(client.get("/nope"), 404) == "not_found"
    assert _code(client.put("/health"), 405) == "method_not_allowed"


def test_auth_required_on_check_and_review(client) -> None:
    anon = {"X-API-Key": ""}
    bad = {"X-API-Key": "wrong"}
    body = {"case_id": _case(client)}
    assert _code(client.post("/check", json=body, headers=anon), 401) == "unauthorized"
    assert _code(client.post("/check", json=body, headers=bad), 401) == "unauthorized"
    review = {"thread_id": "t-x", "decision": "approve", "reviewer": "dr-test"}
    assert _code(client.post("/review", json=review, headers=bad), 401) == "unauthorized"
    assert client.get("/health", headers=anon).status_code == 200


def test_reviewer_must_match_principal_and_thread_owner(client) -> None:
    tid = _check(client).json()["thread_id"]
    spoof = {"thread_id": tid, "decision": "approve", "reviewer": "dr-other"}
    assert _code(client.post("/review", json=spoof), 403) == "reviewer_mismatch"
    other = {"X-API-Key": OTHER}
    mine = {"thread_id": tid, "decision": "approve", "reviewer": "dr-other"}
    assert _code(client.post("/review", json=mine, headers=other), 403) == "forbidden"
    ok = {"thread_id": tid, "decision": "approve", "reviewer": "dr-test"}
    assert client.post("/review", json=ok).status_code == 200


def test_no_keys_configured_fails_closed(client, monkeypatch) -> None:
    monkeypatch.delenv("CLAIMCHECK_API_KEYS")
    assert _code(client.post("/check", json={"case_id": _case(client)}), 401) == "unauthorized"
