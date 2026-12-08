import pytest
from pydantic import ValidationError

from app.schemas import (
    STATUSES,
    CheckRequest,
    Override,
    Packet,
    RequirementResult,
    load_config,
    summarize,
)


def test_config_loads(cfg):
    assert cfg.llm.model
    assert cfg.eval.thresholds["structured_accuracy"] == 1.0
    assert cfg.seeds.split == 13


def test_llm_backend_env_override(monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "rules")
    assert load_config().llm.default_backend == "rules"


def test_llm_backend_env_invalid(monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "gpt")
    with pytest.raises(ValidationError):
        load_config()


def test_audit_path_env_override(monkeypatch):
    monkeypatch.setenv("CLAIMCHECK_AUDIT_PATH", "x/audit.jsonl")
    assert load_config().audit.path == "x/audit.jsonl"


def test_thirteen_requirements(reqs):
    ids = [r.id for r in reqs.requirements]
    assert len(ids) == 13 and len(set(ids)) == 13
    assert [r.id for r in reqs.for_policy("ncd_100_1")] == ["B1", "B2", "B3", "B4"]
    assert len(reqs.for_policy("ncd_210_14")) == 9


def test_note_requirements_have_rules_backend(reqs):
    for r in reqs.requirements:
        assert (r.check == "note") == (r.rules_backend is not None), r.id
    assert {r.id for r in reqs.requirements if r.check == "note"} == {
        "B3", "L6a", "L6b", "L6c", "L6d",
    }  # fmt: skip


def test_every_service_maps_to_one_policy(reqs):
    assert reqs.policy_for_service("gastric_balloon") == "ncd_100_1"
    assert reqs.policy_for_service("ldct_screening") == "ncd_210_14"
    owners = [s for p in reqs.policies.values() for s in p.services]
    assert len(owners) == len(set(owners)) == 6


def test_packet_rejects_extra_key(bariatric_packet):
    data = bariatric_packet.model_dump()
    data["patient"]["name"] = "x"
    with pytest.raises(ValidationError):
        Packet.model_validate(data)


def test_fixture_packets_validate(bariatric_packet, ldct_packet):
    assert bariatric_packet.policy_id == "ncd_100_1"
    assert ldct_packet.requested_service == "ldct_screening"


def test_check_request_needs_exactly_one(bariatric_packet):
    CheckRequest(case_id="ldct-0a1b")
    CheckRequest(packet=bariatric_packet)
    with pytest.raises(ValidationError):
        CheckRequest()
    with pytest.raises(ValidationError):
        CheckRequest(case_id="ldct-0a1b", packet=bariatric_packet)


@pytest.mark.parametrize("case_id", ["../etc/passwd", "ldct-../x", "LDCT-0a1b", "ldct-0a1b/x"])
def test_check_request_rejects_unsafe_case_id(case_id):
    with pytest.raises(ValidationError):
        CheckRequest(case_id=case_id)


@pytest.mark.parametrize("reason", ["", "   "])
def test_override_blank_reason_rejected(reason):
    with pytest.raises(ValidationError):
        Override(requirement_id="B1", status="MET", reason=reason)


def test_summarize_always_four_keys():
    assert summarize([]) == dict.fromkeys(STATUSES, 0)
    r = RequirementResult(id="B1", description="d", status="MET", method="rules")
    assert summarize([r, r])["MET"] == 2
