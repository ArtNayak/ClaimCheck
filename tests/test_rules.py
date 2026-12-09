import pytest

from app.rules import (
    RULES,
    check_b1,
    check_b2,
    check_b4,
    check_l1,
    check_l2,
    check_l3,
    check_l4,
    check_l5,
    evaluate_rules,
)
from app.schemas import Packet


def params(reqs, rid: str) -> dict:
    return next(r for r in reqs.requirements if r.id == rid).params


def packet(policy: str = "ncd_100_1", service: str = "gastric_bypass", **parts) -> Packet:
    return Packet.model_validate(
        {
            "policy_id": policy,
            "request_date": "2026-01-15",
            "requested_service": service,
            "patient": parts.get("patient", {}),
            "facts": parts.get("facts", {}),
            "notes": parts.get("notes", {}),
        }
    )


def ldct(**kw) -> Packet:
    return packet("ncd_210_14", "ldct_screening", **kw)


# --- B1 ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bmi, status",
    [(34.9, "NOT_MET"), (35.0, "MET"), (38.4, "MET"), (None, "MISSING")],
)
def test_b1_boundary(reqs, bmi, status):
    p = packet(facts={"bmi": bmi, "bmi_source": "synthea" if bmi else None})
    assert check_b1(p, params(reqs, "B1"))[0] == status


def test_b1_evidence(reqs):
    prm = params(reqs, "B1")
    p = packet(facts={"bmi": 38.4, "bmi_source": "synthea"})
    assert check_b1(p, prm) == ("MET", "BMI 38.4 (synthea)")
    p = packet(facts={"bmi": 40.1, "bmi_source": "augmented"})
    assert check_b1(p, prm)[1] == "BMI 40.1 (augmented)"
    assert check_b1(packet(), prm) == ("MISSING", None)


# --- B2 ------------------------------------------------------------------------------------


def test_b2_cells(reqs):
    prm = params(reqs, "B2")
    hit = packet(facts={"conditions": ["Anemia (disorder)", "Diabetes mellitus type 2 (disorder)"]})
    assert check_b2(hit, prm) == ("MET", "Comorbidity: Diabetes mellitus type 2 (disorder)")
    miss = packet(facts={"conditions": ["Anemia (disorder)", "Acute bronchitis (disorder)"]})
    assert check_b2(miss, prm) == ("MISSING", "No listed comorbidity among 2 conditions")
    assert check_b2(packet(), prm) == ("MISSING", "No listed comorbidity among 0 conditions")


def test_b2_empty_list_is_missing(reqs, bariatric_packet):
    p = bariatric_packet.model_copy(
        update={"facts": bariatric_packet.facts.model_copy(update={"conditions": []})}
    )
    assert check_b2(p, params(reqs, "B2")) == (
        "MISSING",
        "No listed comorbidity among 0 conditions",
    )
    (res,) = [r for r in evaluate_rules(p, reqs.for_policy("ncd_100_1")) if r.id == "B2"]
    assert res.status == "MISSING"


def test_b2_conditions_without_match_is_missing_not_not_met(reqs):
    conds = ["Anemia (disorder)", "Acute bronchitis (disorder)", "Fracture of rib"]
    p = packet(facts={"conditions": conds})
    assert check_b2(p, params(reqs, "B2")) == (
        "MISSING",
        "No listed comorbidity among 3 conditions",
    )
    (res,) = [r for r in evaluate_rules(p, reqs.for_policy("ncd_100_1")) if r.id == "B2"]
    assert res.status == "MISSING"


def test_b2_matches_by_config_list(reqs):
    p = packet(facts={"conditions": ["Anemia (disorder)", "Hyperlipidemia"]})
    assert check_b2(p, params(reqs, "B2"))[0] == "MISSING"
    assert check_b2(p, {"comorbidity_patterns": ["HYPERLIPIDEMIA"]}) == (
        "MET",
        "Comorbidity: Hyperlipidemia",
    )


def test_b2_case_insensitive_first_match_and_never_not_met(reqs):
    prm = params(reqs, "B2")
    p = packet(facts={"conditions": ["SLEEP APNEA (disorder)", "Essential Hypertension"]})
    assert check_b2(p, prm) == ("MET", "Comorbidity: SLEEP APNEA (disorder)")
    for conds in ([], ["Anemia"], ["Hypertension"]):
        assert check_b2(packet(facts={"conditions": conds}), prm)[0] in ("MET", "MISSING")


# --- B4 ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "service, status",
    [
        ("gastric_bypass", "MET"),
        ("duodenal_switch", "MET"),
        ("adjustable_banding", "MET"),
        ("sleeve_gastrectomy", "NEEDS_REVIEW"),
        ("gastric_balloon", "NOT_MET"),
    ],
)
def test_b4_all_services(reqs, service, status):
    p = packet(service=service)
    assert check_b4(p, params(reqs, "B4")) == (status, f"Requested service: {service}")


# --- L1 ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "age, status",
    [(49, "NOT_MET"), (50, "MET"), (61, "MET"), (77, "MET"), (78, "NOT_MET"), (None, "MISSING")],
)
def test_l1_boundary(reqs, age, status):
    assert check_l1(ldct(patient={"age": age}), params(reqs, "L1"))[0] == status


def test_l1_evidence(reqs):
    prm = params(reqs, "L1")
    assert check_l1(ldct(patient={"age": 61}), prm) == ("MET", "Age 61 at request date")
    assert check_l1(ldct(), prm) == ("MISSING", None)


# --- L2 ------------------------------------------------------------------------------------


def test_l2_cells(reqs):
    prm = params(reqs, "L2")
    assert check_l2(ldct(facts={"lung_symptoms": False}), prm) == ("MET", "Lung symptoms: no")
    assert check_l2(ldct(facts={"lung_symptoms": True}), prm) == ("NOT_MET", "Lung symptoms: yes")
    assert check_l2(ldct(), prm) == ("MISSING", None)


# --- L3 ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "py, status",
    [(19.9, "NOT_MET"), (20.0, "MET"), (32.5, "MET"), (None, "MISSING")],
)
def test_l3_boundary(reqs, py, status):
    assert check_l3(ldct(facts={"pack_years": py}), params(reqs, "L3"))[0] == status


def test_l3_evidence(reqs):
    prm = params(reqs, "L3")
    assert check_l3(ldct(facts={"pack_years": 32.5}), prm) == ("MET", "Pack-years: 32.5")
    assert check_l3(ldct(), prm) == ("MISSING", None)


# --- L4 ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "facts, status, evidence",
    [
        ({"smoking_status": "current"}, "MET", "Smoking status: current"),
        (
            {"smoking_status": "current", "years_since_quit": 3.0},
            "MET",
            "Smoking status: current",
        ),
        (
            {"smoking_status": "former", "years_since_quit": 12.0},
            "MET",
            "Smoking status: former, quit 12 years ago",
        ),
        (
            {"smoking_status": "former", "years_since_quit": 15.0},
            "MET",
            "Smoking status: former, quit 15 years ago",
        ),
        (
            {"smoking_status": "former", "years_since_quit": 16.0},
            "NOT_MET",
            "Smoking status: former, quit 16 years ago",
        ),
        ({"smoking_status": "never"}, "NOT_MET", "Smoking status: never"),
        ({"smoking_status": "former"}, "MISSING", None),
        ({}, "MISSING", None),
    ],
)
def test_l4_cells(reqs, facts, status, evidence):
    assert check_l4(ldct(facts=facts), params(reqs, "L4")) == (status, evidence)


# --- L5 ------------------------------------------------------------------------------------


def test_l5_cells(reqs):
    prm = params(reqs, "L5")
    assert check_l5(ldct(facts={"ldct_order_present": True}), prm) == ("MET", "LDCT order present")
    assert check_l5(ldct(facts={"ldct_order_present": False}), prm) == (
        "MISSING",
        "No LDCT order in packet",
    )
    assert check_l5(ldct(), prm) == ("MISSING", None)


# --- evaluate_rules ------------------------------------------------------------------------


def test_rules_table_has_eight_entries():
    assert set(RULES) == {"B1", "B2", "B4", "L1", "L2", "L3", "L4", "L5"}


def test_evaluate_rules_only_rule_reqs_in_catalogue_order(reqs, bariatric_packet):
    out = evaluate_rules(bariatric_packet, reqs.for_policy("ncd_100_1"))
    assert [r.id for r in out] == ["B1", "B2", "B4"]
    assert all(r.method == "rules" and r.citation is None for r in out)
    by_id = {r.id: r for r in reqs.requirements}
    assert [r.description for r in out] == [by_id[r.id].text for r in out]


def test_evaluate_rules_ldct(reqs):
    p = ldct(
        patient={"age": 61},
        facts={
            "smoking_status": "former",
            "years_since_quit": 12.0,
            "pack_years": 32.5,
            "lung_symptoms": False,
            "ldct_order_present": True,
        },
    )
    out = evaluate_rules(p, reqs.for_policy("ncd_210_14"))
    assert [(r.id, r.status) for r in out] == [(i, "MET") for i in ("L1", "L2", "L3", "L4", "L5")]
    assert out[3].evidence == "Smoking status: former, quit 12 years ago"


def test_rules_read_params_not_constants(reqs):
    p = ldct(patient={"age": 60})
    assert check_l1(p, {"min_age": 61, "max_age": 77})[0] == "NOT_MET"
    assert check_l1(p, {"min_age": 50, "max_age": 59})[0] == "NOT_MET"
    assert (
        check_b1(packet(facts={"bmi": 36.0, "bmi_source": "synthea"}), {"min_bmi": 40.0})[0]
        == "NOT_MET"
    )


# --- label consistency (P3-T3) -------------------------------------------------------------

from app.cases import list_cases, load_case_with_labels, load_packet  # noqa: E402


def test_rules_agree_with_labels_on_all_cases(cfg, reqs):
    cases_dir = cfg.paths.cases_dir
    summaries = list_cases(cases_dir)
    assert len(summaries) == 80
    for s in summaries:
        labels = load_case_with_labels(cases_dir, s.case_id).labels
        got = evaluate_rules(load_packet(cases_dir, s.case_id), reqs.for_policy(s.policy_id))
        assert got, s.case_id
        assert {r.id: r.status for r in got} == {r.id: labels[r.id] for r in got}, s.case_id
