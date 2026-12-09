"""Deterministic requirement checks: a direct transcription of the ADR-005 table (M4)."""

from collections.abc import Callable

from app.schemas import Packet, RequirementResult, RequirementSpec, Status

RuleFn = Callable[[Packet, dict], tuple[Status, str | None]]  # (status, evidence)


def check_b1(p: Packet, params: dict) -> tuple[Status, str | None]:
    bmi = p.facts.bmi
    if bmi is None:
        return "MISSING", None
    status: Status = "MET" if bmi >= params["min_bmi"] else "NOT_MET"
    return status, f"BMI {bmi:g} ({p.facts.bmi_source})"


def check_b2(p: Packet, params: dict) -> tuple[Status, str | None]:
    patterns = [x.lower() for x in params["comorbidity_patterns"]]
    conditions = p.facts.conditions
    hit = next((c for c in conditions if any(x in c.lower() for x in patterns)), None)
    if hit is None:
        return "MISSING", f"No listed comorbidity among {len(conditions)} conditions"
    return "MET", f"Comorbidity: {hit}"


def check_b4(p: Packet, params: dict) -> tuple[Status, str | None]:
    service = p.requested_service
    return params["service_status"][service], f"Requested service: {service}"


def check_l1(p: Packet, params: dict) -> tuple[Status, str | None]:
    age = p.patient.age
    if age is None:
        return "MISSING", None
    ok = params["min_age"] <= age <= params["max_age"]
    return ("MET" if ok else "NOT_MET"), f"Age {age} at request date"


def check_l2(p: Packet, params: dict) -> tuple[Status, str | None]:
    symptoms = p.facts.lung_symptoms
    if symptoms is None:
        return "MISSING", None
    return ("NOT_MET" if symptoms else "MET"), f"Lung symptoms: {'yes' if symptoms else 'no'}"


def check_l3(p: Packet, params: dict) -> tuple[Status, str | None]:
    py = p.facts.pack_years
    if py is None:
        return "MISSING", None
    return ("MET" if py >= params["min_pack_years"] else "NOT_MET"), f"Pack-years: {py:g}"


def check_l4(p: Packet, params: dict) -> tuple[Status, str | None]:
    status, years = p.facts.smoking_status, p.facts.years_since_quit
    if status is None or (status == "former" and years is None):
        return "MISSING", None
    if status == "former":
        ok = years <= params["max_years_since_quit"]
        return ("MET" if ok else "NOT_MET"), f"Smoking status: former, quit {years:g} years ago"
    return ("MET" if status == "current" else "NOT_MET"), f"Smoking status: {status}"


def check_l5(p: Packet, params: dict) -> tuple[Status, str | None]:
    order = p.facts.ldct_order_present
    if order is None:
        return "MISSING", None
    return ("MET", "LDCT order present") if order else ("MISSING", "No LDCT order in packet")


RULES: dict[str, RuleFn] = {
    "B1": check_b1,
    "B2": check_b2,
    "B4": check_b4,
    "L1": check_l1,
    "L2": check_l2,
    "L3": check_l3,
    "L4": check_l4,
    "L5": check_l5,
}


def evaluate_rules(packet: Packet, reqs: list[RequirementSpec]) -> list[RequirementResult]:
    """Results for the `check == "rules"` requirements only, in the order given."""
    out = []
    for req in reqs:
        if req.check != "rules":
            continue
        status, evidence = RULES[req.id](packet, req.params)
        out.append(
            RequirementResult(
                id=req.id,
                description=req.text,
                status=status,
                method="rules",
                evidence=evidence,
            )
        )
    return out
