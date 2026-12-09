"""Synthea CSV ingestion (ADR-006, ADR-007) and the compliant base pool (ADR-008)."""

import json
import random
import sys
from pathlib import Path
from typing import Literal

import pandas as pd

from app.schemas import AppConfig, Case, Requirements, load_config, load_requirements
from scripts.notes import new_plan, render

# Identifier columns (SSN, names, addresses, ...) are never read: only these are loaded (ADR-007).
ALLOWLIST = {
    "patients": ["Id", "BirthDate", "DeathDate", "Gender"],
    "conditions": ["PATIENT", "START", "STOP", "CODE", "DESCRIPTION"],
    "observations": ["PATIENT", "DATE", "CODE", "DESCRIPTION", "VALUE", "UNITS"],
    "encounters": ["PATIENT", "START"],
}
BMI_CODE = "39156-5"  # LOINC: body mass index
SMOKING_CODE = "72166-2"  # LOINC: tobacco smoking status
# Checked in order, so "never"/"former" win over the generic "smoker".
_SMOKING_MAP = (
    ("never", "never"),
    ("former", "former"),
    ("ex-smoker", "former"),
    ("every day", "current"),
    ("some day", "current"),
    ("smokes", "current"),  # Synthea's "Smokes tobacco daily (finding)" (ADR-007 amendment)
    ("current", "current"),
    ("smoker", "current"),
)
_CHUNK_ROWS = 500_000
POOL_SIZE = 40  # compliant bases per policy (ADR-008: 40 cases per policy)
# User decision at CHECKPOINT A: Synthea has no current smokers, so smoking is always augmented
# with the ADR-007 categorical.
SMOKING_WEIGHTS = {"never": 0.45, "former": 0.35, "current": 0.20}
BMI_RANGE = (35.0, 50.0)  # ADR-008 augmented BMI for the bariatric fallback
BASE_SERVICES = ["gastric_bypass", "duodenal_switch", "adjustable_banding"]


def load_synthea(csv_dir: Path) -> dict[str, pd.DataFrame]:
    """Load the allowlisted columns; headers matched case-insensitively, returned lower-case."""
    frames = {}
    for name, wanted in ALLOWLIST.items():
        path = Path(csv_dir) / f"{name}.csv"
        by_lower = {c.lower(): c for c in pd.read_csv(path, nrows=0).columns}
        missing = [w for w in wanted if w.lower() not in by_lower]
        if missing:
            raise ValueError(f"{path.name}: missing columns {missing}")
        read = pd.read_csv(
            path,
            usecols=[by_lower[w.lower()] for w in wanted],
            dtype=str,
            chunksize=_CHUNK_ROWS if name == "observations" else None,
        )
        # observations.csv is ~350 MB, so keep only the two codes the pipeline uses
        chunks = read if name == "observations" else [read]
        df = pd.concat(
            [c[c[by_lower["code"]].isin([BMI_CODE, SMOKING_CODE])] if name == "observations" else c
             for c in chunks]
        )  # fmt: skip
        df.columns = [c.lower() for c in df.columns]
        frames[name] = df[[w.lower() for w in wanted]].reset_index(drop=True)
    return frames


def map_smoking(value: str | None) -> Literal["current", "former", "never"] | None:
    if not isinstance(value, str):
        return None
    text = value.lower()
    return next((status for key, status in _SMOKING_MAP if key in text), None)


def _day(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, format="ISO8601").dt.tz_localize(None).dt.normalize()


def _latest_value(obs: pd.DataFrame, code: str, request_day: pd.Series) -> pd.Series:
    """VALUE of each patient's latest `code` observation dated on or before the request date."""
    o = obs[obs["code"] == code].assign(day=lambda d: _day(d["date"]))
    o = o.merge(request_day, left_on="patient", right_index=True)
    o = o[o["day"] <= o["request_day"]].sort_values("day", kind="stable")
    return o.drop_duplicates("patient", keep="last").set_index("patient")["value"]


def _none_for_nan(s: pd.Series) -> pd.Series:
    return s.astype(object).where(s.notna(), None)


def derive_patients(frames: dict[str, pd.DataFrame], cfg: AppConfig | None) -> pd.DataFrame:
    """One row per living patient with an encounter; identifiers are never loaded."""
    pts = frames["patients"]
    pts = pts[pts["deathdate"].isna()]
    enc = frames["encounters"]
    request_day = _day(enc["start"]).groupby(enc["patient"]).max().rename("request_day")
    df = pts.rename(columns={"id": "patient_id"}).merge(
        request_day, left_on="patient_id", right_index=True
    )
    birth, req = _day(df["birthdate"]), df["request_day"]
    had_birthday = (req.dt.month * 100 + req.dt.day) >= (birth.dt.month * 100 + birth.dt.day)
    df["age"] = req.dt.year - birth.dt.year - (~had_birthday).astype(int)
    df["sex"] = df["gender"].str.upper().where(lambda g: g.isin(["F", "M"]))
    df["request_date"] = req.dt.date

    obs, by_patient = frames["observations"], df["patient_id"]
    bmi = pd.to_numeric(_latest_value(obs, BMI_CODE, request_day), errors="coerce").round(1)
    df["bmi"] = _none_for_nan(by_patient.map(bmi))
    smoking = _latest_value(obs, SMOKING_CODE, request_day).map(map_smoking)
    df["smoking_status"] = _none_for_nan(by_patient.map(smoking))

    c = frames["conditions"]
    c = c.assign(start_day=_day(c["start"]), stop_day=_day(c["stop"]))
    c = c.merge(request_day, left_on="patient", right_index=True)
    active = c[(c["start_day"] <= c["request_day"])
               & (c["stop_day"].isna() | (c["stop_day"] > c["request_day"]))]  # fmt: skip
    conditions = active.groupby("patient")["description"].agg(lambda s: list(dict.fromkeys(s)))
    df["conditions"] = by_patient.map(conditions).map(lambda v: v if isinstance(v, list) else [])

    cols = ["patient_id", "request_date", "age", "sex", "bmi", "smoking_status", "conditions"]
    return df[cols].reset_index(drop=True)


def _base_case(row, policy_id: str, reqs: Requirements, facts: dict, service: str, rng) -> dict:
    """One compliant case: all labels MET, notes rendered from an all-done plan."""
    smoking = facts.get("smoking_status")
    plan = new_plan(policy_id, smoking, rng)
    note = render(policy_id, plan, smoking)
    field = reqs.policies[policy_id].note_field
    augmented = ["requested_service", f"notes.{field}"]
    augmented += [f"facts.{k}" for k in facts_augmented(facts)]
    return {
        "case_id": "",  # assigned below
        "policy_id": policy_id,
        "request_date": row.request_date.isoformat(),
        "requested_service": service,
        "patient": {"age": int(row.age), "sex": row.sex},
        "facts": facts,
        "notes": {field: note},
        "labels": {r.id: "MET" for r in reqs.for_policy(policy_id)},
        "provenance": {
            "synthea_patient_id": row.patient_id,
            "augmented_fields": augmented,
            "note_plan": plan,
            "mutations": [],
        },
    }


def facts_augmented(facts: dict) -> list[str]:
    out = [k for k in ("pack_years", "years_since_quit", "lung_symptoms", "ldct_order_present")
           if k in facts]  # fmt: skip
    out += [k for k in ("bmi", "smoking_status") if facts.get(f"{k}_source") == "augmented"]
    return out


def build_base_pool(
    derived: pd.DataFrame, reqs: Requirements, cfg: AppConfig, rng: random.Random
) -> tuple[list[dict], dict]:
    """Compliant bases for both policies (ADR-008). Returns (cases, eligible-count report)."""
    params = {r.id: r.params for r in reqs.requirements}
    patterns = [p.lower() for p in params["B2"]["comorbidity_patterns"]]
    lo, hi = params["L1"]["min_age"], params["L1"]["max_age"]
    min_bmi = params["B1"]["min_bmi"]
    rows = list(derived.itertuples(index=False))
    report: dict = {}
    cases: list[dict] = []

    # Bariatric: natural bases first, then comorbid patients with an augmented BMI.
    comorbid = [r for r in rows if any(p in c.lower() for p in patterns for c in r.conditions)]
    natural = [r for r in comorbid if r.bmi is not None and float(r.bmi) >= min_bmi]
    picked = [(r, False) for r in rng.sample(natural, min(POOL_SIZE, len(natural)))]
    if len(picked) < POOL_SIZE:
        rest = [r for r in comorbid if r not in natural]
        picked += [(r, True) for r in rng.sample(rest, min(POOL_SIZE - len(picked), len(rest)))]
    report["ncd_100_1"] = {"eligible": len(natural), "bmi_augmented": sum(a for _, a in picked)}
    for i, (row, aug) in enumerate(picked, 1):
        bmi = round(rng.uniform(*BMI_RANGE), 1) if aug else round(float(row.bmi), 1)
        facts = {"bmi": bmi, "bmi_source": "augmented" if aug else "synthea",
                 "conditions": list(row.conditions)}  # fmt: skip
        case = _base_case(row, "ncd_100_1", reqs, facts, rng.choice(BASE_SERVICES), rng)
        case["case_id"] = f"bar-{i:04x}"
        cases.append(case)

    # LDCT: smoking is augmented for every age-eligible patient (CHECKPOINT A decision).
    used = {row.patient_id for row, _ in picked}  # one patient never backs two cases
    in_age = [
        r for r in rows if r.age is not None and lo <= r.age <= hi and r.patient_id not in used
    ]
    natural_smokers = sum(r.smoking_status in ("current", "former") for r in in_age)
    drawn = [rng.choices(list(SMOKING_WEIGHTS), list(SMOKING_WEIGHTS.values()))[0] for _ in in_age]
    smokers = [(r, s) for r, s in zip(in_age, drawn, strict=True) if s != "never"]
    report["ncd_210_14"] = {"eligible": natural_smokers, "smoking_augmented": len(in_age)}
    for i, (row, status) in enumerate(rng.sample(smokers, min(POOL_SIZE, len(smokers))), 1):
        facts = {
            "smoking_status": status,
            "smoking_status_source": "augmented",
            "pack_years": round(rng.uniform(20, 60), 1),
            "years_since_quit": float(rng.randint(1, 15)) if status == "former" else None,
            "lung_symptoms": False,
            "ldct_order_present": True,
        }
        case = _base_case(row, "ncd_210_14", reqs, facts, "ldct_screening", rng)
        case["case_id"] = f"ldct-{i:04x}"
        cases.append(case)

    for policy_id in ("ncd_100_1", "ncd_210_14"):
        n = sum(c["policy_id"] == policy_id for c in cases)
        if n < POOL_SIZE:
            raise ValueError(f"{policy_id}: only {n} compliant bases, need {POOL_SIZE}")
    return [Case.model_validate(c).model_dump(mode="json") for c in cases], report


def main(argv: list[str] | None = None) -> int:
    cfg, reqs = load_config(), load_requirements()
    derived = derive_patients(load_synthea(Path(cfg.synthea.csv_dir)), cfg)
    cases, report = build_base_pool(derived, reqs, cfg, random.Random(cfg.seeds.augment))
    out = Path(cfg.paths.base_pool)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(c) + "\n" for c in cases), encoding="utf-8")
    print(json.dumps({"bases": len(cases), **report}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
