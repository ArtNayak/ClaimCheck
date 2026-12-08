"""Synthea CSV ingestion (ADR-006, ADR-007). The base-pool builder is added in P2-T2."""

from pathlib import Path
from typing import Literal

import pandas as pd

from app.schemas import AppConfig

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
