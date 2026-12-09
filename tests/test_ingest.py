from datetime import date

import pandas as pd
import pytest

from scripts.augment import ALLOWLIST, derive_patients, load_synthea, map_smoking

BMI, SMOKING = "39156-5", "72166-2"
IDENTIFIERS = {"ssn", "drivers", "passport", "first", "last", "address", "city"}


def _write(tmp_path, name, rows, columns):
    pd.DataFrame(rows, columns=columns).to_csv(tmp_path / f"{name}.csv", index=False)


@pytest.fixture
def csv_dir(tmp_path):
    """Synthea-shaped CSVs, upper-case headers, with identifier columns that must never load."""
    _write(
        tmp_path,
        "patients",
        [
            [
                "p1",
                "1960-07-01",
                None,
                "999-00-0001",
                "S1",
                "X1",
                "Ann",
                "Roe",
                "1 Main St",
                "Town",
                "F",
            ],
            [
                "p2",
                "1950-06-01",
                None,
                "999-00-0002",
                "S2",
                "X2",
                "Bob",
                "Poe",
                "2 Main St",
                "Town",
                "M",
            ],
            [
                "p3",
                "1955-01-01",
                "2019-05-05",
                "999-00-0003",
                "S3",
                "X3",
                "Cy",
                "Doe",
                "3 Main St",
                "Town",
                "M",
            ],
            [
                "p4",
                "1957-01-01",
                None,
                "999-00-0004",
                "S4",
                "X4",
                "Di",
                "Foe",
                "4 Main St",
                "Town",
                "F",
            ],
        ],
        [
            "Id",
            "BIRTHDATE",
            "DEATHDATE",
            "SSN",
            "DRIVERS",
            "PASSPORT",
            "FIRST",
            "LAST",
            "ADDRESS",
            "CITY",
            "GENDER",
        ],
    )
    _write(
        tmp_path,
        "encounters",
        [
            ["e1", "2019-03-01T10:00:00Z", "p1"],
            ["e2", "2020-06-01T09:30:00Z", "p1"],
            ["e3", "2020-06-01T08:00:00Z", "p2"],
            ["e4", "2018-01-01T08:00:00Z", "p3"],
        ],
        ["Id", "START", "PATIENT"],
    )
    _write(
        tmp_path,
        "observations",
        [
            ["2019-01-01T08:00:00Z", "p1", BMI, "Body Mass Index", "30.04", "kg/m2"],
            ["2020-01-01T08:00:00Z", "p1", BMI, "Body Mass Index", "36.46", "kg/m2"],
            ["2021-01-01T08:00:00Z", "p1", BMI, "Body Mass Index", "40.0", "kg/m2"],
            [
                "2018-01-01T08:00:00Z",
                "p1",
                SMOKING,
                "Tobacco smoking status",
                "Current every day smoker",
                None,
            ],
            [
                "2020-02-01T08:00:00Z",
                "p1",
                SMOKING,
                "Tobacco smoking status",
                "Former smoker",
                None,
            ],
            ["2021-02-01T08:00:00Z", "p1", SMOKING, "Tobacco smoking status", "Never smoker", None],
            ["2020-01-01T08:00:00Z", "p1", "8302-2", "Body Height", "170", "cm"],
        ],
        ["DATE", "PATIENT", "CODE", "DESCRIPTION", "VALUE", "UNITS"],
    )
    _write(
        tmp_path,
        "conditions",
        [
            ["2015-01-01", None, "p1", "1", "Essential hypertension (disorder)"],
            ["2020-01-01", "2020-03-01", "p1", "2", "Acute bronchitis (disorder)"],
            ["2020-05-01", "2022-01-01", "p1", "3", "Diabetes mellitus type 2 (disorder)"],
            ["2021-01-01", None, "p1", "4", "Future condition"],
        ],
        ["START", "STOP", "PATIENT", "CODE", "DESCRIPTION"],
    )
    return tmp_path


def test_load_keeps_only_allowlisted_columns(csv_dir):
    frames = load_synthea(csv_dir)
    for name, wanted in ALLOWLIST.items():
        assert list(frames[name].columns) == [w.lower() for w in wanted]
    loaded = {c for df in frames.values() for c in df.columns}
    assert not loaded & IDENTIFIERS


def test_load_matches_headers_case_insensitively(tmp_path):
    _write(
        tmp_path,
        "patients",
        [["p1", "1960-07-01", None, "F"]],
        ["Id", "BirthDate", "DeathDate", "Gender"],
    )
    _write(tmp_path, "encounters", [["p1", "2020-01-01T00:00:00Z"]], ["patient", "start"])
    _write(
        tmp_path, "observations", [], ["Date", "Patient", "Code", "Description", "Value", "Units"]
    )
    _write(tmp_path, "conditions", [], ["Start", "Stop", "Patient", "Code", "Description"])
    assert list(load_synthea(tmp_path)["patients"].columns) == [
        "id",
        "birthdate",
        "deathdate",
        "gender",
    ]


def test_load_drops_observation_codes_it_never_uses(csv_dir):
    obs = load_synthea(csv_dir)["observations"]
    assert set(obs["code"]) == {BMI, SMOKING}


def test_dead_and_encounterless_patients_excluded(csv_dir):
    out = derive_patients(load_synthea(csv_dir), None)
    assert set(out["patient_id"]) == {"p1", "p2"}  # p3 dead, p4 has no encounter


def test_derived_columns_hold_no_identifiers(csv_dir):
    out = derive_patients(load_synthea(csv_dir), None)
    assert list(out.columns) == [
        "patient_id",
        "request_date",
        "age",
        "sex",
        "bmi",
        "smoking_status",
        "conditions",
    ]


def test_request_date_is_latest_encounter_day_and_age_is_whole_years(csv_dir):
    out = derive_patients(load_synthea(csv_dir), None).set_index("patient_id")
    assert out.loc["p1", "request_date"] == date(2020, 6, 1)
    assert out.loc["p1", "age"] == 59  # birthday 1 July is still ahead
    assert out.loc["p2", "age"] == 70  # birthday falls exactly on the request date
    assert out.loc["p1", "sex"] == "F" and out.loc["p2", "sex"] == "M"


def test_latest_observation_on_or_before_request_date(csv_dir):
    out = derive_patients(load_synthea(csv_dir), None).set_index("patient_id")
    assert out.loc["p1", "bmi"] == 36.5  # 36.46 rounded; the 2021 value is after the request
    assert out.loc["p1", "smoking_status"] == "former"
    assert out.loc["p2", "bmi"] is None and out.loc["p2", "smoking_status"] is None


def test_only_conditions_active_on_request_date(csv_dir):
    out = derive_patients(load_synthea(csv_dir), None).set_index("patient_id")
    assert out.loc["p1", "conditions"] == [
        "Essential hypertension (disorder)",
        "Diabetes mellitus type 2 (disorder)",
    ]
    assert out.loc["p2", "conditions"] == []


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("Never smoker", "never"),
        ("Former smoker", "former"),
        ("Ex-smoker", "former"),
        ("Current every day smoker", "current"),
        ("Current some day smoker", "current"),
        ("Never smoked tobacco (finding)", "never"),
        ("Ex-smoker (finding)", "former"),
        ("Smokes tobacco daily (finding)", "current"),
        ("Unknown if ever smoked", None),
        ("", None),
        (None, None),
        (float("nan"), None),
    ],
)
def test_map_smoking(value, expected):
    assert map_smoking(value) == expected


def _derived(n=120):
    from datetime import date

    return pd.DataFrame(
        {
            "patient_id": [f"p{i}" for i in range(n)],
            "request_date": [date(2026, 1, 15)] * n,
            "age": [50 + i % 28 for i in range(n)],
            "sex": ["F", "M"] * (n // 2),
            "bmi": [36.0 if i < 10 else 28.0 for i in range(n)],
            "smoking_status": ["never"] * n,
            "conditions": [["Essential hypertension (disorder)"]] * n,
        }
    )


def test_base_pool_compliant_seeded_and_augmented(cfg, reqs):
    import random

    from app.schemas import Case
    from scripts.augment import POOL_SIZE, build_base_pool

    cases, report = build_base_pool(_derived(), reqs, cfg, random.Random(7))
    again, _ = build_base_pool(_derived(), reqs, cfg, random.Random(7))
    assert cases == again
    for policy in ("ncd_100_1", "ncd_210_14"):
        assert sum(c["policy_id"] == policy for c in cases) == POOL_SIZE
    assert report["ncd_100_1"] == {"eligible": 10, "bmi_augmented": POOL_SIZE - 10}
    for c in cases:
        assert set(Case.model_validate(c).labels.values()) == {"MET"}
        assert c["provenance"]["mutations"] == []
        if c["policy_id"] == "ncd_100_1":
            assert c["notes"]["prior_treatment"] and c["facts"]["bmi"] >= 35.0
        else:
            assert c["facts"]["smoking_status_source"] == "augmented"
            assert (c["facts"]["years_since_quit"] is None) == (
                c["facts"]["smoking_status"] == "current"
            )
