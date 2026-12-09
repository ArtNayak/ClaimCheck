import os
from datetime import date

import pytest

os.environ["LLM_BACKEND"] = "stub"

from app.schemas import (  # noqa: E402
    AppConfig,
    Facts,
    Notes,
    Packet,
    Patient,
    Requirements,
    load_config,
    load_requirements,
)


@pytest.fixture(scope="session")
def cfg() -> AppConfig:
    return load_config()


@pytest.fixture(scope="session")
def reqs() -> Requirements:
    return load_requirements()


@pytest.fixture(scope="session")
def retriever(cfg, reqs, tmp_path_factory):
    """Slow: loads the embedding model. Uses a tmp index so it never touches data/index."""
    from app.retrieval import Retriever

    rcfg = cfg.retrieval.model_copy(update={"index_dir": str(tmp_path_factory.mktemp("index"))})
    return Retriever(rcfg, reqs)


@pytest.fixture
def bariatric_packet() -> Packet:
    return Packet(
        policy_id="ncd_100_1",
        request_date=date(2026, 1, 15),
        requested_service="gastric_bypass",
        patient=Patient(age=55, sex="F"),
        facts=Facts(
            bmi=41.0,
            bmi_source="synthea",
            conditions=["Essential hypertension"],
        ),
        notes=Notes(
            prior_treatment=(
                "Completed a physician-supervised weight management program for six months. "
                "Treatment was unsuccessful and the weight was regained."
            )
        ),
    )


@pytest.fixture
def ldct_packet() -> Packet:
    return Packet(
        policy_id="ncd_210_14",
        request_date=date(2026, 1, 15),
        requested_service="ldct_screening",
        patient=Patient(age=62, sex="M"),
        facts=Facts(
            smoking_status="former",
            smoking_status_source="synthea",
            pack_years=30.0,
            years_since_quit=5.0,
            lung_symptoms=False,
            ldct_order_present=True,
        ),
        notes=Notes(
            visit=(
                "Counseling and shared decision-making visit held; patient is eligible "
                "for screening. Reviewed one decision aid with the patient. Discussed "
                "adherence to annual screening, the impact of comorbidities, and "
                "willingness to undergo diagnosis and treatment. "
                "Counseled on smoking abstinence and cessation."
            )
        ),
    )


@pytest.fixture(scope="session")
def derived():
    """Synthetic stand-in for derive_patients output: 10 natural bariatric bases, rest need BMI."""
    import pandas as pd

    n = 240
    return pd.DataFrame(
        {
            "patient_id": [f"p{i}" for i in range(n)],
            "request_date": [date(2026, 1, 15)] * n,
            "age": [50 + i % 28 for i in range(n)],
            "sex": ["F", "M"] * (n // 2),
            "bmi": [36.0 if i < 10 else 28.0 for i in range(n)],
            "smoking_status": ["never"] * n,
            "conditions": [["Essential hypertension (disorder)", "Anemia (disorder)"]] * n,
        }
    )


@pytest.fixture(scope="session")
def base_pool(cfg, reqs, derived):
    import random

    from scripts.augment import build_base_pool

    return build_base_pool(derived, reqs, cfg, random.Random(7))[0]
