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
