"""Data contracts and config loading (MODULES M1, ADR-004)."""

import os
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal, get_args

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Status = Literal["MET", "NOT_MET", "MISSING", "NEEDS_REVIEW"]
STATUSES: tuple[Status, ...] = get_args(Status)
PolicyId = Literal["ncd_100_1", "ncd_210_14"]
Service = Literal[
    "gastric_bypass",
    "duodenal_switch",
    "adjustable_banding",
    "sleeve_gastrectomy",
    "gastric_balloon",
    "ldct_screening",
]


CASE_ID_PATTERN = r"^[a-z]+-[0-9a-f]{4,8}$"  # also what keeps a case_id from escaping cases_dir


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- config models ---
class LLMConfig(_Strict):
    default_backend: Literal["ollama", "gemini", "rules", "stub"]
    ollama_url: str
    model: str
    gemini_model: str
    temperature: float
    seed: int
    num_ctx: int
    timeout_s: int
    min_quote_chars: int


class RetrievalConfig(_Strict):
    model: str
    index_dir: str
    collection: str
    top_k: int
    min_score: float
    chunk_max_chars: int


class EvalConfig(_Strict):
    thresholds: dict[str, float]
    goals: dict[str, float]
    test_split_sha256: str | None = None


class AuditConfig(_Strict):
    path: str


class SeedsConfig(_Strict):
    synthea: int
    augment: int
    mutate: int
    split: int


class SyntheaConfig(_Strict):
    csv_dir: str
    population: int
    age_range: str


class PathsConfig(_Strict):
    cases_dir: str
    base_pool: str
    results_dir: str


class AppConfig(_Strict):
    llm: LLMConfig
    retrieval: RetrievalConfig
    eval: EvalConfig
    audit: AuditConfig
    seeds: SeedsConfig
    synthea: SyntheaConfig
    paths: PathsConfig
    disclaimer: str


class PolicySpec(_Strict):
    file: str
    note_field: Literal["prior_treatment", "visit"]
    services: list[Service]


class RulesBackendSpec(_Strict):
    positive: list[str]
    negative: list[str]  # compiled lazily by the rules backend


class RequirementSpec(_Strict):
    id: str
    policy_id: PolicyId
    text: str
    check: Literal["rules", "note"]
    params: dict[str, Any] = {}
    query: str
    key_phrase: str
    rules_backend: RulesBackendSpec | None = None


class Requirements(_Strict):
    policies: dict[PolicyId, PolicySpec]
    requirements: list[RequirementSpec]

    @model_validator(mode="after")
    def _consistent(self) -> "Requirements":
        ids = [r.id for r in self.requirements]
        if len(ids) != len(set(ids)):
            raise ValueError("requirement ids must be unique")
        for r in self.requirements:
            if r.policy_id not in self.policies:
                raise ValueError(f"{r.id}: unknown policy {r.policy_id}")
            if r.check == "note" and r.rules_backend is None:
                raise ValueError(f"{r.id}: note requirement needs rules_backend")
        owned = [s for p in self.policies.values() for s in p.services]
        if sorted(owned) != sorted(get_args(Service)):
            raise ValueError("every service must map to exactly one policy")
        return self

    def for_policy(self, policy_id: PolicyId) -> list[RequirementSpec]:
        return [r for r in self.requirements if r.policy_id == policy_id]

    def policy_for_service(self, service: Service) -> PolicyId:
        return next(pid for pid, p in self.policies.items() if service in p.services)


def load_config(path: str = "config/config.yaml") -> AppConfig:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if backend := os.environ.get("LLM_BACKEND"):
        data["llm"]["default_backend"] = backend
    if audit_path := os.environ.get("CLAIMCHECK_AUDIT_PATH"):
        data["audit"]["path"] = audit_path
    return AppConfig.model_validate(data)


def load_requirements(path: str = "config/requirements.yaml") -> Requirements:
    return Requirements.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


# --- case / packet models ---
class Patient(_Strict):
    age: int | None = Field(None, ge=0, le=120)
    sex: Literal["F", "M"] | None = None


class Facts(_Strict):
    bmi: float | None = Field(None, gt=0, lt=150)
    bmi_source: Literal["synthea", "augmented"] | None = None
    conditions: list[str] = []
    smoking_status: Literal["current", "former", "never"] | None = None
    smoking_status_source: Literal["synthea", "augmented"] | None = None
    pack_years: float | None = Field(None, ge=0)
    years_since_quit: float | None = Field(None, ge=0)
    lung_symptoms: bool | None = None
    ldct_order_present: bool | None = None


class Notes(_Strict):
    prior_treatment: str | None = Field(None, max_length=5000)
    visit: str | None = Field(None, max_length=5000)


class Packet(_Strict):
    case_id: str | None = Field(None, pattern=CASE_ID_PATTERN)
    policy_id: PolicyId
    request_date: date
    requested_service: Service
    patient: Patient
    facts: Facts
    notes: Notes


class Case(Packet):
    """On-disk format; only cases.py, scripts and eval see this."""

    case_id: str = Field(pattern=CASE_ID_PATTERN)
    labels: dict[str, Status]
    provenance: dict[str, Any]


# --- result / API models ---
class Citation(_Strict):
    source: str
    section: str
    score: float
    passage: str


class RequirementResult(_Strict):
    id: str
    description: str
    status: Status
    method: Literal["rules", "llm"]
    evidence: str | None = None
    citation: Citation | None = None
    citation_flag: bool = False
    fallback: bool = False
    fallback_reason: str | None = None
    confidence: float | None = None
    overridden: bool = False
    original_status: Status | None = None
    override_reason: str | None = None


class Report(_Strict):
    case_id: str
    policy_id: PolicyId
    policy_version: str
    requested_service: Service
    llm_backend: str
    summary: dict[Status, int]  # always all 4 keys
    requirements: list[RequirementResult]
    disclaimer: str


class CheckRequest(_Strict):
    case_id: str | None = Field(None, pattern=CASE_ID_PATTERN)
    packet: Packet | None = None

    @model_validator(mode="after")
    def _exactly_one(self) -> "CheckRequest":
        if (self.case_id is None) == (self.packet is None):
            raise ValueError("provide exactly one of case_id or packet")
        return self


class CheckResponse(_Strict):
    thread_id: str
    state: Literal["awaiting_review"]
    report: Report


class Override(_Strict):
    requirement_id: str
    status: Status
    reason: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


class ReviewRequest(_Strict):
    thread_id: str
    decision: Literal["approve", "override"]
    overrides: list[Override] = []
    reviewer: str = Field(min_length=1, max_length=64)


class ReviewResponse(_Strict):
    thread_id: str
    state: Literal["final"]
    decision: str
    reviewer: str
    report: Report


class CaseSummary(_Strict):
    case_id: str
    policy_id: PolicyId
    requested_service: Service


def summarize(results: list[RequirementResult]) -> dict[Status, int]:
    counts: dict[Status, int] = dict.fromkeys(STATUSES, 0)
    for r in results:
        counts[r.status] += 1
    return counts
