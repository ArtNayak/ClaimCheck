"""FastAPI app (MODULES M8, ADR-013). Sync endpoints: the LLM call is blocking httpx."""

import hmac
import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.exceptions import HTTPException as StarletteHTTPException

from app import audit, metrics
from app.cases import CaseNotFound, list_cases, load_packet
from app.graph import (
    AlreadyReviewed,
    InvalidOverride,
    ThreadNotFound,
    build_graph,
    start_check,
    submit_review,
)
from app.llm import PROMPT_VERSION, get_backend
from app.retrieval import Retriever
from app.schemas import (
    CaseSummary,
    CheckRequest,
    CheckResponse,
    Report,
    ReviewRequest,
    ReviewResponse,
    load_config,
    load_requirements,
)

log = logging.getLogger(__name__)
POLICIES = ("ncd_100_1", "ncd_210_14")


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg, reqs = load_config(), load_requirements()
    retriever = Retriever(cfg.retrieval, reqs)
    name = cfg.llm.default_backend
    app.state.cfg, app.state.reqs, app.state.backend_name = cfg, reqs, name
    app.state.retriever = retriever
    app.state.owners = {}  # thread_id -> principal (in memory, like the checkpointer)
    app.state.graph = build_graph(reqs, cfg, name, get_backend(name, cfg.llm), retriever)
    yield


app = FastAPI(title="ClaimCheck", lifespan=lifespan)


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


@app.exception_handler(StarletteHTTPException)  # also covers FastAPI's own 404/405
async def _http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
    codes = {404: "not_found", 405: "method_not_allowed"}
    default = {"code": codes.get(exc.status_code, "http_error"), "message": exc.detail}
    detail = exc.detail if isinstance(exc.detail, dict) else default
    return _error(exc.status_code, detail["code"], detail["message"])


@app.exception_handler(RequestValidationError)
async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    first = exc.errors()[0]
    loc = ".".join(str(p) for p in first["loc"] if p != "body")
    msg = f"{loc}: {first['msg']}" if loc else first["msg"]
    code = "invalid_request" if "exactly one of" in first["msg"] else "validation_error"
    return _error(422, code, msg)


def _fail(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status, {"code": code, "message": message})


def principal(x_api_key: str | None = Header(None)) -> str:
    """ADR-023: map the API key to its principal; fail closed when none are configured."""
    for pair in os.environ.get("CLAIMCHECK_API_KEYS", "").split(","):
        name, _, key = pair.partition(":")
        if key and x_api_key and hmac.compare_digest(key, x_api_key):
            return name
    raise _fail(401, "unauthorized", "missing or invalid X-API-Key")


@app.get("/health")
def health(request: Request) -> dict:
    st = request.app.state
    return {
        "status": "ok",
        "llm_backend": st.backend_name,
        "policies": st.retriever.policy_versions,
        "disclaimer": st.cfg.disclaimer,
    }


@app.get("/cases")
def cases(request: Request, policy_id: str | None = None) -> list[CaseSummary]:
    if policy_id is not None and policy_id not in POLICIES:
        raise _fail(422, "invalid_filter", f"policy_id must be one of {list(POLICIES)}")
    return list_cases(request.app.state.cfg.paths.cases_dir, policy_id)


@app.post("/check")
def check(body: CheckRequest, request: Request, who: str = Depends(principal)) -> CheckResponse:
    st = request.app.state
    if body.case_id is not None:
        try:
            packet = load_packet(st.cfg.paths.cases_dir, body.case_id)
        except CaseNotFound:
            raise _fail(404, "case_not_found", f"unknown case_id {body.case_id}") from None
    else:
        packet = body.packet
    if st.reqs.policy_for_service(packet.requested_service) != packet.policy_id:
        raise _fail(422, "policy_service_mismatch", "policy_id does not match requested_service")
    t0 = time.perf_counter()
    thread_id, values = start_check(st.graph, packet)
    latency = time.perf_counter() - t0
    report = Report.model_validate(values["report"])
    metrics.observe_check(
        report,
        st.backend_name,
        latency,
        [(r.id, r.fallback_reason) for r in report.requirements if r.fallback],
    )
    audit.write_event(
        audit.check_event(values, st.backend_name, PROMPT_VERSION, round(latency * 1000, 1))
    )
    st.owners[thread_id] = who
    log.info("check thread=%s case=%s", thread_id, report.case_id)
    return CheckResponse(thread_id=thread_id, state="awaiting_review", report=report)


@app.post("/review")
def review(body: ReviewRequest, request: Request, who: str = Depends(principal)) -> ReviewResponse:
    if body.reviewer != who:
        raise _fail(403, "reviewer_mismatch", "reviewer must equal the authenticated principal")
    owner = request.app.state.owners.get(body.thread_id)
    if owner is not None and owner != who:
        raise _fail(403, "forbidden", "thread belongs to another principal")
    try:
        values = submit_review(request.app.state.graph, body)
    except ThreadNotFound:
        raise _fail(404, "thread_not_found", f"unknown thread_id {body.thread_id}") from None
    except AlreadyReviewed:
        raise _fail(409, "already_reviewed", "thread already finalized") from None
    except InvalidOverride as e:
        raise _fail(422, "invalid_override", str(e)) from None
    metrics.observe_review(body.decision)
    audit.write_event(audit.review_event(values, body))
    return ReviewResponse(
        thread_id=body.thread_id,
        state="final",
        decision=body.decision,
        reviewer=body.reviewer,
        report=Report.model_validate(values["final_report"]),
    )


@app.get("/metrics")
def prometheus() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
