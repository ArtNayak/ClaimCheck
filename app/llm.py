import json
import logging
import os
import re
import time
import unicodedata
from dataclasses import dataclass
from typing import Literal

import httpx
from pydantic import BaseModel, Field, ValidationError

from app.schemas import LLMConfig, Packet, RequirementSpec, Status

log = logging.getLogger(__name__)

PROMPT_VERSION = "v4"


class NoteVerdict(BaseModel):
    requirement_id: str
    status: Literal["MET", "NOT_MET", "MISSING"]
    quote: str | None = None
    confidence: float = Field(ge=0, le=1)


@dataclass
class NoteOutcome:
    requirement_id: str
    status: Status
    method: Literal["rules", "llm"]
    evidence: str | None
    fallback: bool = False
    reason: str | None = None
    raw_status: str | None = None
    confidence: float | None = None


_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_QUOTES)
    return " ".join(text.split()).casefold().strip(" .,;:\"'")


def _fallback(rid: str, reason: str, raw_status: str | None = None) -> NoteOutcome:
    return NoteOutcome(rid, "NEEDS_REVIEW", "llm", None, True, reason, raw_status)


def _check_item(item: dict, norm_note: str, min_quote_chars: int) -> NoteOutcome:
    rid = item["requirement_id"]
    raw_status = item.get("status") if isinstance(item.get("status"), str) else None
    try:
        v = NoteVerdict.model_validate(item)
    except ValidationError:
        return _fallback(rid, "schema_error", raw_status)
    if v.status == "MISSING":
        return NoteOutcome(rid, "MISSING", "llm", None, confidence=v.confidence)
    nq = normalize(v.quote or "")
    reason = (
        "quote_missing"
        if not nq
        else "quote_too_short"
        if len(nq) < min_quote_chars
        else "quote_not_in_note"
        if nq not in norm_note
        else None
    )
    if reason:
        return _fallback(rid, reason, v.status)
    return NoteOutcome(rid, v.status, "llm", v.quote, confidence=v.confidence)


def validate_response(
    raw: str, note: str, expected_ids: list[str], min_quote_chars: int
) -> dict[str, NoteOutcome]:
    """ADR-009: every expected id gets an outcome; failures become NEEDS_REVIEW fallbacks."""
    try:
        results = json.loads(raw)["results"]
        if not isinstance(results, list):
            raise TypeError
    except (ValueError, KeyError, TypeError):
        return {i: _fallback(i, "invalid_json") for i in expected_ids}
    by_id: dict[str, list[dict]] = {}
    for item in results:
        if isinstance(item, dict) and item.get("requirement_id") in expected_ids:
            by_id.setdefault(item["requirement_id"], []).append(item)
    norm_note = normalize(note)
    out: dict[str, NoteOutcome] = {}
    for rid in expected_ids:
        items = by_id.get(rid, [])
        if not items:
            out[rid] = _fallback(rid, "missing_id")
        elif len(items) > 1:
            out[rid] = _fallback(rid, "duplicate_id")
        else:
            out[rid] = _check_item(items[0], norm_note, min_quote_chars)
    return out


SYSTEM_PROMPT = """You review a clinical note for specific documentation items. Use only the note.
Return JSON only, exactly: {"results": [{"requirement_id": "<id>", "status": "MET" | "NOT_MET" | "MISSING", "quote": "<exact text from the note>" | null, "confidence": <0..1>}]}
Status rules:
- MET: the note says the item was done or completed.
- NOT_MET: the note says the item was declined, not done, or is only planned for later.
- MISSING: the note does not mention the item. Use "quote": null.
For MET and NOT_MET, "quote" must be copied character-for-character from the note (one sentence or phrase, at least 10 characters).
Return exactly one result per listed requirement id and no other ids.

Example. Requirements: X1 dietary program completed; X2 flu vaccine given; X3 foot exam done; X4 earlier weight-loss attempt was unsuccessful. Note: "The dietary program was completed in March. The patient declined the flu vaccine. Her earlier weight-loss attempt was unsuccessful."
{"results": [{"requirement_id": "X1", "status": "MET", "quote": "The dietary program was completed in March.", "confidence": 0.9}, {"requirement_id": "X2", "status": "NOT_MET", "quote": "The patient declined the flu vaccine.", "confidence": 0.9}, {"requirement_id": "X3", "status": "MISSING", "quote": null, "confidence": 0.9}, {"requirement_id": "X4", "status": "MET", "quote": "Her earlier weight-loss attempt was unsuccessful.", "confidence": 0.9}]}"""  # noqa: E501

USER_TEMPLATE = """Requirements:
{requirement_lines}
Note:
<<<
{note}
>>>"""

_SENTENCES = r"(?<=[.!?])\s+"


class OllamaBackend:
    def __init__(self, cfg: LLMConfig) -> None:
        self.cfg = cfg

    def complete(self, system: str, user: str, note: str, expected_ids: list[str]) -> str:
        c = self.cfg
        resp = httpx.post(
            f"{c.ollama_url}/api/chat",
            json={
                "model": c.model,
                "stream": False,
                "format": "json",
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "options": {"temperature": c.temperature, "seed": c.seed, "num_ctx": c.num_ctx},
            },
            timeout=c.timeout_s,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]


GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GEMINI_RETRIES = 4
GEMINI_WAIT_S = 15  # 429 = per-minute quota, 5xx = model busy: wait and retry, never a charge
GEMINI_RETRY_STATUS = {429, 500, 503}


class GeminiBackend:
    def __init__(self, cfg: LLMConfig, api_key: str) -> None:
        self.cfg, self.api_key = cfg, api_key

    def complete(self, system: str, user: str, note: str, expected_ids: list[str]) -> str:
        c = self.cfg
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {
                "temperature": c.temperature,
                "seed": c.seed,
                "responseMimeType": "application/json",
            },
        }
        for attempt in range(GEMINI_RETRIES + 1):
            resp = httpx.post(
                GEMINI_URL.format(model=c.gemini_model),
                json=body,
                headers={"x-goog-api-key": self.api_key},
                timeout=c.timeout_s,
            )
            if resp.status_code not in GEMINI_RETRY_STATUS or attempt == GEMINI_RETRIES:
                break
            time.sleep(GEMINI_WAIT_S)
        resp.raise_for_status()
        parts = resp.json()["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts)


class StubBackend:
    def __init__(self, response: str | None = None) -> None:
        self.response = response

    def complete(self, system: str, user: str, note: str, expected_ids: list[str]) -> str:
        if self.response is not None:
            return self.response
        quote = re.split(_SENTENCES, note.strip())[0]
        return json.dumps(
            {
                "results": [
                    {"requirement_id": i, "status": "MET", "quote": quote, "confidence": 0.9}
                    for i in expected_ids
                ]
            }
        )


def get_backend(name: str, cfg: LLMConfig) -> OllamaBackend | GeminiBackend | StubBackend | None:
    if name == "rules":
        return None
    if name == "ollama":
        return OllamaBackend(cfg)
    if name == "gemini":
        if not (key := os.environ.get("GEMINI_API_KEY")):
            raise ValueError("GEMINI_API_KEY is not set")
        return GeminiBackend(cfg, key)
    if name == "stub":
        return StubBackend()
    raise ValueError(f"unknown LLM backend: {name!r}")


def rules_check(packet: Packet, reqs: list[RequirementSpec], note_field: str) -> list[NoteOutcome]:
    """ADR-010: per sentence, a negative pattern wins over a positive one."""
    sentences = re.split(_SENTENCES, getattr(packet.notes, note_field).strip())
    out = []
    for r in reqs:
        spec = r.rules_backend
        hit = lambda pats: next(  # noqa: E731
            (s for s in sentences if any(re.search(p, s, re.I) for p in pats)), None
        )
        if s := hit(spec.negative):
            out.append(NoteOutcome(r.id, "NOT_MET", "rules", s))
        elif s := hit(spec.positive):
            out.append(NoteOutcome(r.id, "MET", "rules", s))
        else:
            out.append(NoteOutcome(r.id, "MISSING", "rules", None))
    return out


def check_notes(
    packet: Packet,
    reqs: list[RequirementSpec],
    note_field: str,
    backend_name: str,
    backend: OllamaBackend | GeminiBackend | StubBackend | None,
    cfg: LLMConfig,
) -> list[NoteOutcome]:
    note = getattr(packet.notes, note_field)
    if not note or not note.strip():
        return [
            NoteOutcome(r.id, "MISSING", "rules", f"No {note_field} note in packet") for r in reqs
        ]
    if backend_name == "rules":
        return rules_check(packet, reqs, note_field)
    ids = [r.id for r in reqs]
    user = USER_TEMPLATE.format(
        requirement_lines="\n".join(f"- {r.id}: {r.text}" for r in reqs), note=note
    )
    try:
        raw = backend.complete(SYSTEM_PROMPT, user, note, ids)
    except Exception as exc:  # any transport or shape error must fall back, never crash the case
        status = getattr(getattr(exc, "response", None), "status_code", None)
        log.warning("note backend failed: %s status=%s", type(exc).__name__, status)
        return [_fallback(i, "backend_error") for i in ids]
    out = validate_response(raw, note, ids, cfg.min_quote_chars)
    return [out[i] for i in ids]
