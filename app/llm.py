import json
import unicodedata
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from app.schemas import Status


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
