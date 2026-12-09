import json

import pytest

from app.llm import NoteOutcome, normalize, validate_response

NOTE = "Patient completed a supervised diet program. It was unsuccessful; weight regained."
IDS = ["B3"]


def _raw(**item) -> str:
    base = {
        "requirement_id": "B3",
        "status": "MET",
        "quote": "completed a supervised diet",
        "confidence": 0.9,
    }
    return json.dumps({"results": [{**base, **item}]})


def _v(raw: str, ids=IDS, note: str = NOTE) -> dict[str, NoteOutcome]:
    return validate_response(raw, note, ids, 10)


def _fell_back(out: dict[str, NoteOutcome], reason: str, ids=IDS) -> None:
    for i in ids:
        o = out[i]
        assert (o.status, o.fallback, o.reason, o.method) == ("NEEDS_REVIEW", True, reason, "llm")


def test_accepts_valid_met() -> None:
    o = _v(_raw())["B3"]
    assert (o.status, o.method, o.fallback, o.evidence, o.confidence) == (
        "MET",
        "llm",
        False,
        "completed a supervised diet",
        0.9,
    )


@pytest.mark.parametrize(
    "raw", ["not json", "[]", json.dumps({"x": 1}), json.dumps({"results": 3})]
)
def test_invalid_json_falls_back_all(raw: str) -> None:
    _fell_back(_v(raw, ["B3", "L6a"]), "invalid_json", ["B3", "L6a"])


@pytest.mark.parametrize("item", [{"status": "MAYBE"}, {"confidence": 1.5}])
def test_schema_error_keeps_raw_status(item: dict) -> None:
    out = _v(_raw(**item))
    _fell_back(out, "schema_error")


def test_missing_id() -> None:
    out = _v(_raw(requirement_id="OTHER"))
    _fell_back(out, "missing_id")


def test_unexpected_id_ignored() -> None:
    good = json.loads(_raw())["results"][0]
    raw = json.dumps({"results": [good, {"requirement_id": "ZZ", "status": "MET"}]})
    out = _v(raw)
    assert set(out) == {"B3"} and out["B3"].status == "MET"


def test_duplicate_id_rejects_both() -> None:
    item = json.loads(_raw())["results"][0]
    _fell_back(_v(json.dumps({"results": [item, item]})), "duplicate_id")


@pytest.mark.parametrize("status", ["MET", "NOT_MET"])
@pytest.mark.parametrize("quote", [None, ""])
def test_quote_missing(status: str, quote) -> None:
    out = _v(_raw(status=status, quote=quote))
    _fell_back(out, "quote_missing")
    assert out["B3"].raw_status == status


def test_quote_too_short() -> None:
    _fell_back(_v(_raw(quote="diet.")), "quote_too_short")


def test_quote_not_in_note() -> None:
    _fell_back(_v(_raw(quote="patient lost forty pounds")), "quote_not_in_note")


def test_quote_normalisation_accepted() -> None:
    note = "Patient said “I can’t   stick to it” at the visit."
    out = _v(_raw(quote="I CAN'T STICK TO IT"), note=note)
    assert out["B3"].status == "MET"


def test_missing_with_junk_quote_accepted() -> None:
    o = _v(_raw(status="MISSING", quote="junk"))["B3"]
    assert (o.status, o.fallback, o.evidence) == ("MISSING", False, None)


def test_not_met_accepted() -> None:
    o = _v(_raw(status="NOT_MET", quote="It was unsuccessful"))["B3"]
    assert (o.status, o.evidence) == ("NOT_MET", "It was unsuccessful")


def test_normalize() -> None:
    assert normalize("  “Hi”,  there’s  Ｆull. ") == "hi\", there's full"
    assert normalize("  A   b.\n") == "a b"
    assert normalize("‘x’") == "x"
