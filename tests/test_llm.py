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


# --- P5-T2: backends and check_notes ---
import httpx  # noqa: E402

from app.llm import (  # noqa: E402
    OllamaBackend,
    StubBackend,
    check_notes,
    get_backend,
)


class _Boom:
    def complete(self, *a, **k) -> str:
        raise AssertionError("backend must not be called")


@pytest.fixture
def note_reqs(reqs):
    return [r for r in reqs.requirements if r.policy_id == "ncd_100_1" and r.check == "note"]


def _packet(bariatric_packet, text):
    return bariatric_packet.model_copy(
        update={"notes": bariatric_packet.notes.model_copy(update={"prior_treatment": text})}
    )


@pytest.mark.parametrize("text", [None, "", "   \n"])
def test_blank_note_no_call(bariatric_packet, note_reqs, cfg, text) -> None:
    out = check_notes(
        _packet(bariatric_packet, text), note_reqs, "prior_treatment", "stub", _Boom(), cfg.llm
    )
    assert [(o.requirement_id, o.status, o.method, o.evidence) for o in out] == [
        ("B3", "MISSING", "rules", "No prior_treatment note in packet")
    ]


def test_stub_default_passes_validation(bariatric_packet, note_reqs, cfg) -> None:
    p = _packet(bariatric_packet, "Supervised diet failed. Weight regained after.")
    out = check_notes(p, note_reqs, "prior_treatment", "stub", StubBackend(), cfg.llm)
    o = out[0]
    assert (o.status, o.method, o.fallback, o.evidence) == (
        "MET",
        "llm",
        False,
        "Supervised diet failed.",
    )


def test_backend_error_falls_back(bariatric_packet, note_reqs, cfg) -> None:
    class Down:
        def complete(self, *a, **k) -> str:
            raise httpx.ConnectError("refused")

    p = _packet(bariatric_packet, "Supervised diet failed.")
    o = check_notes(p, note_reqs, "prior_treatment", "ollama", Down(), cfg.llm)[0]
    assert (o.status, o.fallback, o.reason, o.method) == (
        "NEEDS_REVIEW",
        True,
        "backend_error",
        "llm",
    )


def test_injected_stub_response_is_validated(bariatric_packet, note_reqs, cfg) -> None:
    p = _packet(bariatric_packet, "Supervised diet failed.")
    o = check_notes(p, note_reqs, "prior_treatment", "stub", StubBackend("nope"), cfg.llm)[0]
    assert o.reason == "invalid_json"


def test_ollama_backend_request(monkeypatch, cfg) -> None:
    seen = {}

    class Resp:
        def raise_for_status(self) -> None: ...
        def json(self) -> dict:
            return {"message": {"content": "{}"}}

    def post(url, json, timeout):
        seen.update(url=url, body=json, timeout=timeout)
        return Resp()

    monkeypatch.setattr(httpx, "post", post)
    assert OllamaBackend(cfg.llm).complete("sys", "usr", "n", ["B3"]) == "{}"
    b = seen["body"]
    assert seen["url"] == cfg.llm.ollama_url + "/api/chat" and seen["timeout"] == cfg.llm.timeout_s
    assert b["stream"] is False and b["format"] == "json" and b["model"] == cfg.llm.model
    assert b["options"] == {"temperature": 0, "seed": 42, "num_ctx": 4096}
    assert [m["role"] for m in b["messages"]] == ["system", "user"]


def test_get_backend(cfg) -> None:
    assert get_backend("rules", cfg.llm) is None
    assert isinstance(get_backend("stub", cfg.llm), StubBackend)
    assert isinstance(get_backend("ollama", cfg.llm), OllamaBackend)
    with pytest.raises(ValueError):
        get_backend("gpt", cfg.llm)
