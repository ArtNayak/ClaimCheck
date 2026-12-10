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
    GeminiBackend,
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


def _gemini_post(monkeypatch, statuses):
    seen = {"calls": 0}

    class Resp:
        def __init__(self, code):
            self.status_code = code

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("x", request=None, response=None)

        def json(self) -> dict:
            return {"candidates": [{"content": {"parts": [{"text": "{"}, {"text": "}"}]}}]}

    def post(url, json, headers, timeout):
        seen.update(url=url, body=json, headers=headers)
        seen["calls"] += 1
        return Resp(statuses[min(seen["calls"] - 1, len(statuses) - 1)])

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr("app.llm.time.sleep", lambda s: None)
    return seen


def test_gemini_backend_request(monkeypatch, cfg) -> None:
    seen = _gemini_post(monkeypatch, [200])
    assert GeminiBackend(cfg.llm, "k").complete("sys", "usr", "n", ["B3"]) == "{}"
    assert seen["url"].endswith(f"/models/{cfg.llm.gemini_model}:generateContent")
    assert seen["headers"] == {"x-goog-api-key": "k"} and "key=" not in seen["url"]
    g = seen["body"]["generationConfig"]
    assert g["temperature"] == 0 and g["responseMimeType"] == "application/json"
    assert seen["body"]["systemInstruction"]["parts"][0]["text"] == "sys"


def test_gemini_retries_429_then_succeeds(monkeypatch, cfg) -> None:
    seen = _gemini_post(monkeypatch, [429, 429, 200])
    assert GeminiBackend(cfg.llm, "k").complete("s", "u", "n", []) == "{}"
    assert seen["calls"] == 3


def test_gemini_retries_503_but_not_400(monkeypatch, cfg) -> None:
    seen = _gemini_post(monkeypatch, [503, 200])
    assert GeminiBackend(cfg.llm, "k").complete("s", "u", "n", []) == "{}"
    assert seen["calls"] == 2
    seen = _gemini_post(monkeypatch, [400])
    with pytest.raises(httpx.HTTPStatusError):
        GeminiBackend(cfg.llm, "k").complete("s", "u", "n", [])
    assert seen["calls"] == 1  # a bad request will not get better by waiting


def test_gemini_gives_up_on_persistent_429_and_check_notes_falls_back(monkeypatch, cfg) -> None:
    seen = _gemini_post(monkeypatch, [429])
    with pytest.raises(httpx.HTTPStatusError):
        GeminiBackend(cfg.llm, "k").complete("s", "u", "n", [])
    assert seen["calls"] == 5  # 1 try + 4 retries, then stop (never loops forever)


def test_get_backend_gemini_needs_key(monkeypatch, cfg) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        get_backend("gemini", cfg.llm)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    assert isinstance(get_backend("gemini", cfg.llm), GeminiBackend)


def test_get_backend(cfg) -> None:
    assert get_backend("rules", cfg.llm) is None
    assert isinstance(get_backend("stub", cfg.llm), StubBackend)
    assert isinstance(get_backend("ollama", cfg.llm), OllamaBackend)
    with pytest.raises(ValueError):
        get_backend("gpt", cfg.llm)


# --- P5-T3: rules backend (hand-written sentences, not template text) ---
from app.llm import rules_check  # noqa: E402
from app.schemas import Notes, Packet  # noqa: E402


def _rules(reqs, field, note, policy="ncd_210_14"):
    rs = [r for r in reqs.requirements if r.policy_id == policy and r.check == "note"]
    packet = Packet.model_construct(notes=Notes(**{field: note}))
    return {o.requirement_id: o for o in rules_check(packet, rs, field)}


@pytest.mark.parametrize(
    ("rid", "sentence", "status"),
    [
        ("L6a", "We went over whether she qualifies; eligibility is confirmed.", "MET"),
        ("L6a", "Patient refused to talk about eligibility today.", "NOT_MET"),
        ("L6a", "Eligibility will be revisited when labs return.", "NOT_MET"),
        ("L6b", "A decision aid helped us talk through harms and benefits.", "MET"),
        ("L6b", "He would not look at the decision-aid handout.", "NOT_MET"),
        ("L6b", "We plan to use a decision aid on the next visit.", "NOT_MET"),
        ("L6c", "Adherence to yearly scans was stressed.", "MET"),
        ("L6c", "Comorbidities were not covered.", "NOT_MET"),
        ("L6d", "Gave her quitline numbers.", "MET"),
        ("L6d", "Advised on abstinence from tobacco.", "MET"),
        ("L6d", "Patient declined to talk about quitting.", "NOT_MET"),
        ("L6d", "Cessation advice is scheduled for later.", "NOT_MET"),
    ],
)
def test_ldct_rules_sentences(reqs, rid, sentence, status) -> None:
    note = f"Vitals stable. {sentence} Follow-up in a year."
    o = _rules(reqs, "visit", note)[rid]
    assert (o.status, o.method, o.fallback) == (status, "rules", False)
    assert o.evidence == sentence


def test_ldct_missing_when_unmentioned(reqs) -> None:
    out = _rules(reqs, "visit", "Vitals stable. Follow-up in a year.")
    assert all(o.status == "MISSING" and o.evidence is None for o in out.values())
    assert set(out) == {"L6a", "L6b", "L6c", "L6d"}


def test_negation_wins_over_positive_in_same_note(reqs) -> None:
    note = "Eligibility confirmed. Later, the patient refused to discuss eligibility."
    assert _rules(reqs, "visit", note)["L6a"].status == "NOT_MET"


@pytest.mark.parametrize(
    ("sentence", "status"),
    [
        ("Two years of dietitian-led care ended in failure.", "MET"),
        (
            "Lost nothing on the clinic regimen and gained it all back, so it was unsuccessful.",
            "MET",
        ),
        ("She has never done any structured weight care.", "NOT_MET"),
        ("The clinic referral is planned for spring.", "NOT_MET"),
        ("Patient likes walking.", "MISSING"),
    ],
)
def test_b3_rules(reqs, sentence, status) -> None:
    o = _rules(reqs, "prior_treatment", sentence, "ncd_100_1")["B3"]
    assert o.status == status
