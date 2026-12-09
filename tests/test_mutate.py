import random
import re

import pytest

from scripts.notes import FILLER, TEMPLATES, new_plan, render

ELEMENTS = ["B3", "L6a", "L6b", "L6c", "L6d_current", "L6d_former"]
DATE_OR_ID = re.compile(r"\d{4}|\d{1,2}[/-]\d{1,2}|\d{3}-\d{2}-\d{4}|@")


# --- notes ---------------------------------------------------------------------------------


def test_notes_template_shape():
    assert set(TEMPLATES) == set(ELEMENTS)
    for key, modes in TEMPLATES.items():
        assert len(modes["done"]) == 6, key
        assert len(modes["negation"]) >= 3, key
        assert len(modes["planned"]) >= 3, key
    assert len(FILLER) == 6


def test_notes_sentences_are_clean():
    sentences = list(FILLER) + [s for m in TEMPLATES.values() for v in m.values() for s in v]
    for s in sentences:
        assert len(s) >= 40, s
        assert not DATE_OR_ID.search(s), s


def test_notes_new_plan_all_done_and_seeded():
    plan = new_plan("ncd_210_14", "former", random.Random(1))
    assert plan == new_plan("ncd_210_14", "former", random.Random(1))
    assert {k: v["mode"] for k, v in plan.items() if k != "filler"} == {
        "L6a": "done",
        "L6b": "done",
        "L6c": "done",
        "L6d": "done",
    }
    assert len(plan["filler"]) == 2
    bar = new_plan("ncd_100_1", None, random.Random(1))
    assert bar["B3"]["mode"] == "done" and len(bar["filler"]) == 1


def test_notes_render_deterministic():
    plan = new_plan("ncd_210_14", "current", random.Random(3))
    assert render("ncd_210_14", plan, "current") == render("ncd_210_14", plan, "current")


def test_notes_absent_drops_exactly_one_sentence():
    plan = new_plan("ncd_210_14", "former", random.Random(5))
    full = render("ncd_210_14", plan, "former")
    for el in ("L6a", "L6b", "L6c", "L6d"):
        p = {**plan, el: {"mode": "absent", "variant": plan[el]["variant"]}}
        text = render("ncd_210_14", p, "former")
        assert full.count(". ") - text.count(". ") == 1, el


def test_notes_b3_absent_is_none():
    plan = new_plan("ncd_100_1", None, random.Random(2))
    plan["B3"]["mode"] = "absent"
    assert render("ncd_100_1", plan, None) is None


def test_notes_modes_use_matching_templates():
    plan = new_plan("ncd_210_14", "current", random.Random(4))
    plan["L6b"] = {"mode": "negation", "variant": 1}
    text = render("ncd_210_14", plan, "current")
    assert TEMPLATES["L6b"]["negation"][1] in text
    assert TEMPLATES["L6b"]["done"][plan["L6a"]["variant"]] not in text
    assert TEMPLATES["L6d_current"]["done"][plan["L6d"]["variant"]] in text


def test_notes_l6d_follows_smoking_status():
    plan = new_plan("ncd_210_14", "former", random.Random(6))
    text = render("ncd_210_14", plan, "former")
    assert TEMPLATES["L6d_former"]["done"][plan["L6d"]["variant"]] in text
    assert TEMPLATES["L6d_current"]["done"][plan["L6d"]["variant"]] not in text


def test_notes_ldct_order():
    plan = {
        "L6a": {"mode": "done", "variant": 0},
        "L6b": {"mode": "done", "variant": 0},
        "L6c": {"mode": "done", "variant": 0},
        "L6d": {"mode": "done", "variant": 0},
        "filler": [0, 1],
    }
    text = render("ncd_210_14", plan, "former")
    parts = [
        FILLER[0],
        TEMPLATES["L6a"]["done"][0],
        TEMPLATES["L6b"]["done"][0],
        TEMPLATES["L6c"]["done"][0],
        TEMPLATES["L6d_former"]["done"][0],
        FILLER[1],
    ]
    assert text == " ".join(parts)


@pytest.mark.parametrize("seed", range(20))
def test_notes_done_never_contains_negation_text(seed):
    plan = new_plan("ncd_210_14", "current", random.Random(seed))
    text = render("ncd_210_14", plan, "current")
    for el in ("L6a", "L6b", "L6c", "L6d_current"):
        for s in TEMPLATES[el]["negation"]:
            assert s not in text


# --- mutations -----------------------------------------------------------------------------

import copy  # noqa: E402
import json  # noqa: E402
from collections import Counter  # noqa: E402

from app.schemas import Case  # noqa: E402
from scripts.mutate import MUTATIONS, allocate, apply_mutation, generate, make_split  # noqa: E402

EXPECTED_LABEL = {
    "bmi_not_met": "NOT_MET", "bmi_missing": "MISSING", "comorbidity_missing": "MISSING",
    "prior_treatment_missing": "MISSING", "prior_treatment_not_met": "NOT_MET",
    "sleeve": "NEEDS_REVIEW", "balloon": "NOT_MET", "age_49": "NOT_MET", "age_78": "NOT_MET",
    "symptoms": "NOT_MET", "pack_years_low": "NOT_MET", "pack_years_missing": "MISSING",
    "quit_too_long": "NOT_MET", "order_missing": "MISSING",
    **{f"L6{x}_missing": "MISSING" for x in "abcd"},
    **{f"L6{x}_declined": "NOT_MET" for x in "abcd"},
}  # fmt: skip


def _base(base_pool, name):
    policy = "ncd_100_1" if MUTATIONS[name].requirement_id.startswith("B") else "ncd_210_14"
    return next(c for c in base_pool if c["policy_id"] == policy)


def test_mutation_names_match_spec():
    assert {n: m.label for n, m in MUTATIONS.items()} == EXPECTED_LABEL


@pytest.mark.parametrize("name", sorted(EXPECTED_LABEL))
def test_mutation_flips_exactly_one_label(base_pool, name):
    base = _base(base_pool, name)
    before = copy.deepcopy(base)
    out = apply_mutation(base, name, random.Random(1))
    assert base == before  # pure
    changed = {k for k in out["labels"] if out["labels"][k] != base["labels"][k]}
    assert changed == {MUTATIONS[name].requirement_id}
    assert out["labels"][MUTATIONS[name].requirement_id] == EXPECTED_LABEL[name]
    assert out["provenance"]["mutations"] == [name]
    Case.model_validate(out)


def test_mutation_effects(base_pool):
    r = random.Random(2)
    bar = _base(base_pool, "bmi_not_met")
    assert 31.0 <= apply_mutation(bar, "bmi_not_met", r)["facts"]["bmi"] <= 34.9
    out = apply_mutation(bar, "bmi_missing", r)
    assert out["facts"]["bmi"] is None and out["facts"]["bmi_source"] is None
    assert apply_mutation(bar, "comorbidity_missing", r)["facts"]["conditions"] == [
        "Anemia (disorder)"
    ]
    assert apply_mutation(bar, "prior_treatment_missing", r)["notes"]["prior_treatment"] is None
    assert apply_mutation(bar, "sleeve", r)["requested_service"] == "sleeve_gastrectomy"
    ldct = _base(base_pool, "age_49")
    assert apply_mutation(ldct, "age_49", r)["patient"]["age"] == 49
    assert apply_mutation(ldct, "age_78", r)["patient"]["age"] == 78
    assert apply_mutation(ldct, "symptoms", r)["facts"]["lung_symptoms"] is True
    assert 10.0 <= apply_mutation(ldct, "pack_years_low", r)["facts"]["pack_years"] <= 19.9
    assert apply_mutation(ldct, "pack_years_missing", r)["facts"]["pack_years"] is None
    assert apply_mutation(ldct, "order_missing", r)["facts"]["ldct_order_present"] is False
    out = apply_mutation(ldct, "quit_too_long", r)["facts"]
    assert out["smoking_status"] == "former" and 16 <= out["years_since_quit"] <= 30
    gone = apply_mutation(ldct, "L6b_missing", r)
    assert len(gone["notes"]["visit"]) < len(ldct["notes"]["visit"])


def test_quit_too_long_uses_former_l6d_sentence(base_pool):
    cur = next(c for c in base_pool if c["facts"].get("smoking_status") == "current")
    out = apply_mutation(cur, "quit_too_long", random.Random(3))
    v = out["provenance"]["note_plan"]["L6d"]["variant"]
    assert TEMPLATES["L6d_former"]["done"][v] in out["notes"]["visit"]


def test_allocation_counts():
    bar_single = Counter(
        {"bmi_not_met": 3, "bmi_missing": 3, "comorbidity_missing": 6, "prior_treatment_missing": 3,
         "prior_treatment_not_met": 3, "sleeve": 3, "balloon": 3}
    )  # fmt: skip
    ldct_single = Counter(
        {"age_49": 2, "age_78": 1, "symptoms": 2, "pack_years_low": 2, "pack_years_missing": 1,
         "quit_too_long": 2, "order_missing": 2, "L6a_missing": 2, "L6a_declined": 1,
         "L6b_missing": 1, "L6b_declined": 2, "L6c_missing": 2, "L6c_declined": 1,
         "L6d_missing": 1, "L6d_declined": 2}
    )  # fmt: skip
    for policy, expected in (("ncd_100_1", bar_single), ("ncd_210_14", ldct_single)):
        alloc = allocate(policy, random.Random(11))
        assert len(alloc) == 40
        assert Counter(len(a) for a in alloc) == {0: 10, 1: 24, 2: 6}
        assert Counter(a[0] for a in alloc if len(a) == 1) == expected
        for a in (a for a in alloc if len(a) == 2):
            assert len({MUTATIONS[n].requirement_id for n in a}) == 2
        assert alloc == allocate(policy, random.Random(11))


def test_generate_split_and_no_identifiers(cfg, base_pool):
    # base_pool fixture has 40 per policy, same shape as the real pool
    cases, split = generate(base_pool, cfg)
    assert (cases, split) == generate(base_pool, cfg)
    assert len(cases) == 80 and len({c["case_id"] for c in cases}) == 80
    assert Counter(c["case_id"].split("-")[0] for c in cases) == {"bar": 40, "ldct": 40}
    assert len(split["dev"]) == 20 and len(split["test"]) == 60
    assert split["dev"] == sorted(split["dev"]) and not set(split["dev"]) & set(split["test"])
    by_id = {c["case_id"]: c for c in cases}
    for policy in ("ncd_100_1", "ncd_210_14"):
        for part, expected in (("dev", {0: 3, 1: 6, 2: 1}), ("test", {0: 7, 1: 18, 2: 5})):
            ids = [i for i in split[part] if by_id[i]["policy_id"] == policy]
            got = Counter(len(by_id[i]["provenance"]["mutations"]) for i in ids)
            assert got == expected, (policy, part)
    banned = {"birthdate", "birth_date", "name", "ssn", "first", "last", "address"}
    assert not banned & {k.lower() for k in _keys(cases)}
    for c in cases:
        Case.model_validate(c)
    json.dumps(cases)


def test_make_split_is_seeded(cfg, base_pool):
    cases, _ = generate(base_pool, cfg)
    assert make_split(cases, random.Random(13)) == make_split(cases, random.Random(13))


def _keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _keys(v)


def test_dev_split_covers_note_requirements(cfg, base_pool):
    cases, split = generate(base_pool, cfg)
    by_id = {c["case_id"]: c for c in cases}
    names = {n for i in split["dev"] for n in by_id[i]["provenance"]["mutations"]}
    assert {"prior_treatment_missing", "prior_treatment_not_met"} <= names
    for e in ("L6a", "L6b", "L6c", "L6d"):
        assert any(n.startswith(e) for n in names), e
    pids = {i: by_id[i]["provenance"]["synthea_patient_id"] for i in by_id}
    assert not {pids[i] for i in split["dev"]} & {pids[i] for i in split["test"]}
