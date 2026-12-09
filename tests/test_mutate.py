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
