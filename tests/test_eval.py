import json

import pytest

from scripts import run_eval
from scripts.run_eval import gate, score


def row(label, pred, check="note", raw=None, fallback=False, called=True, rid="L6a", case="c1"):
    return {
        "case_id": case,
        "requirement_id": rid,
        "check": check,
        "label": label,
        "pred": pred,
        "raw_pred": raw or pred,
        "fallback": fallback,
        "backend_called": called,
    }


def m(rows, reqs):
    return score(rows, reqs)["metrics"]


def test_accuracy_math(reqs) -> None:
    rows = [
        row("MET", "MET", "rules"),
        row("MET", "MET", "rules"),
        row("MET", "NOT_MET", "rules"),
        row("MET", "MET"),
        row("NOT_MET", "MISSING"),
    ]
    got = m(rows, reqs)
    assert got["structured_accuracy"] == pytest.approx(2 / 3)
    assert got["note_accuracy"] == pytest.approx(1 / 2)


def test_false_met_denominator_is_label_not_met(reqs) -> None:
    rows = [row("NOT_MET", "MET"), row("MISSING", "NOT_MET"), row("MET", "MET")]
    assert m(rows, reqs)["false_met_rate"] == pytest.approx(1 / 2)


def test_false_flag_rate_uses_all_items(reqs) -> None:
    rows = [row("MET", "NOT_MET", "rules"), row("MET", "MET"), row("NOT_MET", "MET")]
    assert m(rows, reqs)["false_flag_rate"] == pytest.approx(1 / 2)


def test_needs_review_counts_as_wrong(reqs) -> None:
    got = m([row("MET", "NEEDS_REVIEW", fallback=True)], reqs)
    assert got["note_accuracy"] == 0.0


def test_ablation_scores_raw_pred(reqs) -> None:
    rows = [
        row("MET", "NEEDS_REVIEW", raw="MET", fallback=True),
        row("NOT_MET", "NEEDS_REVIEW", raw="MET", fallback=True),
    ]
    out = score(rows, reqs)
    assert out["metrics"]["note_accuracy"] == 0.0
    assert out["ablation"]["note_accuracy"] == pytest.approx(1 / 2)
    assert out["ablation"]["false_met_rate"] == 1.0


def test_fallback_rate_ignores_short_circuited_rows(reqs) -> None:
    rows = [
        row("MET", "NEEDS_REVIEW", fallback=True),
        row("MET", "MET"),
        row("MISSING", "MISSING", called=False),
    ]
    assert m(rows, reqs)["fallback_rate"] == pytest.approx(1 / 2)


def test_per_requirement_confusion(reqs) -> None:
    rows = [row("MET", "MET", rid="L6a"), row("MET", "NOT_MET", rid="L6a", case="c2")]
    assert score(rows, reqs)["per_requirement"]["L6a"] == {"MET": {"MET": 1, "NOT_MET": 1}}


def test_empty_denominators_give_none(reqs) -> None:
    got = m([row("MET", "MET", "rules")], reqs)
    assert got["note_accuracy"] is None and got["false_met_rate"] is None


T = {"structured_accuracy": 1.0, "citation_hit_rate": 0.9, "schema_validity": 1.0}


def test_gate_passes_at_equality() -> None:
    out = gate({"structured_accuracy": 1.0}, {"hit_rate": 0.9}, 1.0, T)
    assert out == {"passed": True, "failures": []}


def test_gate_fails_just_above_the_value() -> None:
    out = gate(
        {"structured_accuracy": 1.0}, {"hit_rate": 0.9}, 1.0, {**T, "citation_hit_rate": 0.91}
    )
    assert out["passed"] is False and len(out["failures"]) == 1
    assert "citation_hit_rate" in out["failures"][0]


def test_gate_fails_on_missing_metric() -> None:
    out = gate({"structured_accuracy": None}, {"hit_rate": 1.0}, 1.0, T)
    assert out["passed"] is False


def test_test_split_hash_mismatch_is_refused(cfg, monkeypatch, capsys) -> None:
    bad = cfg.model_copy(
        update={"eval": cfg.eval.model_copy(update={"test_split_sha256": "0" * 64})}
    )
    monkeypatch.setattr(run_eval, "load_config", lambda: bad)
    assert run_eval.main(["--backend", "stub", "--split", "test"]) == 2
    assert "hash" in capsys.readouterr().err


@pytest.mark.slow
def test_main_smoke_writes_result_file(cfg, tmp_path, monkeypatch) -> None:
    rcfg = cfg.retrieval.model_copy(update={"index_dir": str(tmp_path / "idx")})
    monkeypatch.setattr(run_eval, "load_config", lambda: cfg.model_copy(update={"retrieval": rcfg}))
    out = tmp_path / "r.json"
    code = run_eval.main(["--backend", "stub", "--split", "dev", "--limit", "2", "--out", str(out)])
    data = json.loads(out.read_text(encoding="utf-8"))
    assert code == 0
    assert data["run"]["n_cases"] == 2 and data["run"]["split"] == "dev"
    assert set(data) >= {
        "run",
        "metrics",
        "ablation",
        "per_requirement",
        "citation",
        "latency",
        "gate",
    }
    assert data["metrics"]["structured_accuracy"] == 1.0
    assert data["ablation"] is None  # ollama only
