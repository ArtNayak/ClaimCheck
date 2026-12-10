"""Evaluation harness and CI gate (MODULES M11, ADR-016). Reads labels: eval only."""

import argparse
import datetime
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from pydantic import ValidationError

from app.cases import load_case_with_labels, load_packet, load_split, split_sha256
from app.graph import build_graph, start_check
from app.llm import PROMPT_VERSION, check_notes, get_backend
from app.retrieval import Retriever
from app.schemas import Report, Requirements, load_config, load_requirements

LLM_BACKENDS = ("ollama", "gemini")


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


def _pct(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[max(0, math.ceil(q * len(s)) - 1)]


def _note_metrics(rows: list[dict], key: str) -> dict:
    note = [r for r in rows if r["check"] == "note"]
    not_met = [r for r in note if r["label"] != "MET"]
    return {
        "note_accuracy": _rate(sum(r[key] == r["label"] for r in note), len(note)),
        "false_met_rate": _rate(sum(r[key] == "MET" for r in not_met), len(not_met)),
    }


def score(rows: list[dict], reqs: Requirements) -> dict:
    """rows: {case_id, requirement_id, check, label, pred, raw_pred, fallback, backend_called}."""
    structured = [r for r in rows if r["check"] == "rules"]
    note = [r for r in rows if r["check"] == "note"]
    met = [r for r in rows if r["label"] == "MET"]
    called = [r for r in note if r["backend_called"]]
    confusion: dict[str, dict[str, dict[str, int]]] = {}
    for r in rows:
        cell = confusion.setdefault(r["requirement_id"], defaultdict(lambda: defaultdict(int)))
        cell[r["label"]][r["pred"]] += 1
    return {
        "metrics": {
            "structured_accuracy": _rate(
                sum(r["pred"] == r["label"] for r in structured), len(structured)
            ),
            **_note_metrics(rows, "pred"),
            "false_flag_rate": _rate(sum(r["pred"] != "MET" for r in met), len(met)),
            "fallback_rate": _rate(sum(r["fallback"] for r in called), len(called)),
            "n_structured": len(structured),
            "n_note": len(note),
        },
        "ablation": _note_metrics(rows, "raw_pred"),
        "per_requirement": json.loads(json.dumps(confusion)),
    }


def citation_hits(retriever: Retriever, reqs: Requirements) -> dict:
    per = {}
    for r in reqs.requirements:
        top = retriever.search(r.policy_id, r.query)
        per[r.id] = {
            "hit": any(r.key_phrase.casefold() in p.text.casefold() for p in top),
            "top1_score": top[0].score,
        }
    return {"hit_rate": sum(v["hit"] for v in per.values()) / len(per), "per_requirement": per}


def gate(metrics: dict, citation: dict, schema_validity: float, thresholds: dict) -> dict:
    values = {
        "structured_accuracy": metrics.get("structured_accuracy"),
        "citation_hit_rate": citation["hit_rate"],
        "schema_validity": schema_validity,
    }
    failures = [
        f"{name} {values[name]} < {need}"
        for name, need in thresholds.items()
        if values.get(name) is None or values[name] < need
    ]
    return {"passed": not failures, "failures": failures}


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def time_calls(cfg, reqs: Requirements, n: int) -> dict:
    """P7-T3: time n single LLM calls on dev cases (spread over both policies)."""
    backend = get_backend("ollama", cfg.llm)
    dev = load_split(cfg.paths.cases_dir)["dev"]
    ms = []
    for cid in dev[:: max(1, len(dev) // n)][:n]:
        packet = load_packet(cfg.paths.cases_dir, cid)
        spec = reqs.policies[packet.policy_id]
        note_reqs = [r for r in reqs.for_policy(packet.policy_id) if r.check == "note"]
        t0 = time.perf_counter()
        check_notes(packet, note_reqs, spec.note_field, "ollama", backend, cfg.llm)
        ms.append(round((time.perf_counter() - t0) * 1000, 1))
        print(f"{cid}: {ms[-1]} ms")
    return {
        "n": len(ms),
        "p50_ms": _pct(ms, 0.5),
        "p95_ms": _pct(ms, 0.95),
        "max_ms": max(ms),
        "model": cfg.llm.model,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["rules", "ollama", "gemini", "stub"], required=True)
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out")
    ap.add_argument("--time", type=int, metavar="N")
    a = ap.parse_args(argv)
    cfg, reqs = load_config(), load_requirements()

    if a.time:
        out = Path(cfg.paths.results_dir) / "llm_timing.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(time_calls(cfg, reqs, a.time), indent=2) + "\n", encoding="utf-8")
        print("wrote", out)
        return 0

    split = load_split(cfg.paths.cases_dir)
    sha = split_sha256(split, cfg.paths.cases_dir)
    if a.split != "dev" and cfg.eval.test_split_sha256 and sha != cfg.eval.test_split_sha256:
        print("refusing to run: test split hash does not match config.yaml", file=sys.stderr)
        return 2
    ids = {"dev": split["dev"], "test": split["test"], "all": split["dev"] + split["test"]}[a.split]
    ids = sorted(ids)[: a.limit]

    backend = get_backend(a.backend, cfg.llm)
    retriever = Retriever(cfg.retrieval, reqs)
    graph = build_graph(reqs, cfg, a.backend, backend, retriever)
    rows, latencies, valid = [], [], 0
    for cid in ids:
        label_of = load_case_with_labels(cfg.paths.cases_dir, cid).labels
        packet = load_packet(cfg.paths.cases_dir, cid)
        t0 = time.perf_counter()
        _, values = start_check(graph, packet)
        latencies.append((time.perf_counter() - t0) * 1000)
        try:
            report = Report.model_validate(values["report"])
        except ValidationError:
            continue
        valid += 1
        raw = {o["requirement_id"]: o["raw_status"] for o in values["note_outcomes"]}
        note_present = bool(
            (getattr(packet.notes, reqs.policies[packet.policy_id].note_field) or "").strip()
        )
        checks = {r.id: r.check for r in reqs.requirements}
        for res in report.requirements:
            is_note = checks[res.id] == "note"
            rows.append(
                {
                    "case_id": cid,
                    "requirement_id": res.id,
                    "check": checks[res.id],
                    "label": label_of[res.id],
                    "pred": res.status,
                    "raw_pred": raw.get(res.id) or res.status,
                    "fallback": res.fallback,
                    "backend_called": is_note and note_present,
                }
            )

    scored = score(rows, reqs)
    citation = citation_hits(retriever, reqs)
    schema_validity = valid / len(ids)
    result = {
        "run": {
            "date": datetime.date.today().isoformat(),
            "backend": a.backend,
            "model": {"ollama": cfg.llm.model, "gemini": cfg.llm.gemini_model}.get(a.backend),
            "prompt_version": PROMPT_VERSION if a.backend in LLM_BACKENDS else None,
            "split": a.split,
            "split_sha256": sha,
            "git_sha": _git_sha(),
            "n_cases": len(ids),
            "min_score": cfg.retrieval.min_score,
        },
        "metrics": {**scored["metrics"], "schema_validity": schema_validity},
        "ablation": scored["ablation"] if a.backend in LLM_BACKENDS else None,
        "per_requirement": scored["per_requirement"],
        "citation": citation,
        "latency": {
            "p50_ms": round(_pct(latencies, 0.5), 1),
            "p95_ms": round(_pct(latencies, 0.95), 1),
        },
        "gate": gate(scored["metrics"], citation, schema_validity, cfg.eval.thresholds),
    }
    out = (
        Path(a.out)
        if a.out
        else Path(cfg.paths.results_dir)
        / f"eval_{a.backend}_{a.split}_{result['run']['date']}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("wrote", out)
    print(json.dumps(result["metrics"], indent=2))
    print("citation_hit_rate", citation["hit_rate"], "| gate", result["gate"])
    return 1 if a.gate and not result["gate"]["passed"] else 0


if __name__ == "__main__":
    sys.exit(main())
