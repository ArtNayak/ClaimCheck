"""Day 0 gate: is there enough BMI, comorbidity and smoking signal in the Synthea data?

Writes results/day0_gate.json and always exits 0; the decision is recorded, not enforced.
"""

import json
from pathlib import Path

import pandas as pd

from app.schemas import load_config, load_requirements
from scripts.augment import ALLOWLIST, SMOKING_CODE, derive_patients, load_synthea, map_smoking

MIN_COVERAGE = 0.80  # ADR-007: below this share of the 50+ group, the field is augmented
MIN_COUNT = 40  # PHASES P1-T4 gate and ADR-008 minimum eligible cases per policy


def _headers(csv_dir: Path) -> dict[str, list[str]]:
    """Real header spelling of the allowlisted columns only (identifier names are not recorded)."""
    out = {}
    for name, wanted in ALLOWLIST.items():
        header = pd.read_csv(csv_dir / f"{name}.csv", nrows=0).columns
        out[name] = [c for c in header if c.lower() in {w.lower() for w in wanted}]
    return out


def main(argv: list[str] | None = None) -> int:
    cfg, reqs = load_config(), load_requirements()
    csv_dir = Path(cfg.synthea.csv_dir)
    frames = load_synthea(csv_dir)
    df = derive_patients(frames, cfg)
    params = {r.id: r.params for r in reqs.requirements}

    patterns = [p.lower() for p in params["B2"]["comorbidity_patterns"]]
    lowered = df["conditions"].map(lambda cs: [c.lower() for c in cs])
    condition_matches = {
        p: int(lowered.map(lambda cs, p=p: any(p in c for c in cs)).sum()) for p in patterns
    }
    comorbid = lowered.map(lambda cs: any(p in c for p in patterns for c in cs))

    bmi = pd.to_numeric(df["bmi"])
    older = df["age"] >= params["L1"]["min_age"]
    in_age = df["age"].between(params["L1"]["min_age"], params["L1"]["max_age"])
    bmi_ge_35 = bmi >= params["B1"]["min_bmi"]
    smoker = df["smoking_status"].isin(["current", "former"])

    bmi_coverage = float(bmi[older].notna().mean())
    smoking_coverage = float(df.loc[older, "smoking_status"].notna().mean())
    smoking_values = (
        frames["observations"].loc[lambda o: o["code"] == SMOKING_CODE, "value"].value_counts()
    )
    gate = {
        "bmi_coverage_ok": bmi_coverage >= MIN_COVERAGE,
        "bmi35_ok": int(bmi_ge_35.sum()) >= MIN_COUNT,
        "comorbid_ok": int(comorbid.sum()) >= MIN_COUNT,
    }
    gate["passed"] = all(gate.values())
    result = {
        "n_patients": len(frames["patients"]),
        "n_alive": len(df),
        "n_50plus": int(older.sum()),
        "bmi_coverage_50plus": round(bmi_coverage, 4),
        "n_bmi_ge_35": int(bmi_ge_35.sum()),
        "n_comorbid": int(comorbid.sum()),
        "n_bariatric_eligible": int((bmi_ge_35 & comorbid).sum()),
        "n_smoking_status": int(df["smoking_status"].notna().sum()),
        "smoking_coverage_50plus": round(smoking_coverage, 4),
        "smoking_value_counts": {k: int(v) for k, v in smoking_values.items()},
        "smoking_status_counts": {
            str(k): int(v) for k, v in df["smoking_status"].value_counts(dropna=False).items()
        },
        "n_ldct_eligible": int((in_age & smoker).sum()),
        "condition_matches": condition_matches,
        "headers": _headers(csv_dir),
        "gate": gate,
        "decision": {
            "bmi": "synthea" if gate["bmi_coverage_ok"] and gate["bmi35_ok"] else "augmented",
            "smoking": "synthea" if smoking_coverage >= MIN_COVERAGE else "augmented",
        },
    }

    unmapped = [v for v in smoking_values.index if map_smoking(v) is None]
    if unmapped:
        print("smoking values with no mapping (treated as null):", unmapped)
    for key in ("n_bariatric_eligible", "n_ldct_eligible"):
        if result[key] < MIN_COUNT:
            print(
                f"WARNING: {key}={result[key]} < {MIN_COUNT}: ADR-008 augmentation fallback applies"
            )

    out = Path(cfg.paths.results_dir) / "day0_gate.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
