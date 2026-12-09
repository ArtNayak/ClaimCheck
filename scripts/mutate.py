"""Mutation engine, allocation and split (ADR-008, SPEC §4).

Labels are fixed by construction here and never computed by app.rules.
"""

import copy
import json
import random
import sys
from collections import Counter
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import NamedTuple

from app.cases import split_sha256
from app.schemas import AppConfig, load_config, load_requirements
from scripts.notes import TEMPLATES, render, template_key

NL = chr(10)
POLICIES = {"ncd_100_1": "bar", "ncd_210_14": "ldct"}
NOTE_FIELD = {"ncd_100_1": "prior_treatment", "ncd_210_14": "visit"}
# ADR-008 allocation per policy: 10 compliant, 24 singles, 6 doubles; dev takes 3 + 6 + 1.
N_COMPLIANT, N_DOUBLE = 10, 6
DEV_PER_STRATUM = {0: 3, 1: 6, 2: 1}  # keyed by number of mutations
# Dev must contain these so prompt tuning sees every note requirement (user check, P2-T4).
DEV_REQUIRED_NAMES = {"prior_treatment_missing", "prior_treatment_not_met"}
DEV_REQUIRED_ELEMENTS = ("L6a", "L6b", "L6c", "L6d")
MAX_SPLIT_DRAWS = 10_000
SINGLES = {
    "ncd_100_1": {
        "bmi_not_met": 3, "bmi_missing": 3, "comorbidity_missing": 6,
        "prior_treatment_missing": 3, "prior_treatment_not_met": 3, "sleeve": 3, "balloon": 3,
    },
    "ncd_210_14": {
        "age_49": 2, "age_78": 1, "symptoms": 2, "pack_years_low": 2, "pack_years_missing": 1,
        "quit_too_long": 2, "order_missing": 2,
        "L6a_missing": 2, "L6a_declined": 1, "L6b_missing": 1, "L6b_declined": 2,
        "L6c_missing": 2, "L6c_declined": 1, "L6d_missing": 1, "L6d_declined": 2,
    },
}  # fmt: skip


class Mutation(NamedTuple):
    requirement_id: str
    label: str
    apply: Callable[[dict, random.Random], None]  # edits the case in place


@cache
def _comorbidity_patterns() -> list[str]:
    reqs = load_requirements()
    return [p.lower() for p in next(r for r in reqs.requirements if r.id == "B2").params[
        "comorbidity_patterns"]]  # fmt: skip


def _rerender(case: dict) -> None:
    policy = case["policy_id"]
    smoking = case["facts"].get("smoking_status")
    case["notes"][NOTE_FIELD[policy]] = render(policy, case["provenance"]["note_plan"], smoking)


def _set_mode(element: str, mode: str) -> Callable[[dict, random.Random], None]:
    """Plan edit for one note element; `declined` picks negation or planned, seeded."""

    def apply(case: dict, rng: random.Random) -> None:
        plan = case["provenance"]["note_plan"]
        if mode == "declined":
            chosen = rng.choice(["negation", "planned"])
            key = template_key(element, case["facts"].get("smoking_status"))
            plan[element] = {"mode": chosen, "variant": rng.randrange(len(TEMPLATES[key][chosen]))}
        else:
            plan[element]["mode"] = mode
        _rerender(case)

    return apply


def _set_fact(field: str, value) -> Callable[[dict, random.Random], None]:
    def apply(case: dict, rng: random.Random) -> None:
        case["facts"][field] = value

    return apply


def _bmi_not_met(case: dict, rng: random.Random) -> None:
    case["facts"]["bmi"] = round(rng.uniform(31.0, 34.9), 1)


def _bmi_missing(case: dict, rng: random.Random) -> None:
    case["facts"]["bmi"] = case["facts"]["bmi_source"] = None


def _comorbidity_missing(case: dict, rng: random.Random) -> None:
    patterns = _comorbidity_patterns()
    case["facts"]["conditions"] = [
        c for c in case["facts"]["conditions"] if not any(p in c.lower() for p in patterns)
    ]


def _set_service(service: str) -> Callable[[dict, random.Random], None]:
    def apply(case: dict, rng: random.Random) -> None:
        case["requested_service"] = service

    return apply


def _set_age(age: int) -> Callable[[dict, random.Random], None]:
    def apply(case: dict, rng: random.Random) -> None:
        case["patient"]["age"] = age

    return apply


def _pack_years_low(case: dict, rng: random.Random) -> None:
    case["facts"]["pack_years"] = round(rng.uniform(10.0, 19.9), 1)


def _quit_too_long(case: dict, rng: random.Random) -> None:
    """ADR-008: a current smoker becomes a former one; the L6d sentence switches variant pool."""
    case["facts"]["smoking_status"] = "former"
    case["facts"]["years_since_quit"] = float(rng.randint(16, 30))
    _rerender(case)


MUTATIONS: dict[str, Mutation] = {
    "bmi_not_met": Mutation("B1", "NOT_MET", _bmi_not_met),
    "bmi_missing": Mutation("B1", "MISSING", _bmi_missing),
    "comorbidity_missing": Mutation("B2", "MISSING", _comorbidity_missing),
    "prior_treatment_missing": Mutation("B3", "MISSING", _set_mode("B3", "absent")),
    "prior_treatment_not_met": Mutation("B3", "NOT_MET", _set_mode("B3", "declined")),
    "sleeve": Mutation("B4", "NEEDS_REVIEW", _set_service("sleeve_gastrectomy")),
    "balloon": Mutation("B4", "NOT_MET", _set_service("gastric_balloon")),
    "age_49": Mutation("L1", "NOT_MET", _set_age(49)),
    "age_78": Mutation("L1", "NOT_MET", _set_age(78)),
    "symptoms": Mutation("L2", "NOT_MET", _set_fact("lung_symptoms", True)),
    "pack_years_low": Mutation("L3", "NOT_MET", _pack_years_low),
    "pack_years_missing": Mutation("L3", "MISSING", _set_fact("pack_years", None)),
    "quit_too_long": Mutation("L4", "NOT_MET", _quit_too_long),
    "order_missing": Mutation("L5", "MISSING", _set_fact("ldct_order_present", False)),
}
for _x in "abcd":
    MUTATIONS[f"L6{_x}_missing"] = Mutation(f"L6{_x}", "MISSING", _set_mode(f"L6{_x}", "absent"))
    MUTATIONS[f"L6{_x}_declined"] = Mutation(f"L6{_x}", "NOT_MET", _set_mode(f"L6{_x}", "declined"))


def apply_mutation(case: dict, name: str, rng: random.Random) -> dict:
    """Pure on a deep copy: edits facts/notes/plan and fixes the label of one requirement."""
    out = copy.deepcopy(case)
    m = MUTATIONS[name]
    m.apply(out, rng)
    out["labels"][m.requirement_id] = m.label
    out["provenance"]["mutations"].append(name)
    return out


def allocate(policy_id: str, rng: random.Random) -> list[list[str]]:
    """40 mutation lists: 10 compliant, 24 singles (ADR-008 table) and 6 doubles."""
    singles = [n for n, k in SINGLES[policy_id].items() for _ in range(k)]
    doubles: list[list[str]] = []
    while len(doubles) < N_DOUBLE:
        pair = rng.sample(singles, 2)
        if MUTATIONS[pair[0]].requirement_id != MUTATIONS[pair[1]].requirement_id:
            doubles.append(pair)
    out = [[] for _ in range(N_COMPLIANT)] + [[n] for n in singles] + doubles
    rng.shuffle(out)
    return out


def _dev_covers(cases_by_id: dict[str, dict], dev: list[str]) -> bool:
    names = {n for i in dev for n in cases_by_id[i]["provenance"]["mutations"]}
    return DEV_REQUIRED_NAMES <= names and all(
        any(n.startswith(e) for n in names) for e in DEV_REQUIRED_ELEMENTS
    )


def make_split(cases: list[dict], rng: random.Random) -> dict[str, list[str]]:
    """Stratified per policy and per number of mutations; both lists sorted.

    Dev is re-drawn (seeded) until it holds both B3 mutations and one of each L6a-d, so prompt
    tuning sees every note requirement.
    """
    strata = {
        (policy, n_mut): sorted(
            c["case_id"]
            for c in cases
            if c["policy_id"] == policy and len(c["provenance"]["mutations"]) == n_mut
        )
        for policy in POLICIES
        for n_mut in DEV_PER_STRATUM
    }
    by_id = {c["case_id"]: c for c in cases}
    for _ in range(MAX_SPLIT_DRAWS):
        dev = [
            i for (_, n_mut), ids in strata.items() for i in rng.sample(ids, DEV_PER_STRATUM[n_mut])
        ]
        if _dev_covers(by_id, dev):
            break
    else:
        raise ValueError("no dev draw covers the required mutations")
    dev_set = set(dev)
    return {
        "dev": sorted(dev_set),
        "test": sorted(c["case_id"] for c in cases if c["case_id"] not in dev_set),
    }


def generate(base_pool: list[dict], cfg: AppConfig) -> tuple[list[dict], dict[str, list[str]]]:
    """Mutated, shuffled and numbered cases plus the dev/test split. Deterministic per seeds."""
    rng = random.Random(cfg.seeds.mutate)
    cases: list[dict] = []
    for policy, prefix in POLICIES.items():
        bases = [c for c in base_pool if c["policy_id"] == policy]
        rng.shuffle(bases)
        mutated = []
        for base, names in zip(bases, allocate(policy, rng), strict=True):
            case = base
            for name in names:
                case = apply_mutation(case, name, rng)
            mutated.append(case)
        rng.shuffle(mutated)  # ids are assigned after the shuffle so they leak nothing
        for i, case in enumerate(mutated, 1):
            case["case_id"] = f"{prefix}-{i:04d}"
        cases += mutated
    return cases, make_split(cases, random.Random(cfg.seeds.split))


def _report(cases: list[dict], split: dict[str, list[str]]) -> None:
    print("Allocation (single mutations per policy):")
    for policy in POLICIES:
        mine = [c["provenance"]["mutations"] for c in cases if c["policy_id"] == policy]
        print(f"  {policy}: {dict(Counter(len(m) for m in mine))}")
        print("   ", dict(Counter(m[0] for m in mine if len(m) == 1)))
        print("    doubles:", [m for m in mine if len(m) == 2])
    print("Split:", {k: len(v) for k, v in split.items()})
    n = lambda c: len(c["provenance"]["mutations"])  # noqa: E731
    samples = [
        next(c for c in cases if c["policy_id"] == "ncd_100_1" and n(c) == 0),
        next(c for c in cases if c["policy_id"] == "ncd_210_14" and n(c) == 1),
        next(c for c in cases if n(c) == 2),
    ]
    for c in samples:
        print(json.dumps(c, indent=2))


def _write(cases: list[dict], split: dict[str, list[str]], cases_dir: Path) -> str:
    cases_dir.mkdir(parents=True, exist_ok=True)
    for c in cases:
        text = json.dumps(c, indent=2, sort_keys=True) + NL
        (cases_dir / f"{c['case_id']}.json").write_text(text, encoding="utf-8", newline=NL)
    (cases_dir / "split.json").write_text(
        json.dumps(split, indent=2) + NL, encoding="utf-8", newline=NL
    )
    return split_sha256(split, cases_dir)


def main(argv: list[str] | None = None) -> int:
    """Dry run by default; `--write` writes the files and prints the freeze hash (P2-T4)."""
    cfg = load_config()
    pool = [json.loads(line) for line in Path(cfg.paths.base_pool).read_text("utf-8").splitlines()]
    cases, split = generate(pool, cfg)
    if "--write" not in (argv if argv is not None else sys.argv[1:]):
        _report(cases, split)
        return 0
    if cfg.eval.test_split_sha256:
        print("STOP: eval.test_split_sha256 is set; the cases are frozen.", file=sys.stderr)
        return 1
    print("test_split_sha256:", _write(cases, split, Path(cfg.paths.cases_dir)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
