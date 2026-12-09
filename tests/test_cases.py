import json
from pathlib import Path

import pytest

from app.cases import (
    CaseNotFound,
    list_cases,
    load_case_with_labels,
    load_packet,
    load_split,
    split_sha256,
)
from app.schemas import Case, Packet


@pytest.fixture
def cases_dir(tmp_path, base_pool):
    bar = next(c for c in base_pool if c["policy_id"] == "ncd_100_1")
    ldct = next(c for c in base_pool if c["policy_id"] == "ncd_210_14")
    for case_id, c in (("bar-0002", bar), ("bar-0001", bar), ("ldct-0001", ldct)):
        (tmp_path / f"{case_id}.json").write_text(json.dumps({**c, "case_id": case_id}))
    (tmp_path / "split.json").write_text(json.dumps({"dev": ["bar-0001"], "test": ["bar-0002"]}))
    return tmp_path


def test_load_packet_has_no_labels_or_provenance(cases_dir):
    p = load_packet(cases_dir, "bar-0001")
    assert isinstance(p, Packet) and p.case_id == "bar-0001"
    assert not hasattr(p, "labels") and not hasattr(p, "provenance")


def test_load_case_with_labels(cases_dir):
    c = load_case_with_labels(cases_dir, "ldct-0001")
    assert isinstance(c, Case) and set(c.labels.values()) == {"MET"}


@pytest.mark.parametrize(
    "bad", ["bar-9999", "../x", "..\bar-0001", "bar-0001.json", "BAR-0001", ""]
)
def test_unknown_or_unsafe_id_is_not_found(cases_dir, bad):
    with pytest.raises(CaseNotFound):
        load_packet(cases_dir, bad)


def test_list_cases_sorted_and_filtered(cases_dir):
    assert [c.case_id for c in list_cases(cases_dir)] == ["bar-0001", "bar-0002", "ldct-0001"]
    assert [c.case_id for c in list_cases(cases_dir, "ncd_210_14")] == ["ldct-0001"]


def test_split_and_hash(cases_dir):
    split = load_split(cases_dir)
    assert split == {"dev": ["bar-0001"], "test": ["bar-0002"]}
    h = split_sha256(split, cases_dir)
    assert h == split_sha256(split, cases_dir)
    p = cases_dir / "bar-0002.json"
    p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))  # CRLF checkout hashes the same
    assert split_sha256(split, cases_dir) == h
    p.write_text(p.read_text() + " ")
    assert split_sha256(split, cases_dir) != h


def test_real_frozen_split_hash_matches_config(cfg):
    assert split_sha256(load_split(cfg.paths.cases_dir), cfg.paths.cases_dir) == (
        cfg.eval.test_split_sha256
    )


def test_pipeline_modules_never_touch_labels():
    for name in ("graph", "rules", "llm", "retrieval", "main"):
        path = Path("app") / f"{name}.py"
        if path.exists():
            src = path.read_text(encoding="utf-8")
            assert "labels" not in src and "load_case_with_labels" not in src, name
