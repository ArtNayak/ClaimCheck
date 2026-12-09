import re
from pathlib import Path

import pytest

from app.retrieval import Chunk, chunk_policy, read_policy

POLICY_DIR = Path("data/policies")
POLICIES = ["ncd_100_1", "ncd_210_14"]
HEADER_KEYS = {"source_url", "title", "version", "effective_date", "retrieved", "note"}


def _write(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "p.txt"
    p.write_text("# title: T\n# version: 1\n\n" + body, encoding="utf-8")
    return p


@pytest.mark.parametrize("pid", POLICIES)
def test_header_has_all_fields(pid: str) -> None:
    header, _ = read_policy(POLICY_DIR / f"{pid}.txt")
    assert set(header) == HEADER_KEYS
    assert header["version"].isdigit()


@pytest.mark.parametrize("pid", POLICIES)
def test_sections_non_empty(pid: str) -> None:
    _, sections = read_policy(POLICY_DIR / f"{pid}.txt")
    assert sections
    assert all(label and body.strip() for label, body in sections)


def test_read_policy_splits_header_and_sections(tmp_path: Path) -> None:
    p = _write(tmp_path, "## A. One\nfirst\n\n## B. Two\nsecond\n")
    header, sections = read_policy(p)
    assert header == {"title": "T", "version": "1"}
    assert sections == [("A. One", "first"), ("B. Two", "second")]


def test_paragraphs_merge_up_to_max_chars(tmp_path: Path) -> None:
    p = _write(tmp_path, "## S\n" + "\n\n".join(["a" * 30, "b" * 30, "c" * 30]))
    chunks = chunk_policy("pol", p, 70)
    assert [c.text for c in chunks] == ["a" * 30 + "\n\n" + "b" * 30, "c" * 30]
    assert [c.chunk_id for c in chunks] == ["pol:00:00", "pol:00:01"]
    assert all(c.section == "S" and c.source == "p.txt" and c.policy_id == "pol" for c in chunks)


def test_long_paragraph_splits_at_sentences(tmp_path: Path) -> None:
    p = _write(tmp_path, "## S\nOne is here. Two is here. Three is here.")
    chunks = chunk_policy("pol", p, 25)
    assert [c.text for c in chunks] == ["One is here.", "Two is here.", "Three is here."]


def test_unsplittable_sentence_kept_whole(tmp_path: Path) -> None:
    p = _write(tmp_path, "## S\n" + "x" * 100)
    assert [len(c.text) for c in chunk_policy("pol", p, 30)] == [100]


def test_section_index_in_chunk_id(tmp_path: Path) -> None:
    p = _write(tmp_path, "## A\none\n\n## B\ntwo")
    assert [c.chunk_id for c in chunk_policy("pol", p, 800)] == ["pol:00:00", "pol:01:00"]


@pytest.mark.parametrize("pid", POLICIES)
def test_real_policy_chunks(pid: str, cfg) -> None:
    path = POLICY_DIR / f"{pid}.txt"
    chunks = chunk_policy(pid, path, cfg.retrieval.chunk_max_chars)
    assert chunks and all(isinstance(c, Chunk) for c in chunks)
    ids = [c.chunk_id for c in chunks]
    assert len(set(ids)) == len(ids)
    assert ids == [c.chunk_id for c in chunk_policy(pid, path, cfg.retrieval.chunk_max_chars)]
    over = [c for c in chunks if len(c.text) > cfg.retrieval.chunk_max_chars]
    # only a single sentence may exceed the limit
    assert all(len(re.split(r"(?<=[.!?])\s+", c.text)) == 1 for c in over)


@pytest.mark.parametrize("pid", POLICIES)
def test_no_billing_codes_in_policy_body(pid: str) -> None:
    text = (POLICY_DIR / f"{pid}.txt").read_text(encoding="utf-8")
    body = "\n".join(ln for ln in text.splitlines() if not ln.startswith("# "))
    assert not re.search(r"\b\d{5}\b|\b[A-Z]\d{4}\b", body)


# --- slow: need the embedding model ---
@pytest.fixture(scope="session")
def retriever(cfg, reqs, tmp_path_factory):
    from app.retrieval import Retriever

    rcfg = cfg.retrieval.model_copy(update={"index_dir": str(tmp_path_factory.mktemp("index"))})
    return Retriever(rcfg, reqs)


def _req_ids(reqs):
    return [r.id for r in reqs.requirements]


@pytest.mark.slow
def test_key_phrases_in_policy_text(reqs) -> None:
    for r in reqs.requirements:
        text = Path(reqs.policies[r.policy_id].file).read_text(encoding="utf-8")
        assert r.key_phrase.casefold() in text.casefold(), r.id


@pytest.mark.slow
def test_key_phrase_in_top3_for_all_requirements(retriever, reqs) -> None:
    missed = [
        r.id
        for r in reqs.requirements
        if not any(
            r.key_phrase.casefold() in p.text.casefold()
            for p in retriever.search(r.policy_id, r.query)
        )
    ]
    assert not missed, missed


@pytest.mark.slow
def test_cite_returns_citation_above_threshold(retriever, reqs) -> None:
    cit, flag, top = retriever.cite(reqs.requirements[0])
    assert (cit is None) == flag
    assert len(top) == retriever.cfg.top_k


@pytest.mark.slow
def test_nonsense_query_is_flagged(retriever, reqs) -> None:
    req = reqs.requirements[0].model_copy(update={"query": "pediatric dental cleaning"})
    cit, flag, top = retriever.cite(req)
    assert cit is None and flag is True and top[0].score < retriever.cfg.min_score


@pytest.mark.slow
def test_policy_versions(retriever) -> None:
    assert retriever.policy_versions == {"ncd_100_1": "5", "ncd_210_14": "2"}


@pytest.mark.slow
def test_stale_manifest_triggers_rebuild(retriever, reqs, tmp_path) -> None:
    import json

    from app.retrieval import Retriever

    # own index dir: a rebuild wipes the collection the shared fixture holds
    cfg = retriever.cfg.model_copy(update={"index_dir": str(tmp_path)})
    Retriever(cfg, reqs)
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps({"model": "stale"}), encoding="utf-8")
    Retriever(cfg, reqs)
    assert json.loads(mpath.read_text(encoding="utf-8"))["model"] == cfg.model


@pytest.mark.slow
def test_min_score_separates_real_from_nonsense(retriever, reqs) -> None:
    bad = ["pediatric dental cleaning", "knee replacement rehab", "cataract surgery recovery"]
    for r in reqs.requirements:
        assert retriever.cite(r)[1] is False, r.id
    for q in bad:
        for pid in reqs.policies:
            assert retriever.search(pid, q)[0].score < retriever.cfg.min_score, q
