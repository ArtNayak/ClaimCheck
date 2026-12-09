"""Case store: label-free loading for the pipeline (MODULES M3, CLAUDE.md §8.3)."""

import hashlib
import json
import re
from pathlib import Path

from app.schemas import Case, CaseSummary, Packet

_ID = re.compile(r"(bar|ldct)-[0-9]{4}")


class CaseNotFound(Exception):
    pass


def _path(cases_dir: str | Path, case_id: str) -> Path:
    """Validate the id before building a path, then assert the path stays inside cases_dir."""
    root = Path(cases_dir).resolve()
    path = (root / f"{case_id}.json").resolve()
    if not _ID.fullmatch(case_id) or path.parent != root or not path.is_file():
        raise CaseNotFound(case_id)
    return path


def load_case_with_labels(cases_dir: str | Path, case_id: str) -> Case:
    """EVAL ONLY: the pipeline must use load_packet."""
    return Case.model_validate_json(_path(cases_dir, case_id).read_text(encoding="utf-8"))


def load_packet(cases_dir: str | Path, case_id: str) -> Packet:
    case = load_case_with_labels(cases_dir, case_id)
    return Packet.model_validate(case.model_dump(exclude={"labels", "provenance"}))


def list_cases(cases_dir: str | Path, policy_id: str | None = None) -> list[CaseSummary]:
    out = []
    for path in sorted(Path(cases_dir).glob("*.json")):
        if not _ID.fullmatch(path.stem):  # skips split.json
            continue
        case = load_packet(cases_dir, path.stem)
        if policy_id in (None, case.policy_id):
            out.append(
                CaseSummary(
                    case_id=path.stem,
                    policy_id=case.policy_id,
                    requested_service=case.requested_service,
                )
            )
    return out


def load_split(cases_dir: str | Path) -> dict[str, list[str]]:
    return json.loads((Path(cases_dir) / "split.json").read_text(encoding="utf-8"))


def split_sha256(split: dict[str, list[str]], cases_dir: str | Path) -> str:
    """SHA-256 of the sorted test ids (newline-joined) plus the bytes of those case files.

    CRLF is normalised so a Windows checkout with autocrlf hashes the same as Linux CI.
    """
    ids = sorted(split["test"])
    h = hashlib.sha256("\n".join(ids).encode())
    for case_id in ids:
        h.update((Path(cases_dir) / f"{case_id}.json").read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()
