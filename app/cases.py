"""Case store. P2-T4 adds only the freeze hash; P2-T5 adds loading."""

import hashlib
from pathlib import Path


def split_sha256(split: dict[str, list[str]], cases_dir: str | Path) -> str:
    """SHA-256 of the sorted test ids (newline-joined) plus the bytes of those case files.

    CRLF is normalised so a Windows checkout with autocrlf hashes the same as Linux CI.
    """
    ids = sorted(split["test"])
    h = hashlib.sha256("\n".join(ids).encode())
    for case_id in ids:
        h.update((Path(cases_dir) / f"{case_id}.json").read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()
