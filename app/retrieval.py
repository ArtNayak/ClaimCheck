import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    policy_id: str
    source: str
    section: str
    chunk_id: str
    text: str


def read_policy(path: Path) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """Return (header, [(section label, body)]); empty sections are dropped."""
    header: dict[str, str] = {}
    sections: list[tuple[str, list[str]]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            sections.append((line[3:].strip(), []))
        elif sections:
            sections[-1][1].append(line)
        elif m := re.match(r"# (\w+): (.*)", line):
            header[m[1]] = m[2].strip()
    return header, [(s, b) for s, lines in sections if (b := "\n".join(lines).strip())]


def _pieces(body: str, max_chars: int) -> list[str]:
    """Paragraphs; a paragraph over max_chars becomes its sentences."""
    out: list[str] = []
    for para in re.split(r"\n\s*\n", body):
        para = para.strip()
        if len(para) > max_chars:
            out += re.split(r"(?<=[.!?])\s+", para)
        elif para:
            out.append(para)
    return out


def chunk_policy(policy_id: str, path: Path, max_chars: int) -> list[Chunk]:
    _, sections = read_policy(path)
    chunks: list[Chunk] = []
    for si, (section, body) in enumerate(sections):
        texts: list[str] = []
        for piece in _pieces(body, max_chars):
            if texts and len(texts[-1]) + 2 + len(piece) <= max_chars:
                texts[-1] += "\n\n" + piece
            else:
                texts.append(piece)
        chunks += [
            Chunk(policy_id, path.name, section, f"{policy_id}:{si:02d}:{ci:02d}", t)
            for ci, t in enumerate(texts)
        ]
    return chunks
