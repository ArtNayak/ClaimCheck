import hashlib
import json
import logging
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from app.schemas import Citation, Requirements, RequirementSpec, RetrievalConfig

log = logging.getLogger(__name__)


@dataclass
class Chunk:
    policy_id: str
    source: str
    section: str
    chunk_id: str
    text: str


@dataclass
class Passage(Chunk):
    score: float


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


@cache
def _model(name: str) -> SentenceTransformer:
    return SentenceTransformer(name)


def _embed(model: str, texts: list[str]) -> list[list[float]]:
    return _model(model).encode(texts, normalize_embeddings=True).tolist()


def manifest_for(cfg: RetrievalConfig, reqs: Requirements) -> dict:
    # CRLF normalised so a Windows checkout hashes like Linux CI
    sha = {
        Path(spec.file).name: hashlib.sha256(
            Path(spec.file).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        for spec in reqs.policies.values()
    }
    return {"model": cfg.model, "chunk_max_chars": cfg.chunk_max_chars, "policies": sha}


def build_index(cfg: RetrievalConfig, reqs: Requirements) -> dict:
    """Wipe and rebuild the collection, then write manifest.json."""
    client = chromadb.PersistentClient(path=cfg.index_dir)
    try:
        client.delete_collection(cfg.collection)
    except Exception:  # shortcut: chroma raises a version-specific error when absent
        pass
    col = client.create_collection(cfg.collection, configuration={"hnsw": {"space": "cosine"}})
    chunks = [
        c
        for pid, spec in reqs.policies.items()
        for c in chunk_policy(pid, Path(spec.file), cfg.chunk_max_chars)
    ]
    col.add(
        ids=[c.chunk_id for c in chunks],
        documents=[c.text for c in chunks],
        embeddings=_embed(cfg.model, [c.text for c in chunks]),
        metadatas=[
            {
                "policy_id": c.policy_id,
                "source": c.source,
                "section": c.section,
                "chunk_id": c.chunk_id,
            }
            for c in chunks
        ],
    )
    manifest = manifest_for(cfg, reqs)
    (Path(cfg.index_dir) / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    log.info("indexed %d chunks", len(chunks))
    return manifest


class Retriever:
    def __init__(self, cfg: RetrievalConfig, reqs: Requirements) -> None:
        self.cfg = cfg
        mpath = Path(cfg.index_dir) / "manifest.json"
        want = manifest_for(cfg, reqs)
        have = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else None
        if have != want:
            log.info("index missing or stale, rebuilding")
            build_index(cfg, reqs)
        self._col = chromadb.PersistentClient(path=cfg.index_dir).get_collection(cfg.collection)
        self.policy_versions = {
            pid: read_policy(Path(spec.file))[0]["version"] for pid, spec in reqs.policies.items()
        }

    def search(self, policy_id: str, query: str, k: int | None = None) -> list[Passage]:
        res = self._col.query(
            query_embeddings=_embed(self.cfg.model, [query]),
            n_results=k or self.cfg.top_k,
            where={"policy_id": policy_id},
        )
        return [
            Passage(m["policy_id"], m["source"], m["section"], m["chunk_id"], doc, round(1 - d, 3))
            for m, doc, d in zip(
                res["metadatas"][0], res["documents"][0], res["distances"][0], strict=True
            )
        ]

    def cite(self, req: RequirementSpec) -> tuple[Citation | None, bool, list[Passage]]:
        top = self.search(req.policy_id, req.query)
        if top and top[0].score >= self.cfg.min_score:
            t = top[0]
            return (
                Citation(source=t.source, section=t.section, score=t.score, passage=t.text[:300]),
                False,
                top,
            )
        return None, True, top
