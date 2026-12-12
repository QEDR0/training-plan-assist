"""Splits the local documents into sections."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DOCUMENTS = ROOT / "data" / "research_documents"
CACHE = ROOT / ".cache"
MODEL = "BAAI/bge-small-en-v1.5"
INDEX_FORMAT = 2 


def load_chunks(directory: Path = DOCUMENTS) -> list[dict]:
    chunks = []
    for path in sorted(directory.glob("*.md")):
        chunks.extend(_document_chunks(path))
    return chunks


def _document_chunks(path: Path) -> list[dict]:
    chunks = []
    title = ""
    heading = "Introduction"
    lines = []

    def add_section():
        text = "\n".join(lines).strip()
        if text:
            chunks.append(
                {
                    "id": f"{path.stem}#{len(chunks) + 1}",
                    "document": path.name,
                    "title": title,
                    "section": heading,
                    "text": text,
                }
            )

    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            add_section()
            heading = line[3:].strip()
            lines = []
        else:
            lines.append(line)
    add_section()
    return chunks


class DocumentIndex:
    def __init__(self, chunks: list[dict], embeddings):
        self.chunks = chunks
        self.embeddings = embeddings

    def search(self, query: str, limit: int = 3) -> list[dict]:
        query_vector = np.asarray(list(self.embeddings.query_embed(query))[0])
        norm = np.linalg.norm(query_vector)
        if norm == 0:
            raise ValueError("Empty query embedding")
        query_vector = query_vector / norm
        scores = self.vectors @ query_vector
        order = np.argsort(-scores)[:limit]
        return [
            {**self.chunks[int(i)], "score": round(float(scores[i]), 4)} for i in order
        ]


def build_index(directory: Path = DOCUMENTS, cache: Path = CACHE, embeddings=None):
    chunks = load_chunks(directory)
    if not chunks:
        raise ValueError("No documents found")
    if embeddings is None:
        from fastembed import TextEmbedding

        embeddings = TextEmbedding(model_name=MODEL, cache_dir=str(cache / "fastembed"))
    digest = hashlib.sha256(
        json.dumps(
            {"model": MODEL, "format": INDEX_FORMAT, "chunks": chunks}, sort_keys=True
        ).encode()
    ).hexdigest()
    index_file = cache / "index" / f"{digest}.json"
    if index_file.exists():
        vectors = np.asarray(
            json.loads(index_file.read_text(encoding="utf-8")), dtype=float
        )
    else:
        vectors = np.asarray(
            list(
                embeddings.embed(
                    [f"{chunk['section']}\n{chunk['text']}" for chunk in chunks]
                )
            )
        )
        index_file.parent.mkdir(parents=True, exist_ok=True)
        index_file.write_text(json.dumps(vectors.tolist()), encoding="utf-8")
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise ValueError("Invalid document index")
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(lengths == 0):
        raise ValueError("Empty document embedding")
    index = DocumentIndex(chunks, embeddings)
    index.vectors = vectors / lengths
    return index
