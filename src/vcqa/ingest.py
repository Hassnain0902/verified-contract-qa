"""Load contracts and split them into overlapping chunks that keep character offsets.

Offsets matter: they let the UI highlight evidence and let us score retrieval
against LegalBench-RAG's character spans.
"""
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    start: int   # inclusive char offset in the contract
    end: int     # exclusive
    text: str


def _cut_point(text, start, end, min_len):
    """Prefer to end a chunk at a paragraph, line, sentence, or word boundary."""
    window = text[start:end]
    for sep in ("\n\n", "\n", ". ", "; ", " "):
        i = window.rfind(sep)
        if i >= min_len:
            return start + i + len(sep)
    return end


def chunk_text(text, doc_id, size=1200, overlap=200):
    chunks = []
    n = len(text)
    start = 0
    while start < n:
        end = min(start + size, n)
        if end < n:
            end = _cut_point(text, start, end, size // 2)
        s, e = start, end
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            chunks.append(Chunk(f"{doc_id}::{len(chunks)}", doc_id, s, e, text[s:e]))
        if end >= n:
            break
        nxt = max(end - overlap, start + 1)
        while nxt < end and not text[nxt - 1].isspace():   # start the overlap on a word boundary
            nxt += 1
        start = nxt
    return chunks


class ContractStore:
    """Contracts on disk. A doc_id is the path relative to the corpus root,
    which is exactly LegalBench-RAG's `file_path` (e.g. "cuad/xyz.txt")."""

    def __init__(self, root, pattern="**/*.txt"):
        self.root = Path(root)
        self.pattern = pattern
        self._cache = {}

    def list(self):
        if not self.root.exists():
            return []
        return sorted(p.relative_to(self.root).as_posix() for p in self.root.glob(self.pattern))

    def get(self, doc_id):
        if doc_id not in self._cache:
            self._cache[doc_id] = (self.root / doc_id).read_text(encoding="utf-8", errors="ignore")
        return self._cache[doc_id]


class MultiStore:
    """Several stores shown as one list (demo contracts first, then CUAD)."""

    def __init__(self, stores):
        self.stores = stores
        self._owner = {}

    def list(self):
        out = []
        for st in self.stores:
            for d in st.list():
                self._owner.setdefault(d, st)
                out.append(d)
        return out

    def get(self, doc_id):
        if doc_id not in self._owner:
            self.list()
        return self._owner[doc_id].get(doc_id)


def open_store(cfg):
    """Bundled demo contracts (data/sample/corpus) plus the CUAD corpus if downloaded."""
    from .config import resolve

    c = cfg["corpus"]
    return MultiStore([ContractStore(resolve(c["sample_root"]), c["sample_pattern"]),
                       ContractStore(resolve(c["root"]), c["pattern"])])
