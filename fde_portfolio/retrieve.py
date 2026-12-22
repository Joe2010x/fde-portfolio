"""Minimal BM25 retrieval — no external dependencies, deterministic, testable."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .corpus import Chunk

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "is", "are", "was",
    "be", "with", "as", "by", "at", "it", "this", "that", "from", "what", "how", "do",
    "does", "can", "i", "we", "you", "our", "your", "if", "not", "but", "when", "which",
}


def tokenize(text: str) -> list[str]:
    toks = [t for t in _TOKEN.findall((text or "").lower()) if t not in _STOP]
    # tiny normaliser so "payments" matches "payment" and "APIs" matches "api"
    return [t[:-1] if len(t) > 4 and t.endswith("s") else t for t in toks]


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int = 0


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = list(chunks)
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(c.heading + "\n" + c.text + "\n" + c.doc) for c in self.chunks]
        self.tf = [Counter(toks) for toks in self.doc_tokens]
        self.lengths = [len(toks) for toks in self.doc_tokens]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        self.n = len(self.chunks)
        df: Counter[str] = Counter()
        for toks in self.doc_tokens:
            df.update(set(toks))
        self.idf = {t: math.log(1 + (self.n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def search(self, query: str, k: int = 4) -> list[Hit]:
        q = tokenize(query)
        if not q or not self.chunks:
            return []
        scored: list[Hit] = []
        for i, tf in enumerate(self.tf):
            length_norm = 1 - self.b + self.b * (self.lengths[i] / (self.avg_len or 1))
            score = 0.0
            for t in q:
                if t not in tf:
                    continue
                f = tf[t]
                score += self.idf.get(t, 0.0) * (f * (self.k1 + 1)) / (f + self.k1 * length_norm)
            if score > 0:
                scored.append(Hit(self.chunks[i], score))
        scored.sort(key=lambda h: (-h.score, h.chunk.doc, h.chunk.index))
        out = scored[:k]
        for rank, h in enumerate(out, 1):
            h.rank = rank
        return out

    def context(self, query: str, k: int = 4, max_chars: int = 2400) -> str:
        """Retrieved chunks formatted for an LLM prompt, with source labels."""
        parts, used = [], 0
        for h in self.search(query, k=k):
            block = f"[{h.rank}] {h.chunk.doc} — {h.chunk.heading}\n{h.chunk.text}"
            if used + len(block) > max_chars and parts:
                break
            parts.append(block)
            used += len(block)
        return "\n\n".join(parts)


def default_index(docs_dir=None) -> BM25Index:
    from .corpus import load_docs
    return BM25Index(load_docs(docs_dir))
