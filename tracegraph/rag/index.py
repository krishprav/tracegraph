"""BM25 lexical index, dense vector cosine index, and Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def tokenize_lexical(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class IndexHit:
    """Single ranked hit from an index."""

    key: str
    score: float
    rank: int


@dataclass(frozen=True)
class FusedHit:
    """Combined hit produced by Reciprocal Rank Fusion."""

    key: str
    rrf_score: float
    bm25_score: float | None = None
    bm25_rank: int | None = None
    vector_score: float | None = None
    vector_rank: int | None = None


class BM25Index:
    """In-memory Okapi BM25 index."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._doc_freqs: dict[str, int] = defaultdict(int)
        self._term_freqs: dict[str, Counter[str]] = {}
        self._doc_lengths: dict[str, int] = {}
        self._total_length: int = 0

    def __len__(self) -> int:
        return len(self._term_freqs)

    def add(self, key: str, text: str) -> None:
        if key in self._term_freqs:
            self.remove(key)
        tokens = tokenize_lexical(text)
        tf = Counter(tokens)
        self._term_freqs[key] = tf
        self._doc_lengths[key] = len(tokens)
        self._total_length += len(tokens)
        for term in tf:
            self._doc_freqs[term] += 1

    def remove(self, key: str) -> None:
        tf = self._term_freqs.pop(key, None)
        if tf is None:
            return
        self._total_length -= self._doc_lengths.pop(key, 0)
        for term in tf:
            self._doc_freqs[term] -= 1
            if self._doc_freqs[term] <= 0:
                del self._doc_freqs[term]

    def search(self, query: str, top_k: int = 10) -> list[IndexHit]:
        num_docs = len(self._term_freqs)
        if num_docs == 0 or top_k <= 0:
            return []

        query_terms = tokenize_lexical(query)
        if not query_terms:
            return []

        avgdl = self._total_length / num_docs if num_docs else 1.0
        scores: dict[str, float] = defaultdict(float)

        for term in set(query_terms):
            df = self._doc_freqs.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
            for key, tf_map in self._term_freqs.items():
                freq = tf_map.get(term, 0)
                if freq == 0:
                    continue
                dl = self._doc_lengths[key]
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                scores[key] += idf * ((freq * (self.k1 + 1.0)) / denom)

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        return [
            IndexHit(key=key, score=round(score, 6), rank=idx + 1)
            for idx, (key, score) in enumerate(ranked)
        ]


class DenseVectorIndex:
    """In-memory dense vector index using cosine similarity."""

    def __init__(self) -> None:
        self._vectors: dict[str, list[float]] = {}

    def __len__(self) -> int:
        return len(self._vectors)

    @staticmethod
    def _normalize(vec: Sequence[float]) -> list[float]:
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            return [0.0 for _ in vec]
        return [v / norm for v in vec]

    def add(self, key: str, vector: Sequence[float]) -> None:
        self._vectors[key] = self._normalize(vector)

    def remove(self, key: str) -> None:
        self._vectors.pop(key, None)

    def search(self, query_vector: Sequence[float], top_k: int = 10) -> list[IndexHit]:
        if not self._vectors or top_k <= 0:
            return []
        q = self._normalize(query_vector)
        scored: list[tuple[str, float]] = []
        for key, vec in self._vectors.items():
            sim = sum(a * b for a, b in zip(q, vec, strict=False))
            scored.append((key, sim))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return [
            IndexHit(key=key, score=round(score, 6), rank=idx + 1)
            for idx, (key, score) in enumerate(scored[:top_k])
        ]


def reciprocal_rank_fusion(
    bm25_hits: Sequence[IndexHit],
    vector_hits: Sequence[IndexHit],
    k: int = 60,
    bm25_weight: float = 1.0,
    vector_weight: float = 1.0,
) -> list[FusedHit]:
    """Merge lexical and dense ranked lists via Reciprocal Rank Fusion."""
    if k <= 0:
        raise ValueError("rrf k must be positive")

    bm25_map = {hit.key: hit for hit in bm25_hits}
    vec_map = {hit.key: hit for hit in vector_hits}
    all_keys = set(bm25_map) | set(vec_map)

    fused: list[FusedHit] = []
    for key in all_keys:
        score = 0.0
        b_hit = bm25_map.get(key)
        v_hit = vec_map.get(key)
        if b_hit is not None:
            score += bm25_weight / (k + b_hit.rank)
        if v_hit is not None:
            score += vector_weight / (k + v_hit.rank)
        fused.append(
            FusedHit(
                key=key,
                rrf_score=round(score, 8),
                bm25_score=b_hit.score if b_hit else None,
                bm25_rank=b_hit.rank if b_hit else None,
                vector_score=v_hit.score if v_hit else None,
                vector_rank=v_hit.rank if v_hit else None,
            )
        )

    fused.sort(key=lambda item: (-item.rrf_score, item.key))
    return fused
