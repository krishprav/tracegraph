"""Pluggable rerankers: local lexical-overlap reranker and HTTP cross-encoder adapter."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import httpx

from tracegraph.rag.index import tokenize_lexical

if TYPE_CHECKING:
    from tracegraph.rag.engine import RetrievedChunk


@runtime_checkable
class Reranker(Protocol):
    """Reranks fused retrieval candidates for a query."""

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]: ...


class LexicalOverlapReranker:
    """Fast local reranker combining exact phrase match, term coverage, bigrams, and RRF prior."""

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not candidates or top_k <= 0:
            return []

        q_tokens = tokenize_lexical(query)
        q_set = set(q_tokens)
        q_bigrams = set(zip(q_tokens, q_tokens[1:], strict=False))
        q_lower = query.lower().strip()

        max_rrf = max((c.rrf_score for c in candidates), default=1.0) or 1.0
        reranked: list[RetrievedChunk] = []

        for cand in candidates:
            c_tokens = tokenize_lexical(cand.chunk.text)
            c_set = set(c_tokens)
            c_bigrams = set(zip(c_tokens, c_tokens[1:], strict=False))

            coverage = (len(q_set & c_set) / len(q_set)) if q_set else 0.0
            bigram_overlap = (len(q_bigrams & c_bigrams) / len(q_bigrams)) if q_bigrams else 0.0
            phrase_bonus = 1.0 if (q_lower and q_lower in cand.chunk.text.lower()) else 0.0
            rrf_norm = cand.rrf_score / max_rrf

            score = (
                0.45 * rrf_norm
                + 0.30 * coverage
                + 0.15 * bigram_overlap
                + 0.10 * phrase_bonus
            )
            reranked.append(replace(cand, rerank_score=round(score, 6)))

        reranked.sort(key=lambda item: (-item.rerank_score, item.chunk.doc_id, item.chunk.chunk_id))
        return reranked[:top_k]


class CrossEncoderHTTPAdapter:
    """HTTP adapter for external cross-encoder rerank APIs (e.g., Cohere / TEI / Jina)."""

    def __init__(
        self,
        endpoint_url: str,
        api_key: str | None = None,
        model: str = "rerank-v3.5",
        timeout: float = 20.0,
    ) -> None:
        self._endpoint_url = endpoint_url
        self._api_key = api_key
        self._model = model
        self._timeout = timeout

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not candidates or top_k <= 0:
            return []

        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        payload = {
            "model": self._model,
            "query": query,
            "documents": [c.chunk.text for c in candidates],
            "top_n": min(top_k, len(candidates)),
        }
        with httpx.Client(timeout=self._timeout) as client:
            resp = client.post(self._endpoint_url, json=payload, headers=headers)
            resp.raise_for_status()
            results = resp.json().get("results", [])

        reranked: list[RetrievedChunk] = []
        for item in results:
            idx = int(item["index"])
            score = float(item["relevance_score"])
            reranked.append(replace(candidates[idx], rerank_score=round(score, 6)))
        reranked.sort(key=lambda item: -item.rerank_score)
        return reranked[:top_k]
