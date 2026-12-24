"""Pluggable embedding interfaces: local deterministic embedder plus OpenAI/Gemini adapters."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import httpx

_WORD_RE = re.compile(r"[a-z0-9_]+")

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "for",
        "with",
        "by",
        "at",
        "from",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "this",
        "that",
        "it",
        "as",
    }
)


@runtime_checkable
class Embedder(Protocol):
    """Embedding backend protocol."""

    @property
    def dimensions(self) -> int: ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class DeterministicHashEmbedder:
    """Zero-dependency deterministic feature-hashing embedder for fast offline retrieval.

    Combines unigrams, bigrams, and character trigrams into an L2-normalized dense vector
    using signed hashing (Weinberger feature hashing).
    """

    def __init__(self, dimensions: int = 384) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self._dimensions = dimensions

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def _extract_features(self, text: str) -> Counter[str]:
        tokens = [t for t in _WORD_RE.findall(text.lower()) if t not in _STOPWORDS]
        feats: Counter[str] = Counter()
        for tok in tokens:
            feats[f"u:{tok}"] += 2
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    feats[f"c:{tok[i : i + 3]}"] += 1
        for i in range(len(tokens) - 1):
            feats[f"b:{tokens[i]}_{tokens[i + 1]}"] += 3
        return feats

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dimensions
        feats = self._extract_features(text)
        for feat, count in feats.items():
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            raw = int.from_bytes(digest, "little")
            bucket = raw % self._dimensions
            sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
            weight = 1.0 + math.log(count)
            vec[bucket] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


class OpenAIEmbedder:
    """OpenAI embeddings HTTP adapter."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        dimensions: int = 384,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 30.0,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._dimensions = dimensions
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        payload = {
            "model": self._model,
            "input": list(texts),
            "dimensions": self._dimensions,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=self._timeout) as client:
            resp = client.post(f"{self._base_url}/embeddings", json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()["data"]
        ordered = sorted(data, key=lambda item: item["index"])
        return [list(item["embedding"]) for item in ordered]


class GeminiEmbedder:
    """Google Gemini embeddings HTTP adapter."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-004",
        dimensions: int = 384,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout: float = 30.0,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._dimensions = dimensions
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        requests_body = [
            {
                "model": f"models/{self._model}",
                "content": {"parts": [{"text": text}]},
                "outputDimensionality": self._dimensions,
            }
            for text in texts
        ]
        url = f"{self._base_url}/models/{self._model}:batchEmbedContents?key={self._api_key}"
        with httpx.Client(timeout=self._timeout) as client:
            resp = client.post(url, json={"requests": requests_body})
            resp.raise_for_status()
            embeddings = resp.json()["embeddings"]
        return [list(item["values"]) for item in embeddings]
