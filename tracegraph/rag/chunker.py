"""Recursive sentence and token-aware document chunker with overlap and metadata."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def estimate_tokens(text: str) -> int:
    """Fast, deterministic token count approximation without external tokenizer files."""
    if not text:
        return 0
    return len(_TOKEN_RE.findall(text))


@dataclass(frozen=True)
class DocumentChunk:
    """A single indexed chunk derived from a source document."""

    doc_id: str
    chunk_id: str
    text: str
    index: int
    start_char: int
    end_char: int
    token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def citation_key(self) -> str:
        return f"[{self.doc_id}#{self.chunk_id}]"


class RecursiveChunker:
    """Splits text recursively by paragraph, sentence, and token windows with overlap."""

    def __init__(self, max_tokens: int = 120, overlap_tokens: int = 24) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if overlap_tokens < 0 or overlap_tokens >= max_tokens:
            raise ValueError("overlap_tokens must be in [0, max_tokens)")
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens

    def _split_into_units(self, text: str) -> list[str]:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        units: list[str] = []
        for para in paragraphs:
            if estimate_tokens(para) <= self.max_tokens:
                units.append(para)
                continue
            sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
            for sent in sentences:
                if estimate_tokens(sent) <= self.max_tokens:
                    units.append(sent)
                else:
                    # Fallback to word-window splitting for very long sentences.
                    words = sent.split()
                    step = max(1, self.max_tokens - self.overlap_tokens)
                    for i in range(0, len(words), step):
                        window = " ".join(words[i : i + self.max_tokens]).strip()
                        if window:
                            units.append(window)
                        if i + self.max_tokens >= len(words):
                            break
        return units

    def chunk(
        self,
        doc_id: str,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> list[DocumentChunk]:
        cleaned = text.strip()
        if not cleaned:
            return []

        base_meta = dict(metadata or {})
        units = self._split_into_units(cleaned)
        grouped_texts: list[str] = []
        current_units: list[str] = []
        current_tokens = 0

        for unit in units:
            unit_tokens = estimate_tokens(unit)
            if current_units and current_tokens + unit_tokens > self.max_tokens:
                grouped_texts.append(" ".join(current_units))
                # Carry trailing units within overlap budget.
                overlap: list[str] = []
                overlap_tok = 0
                for prev in reversed(current_units):
                    prev_tok = estimate_tokens(prev)
                    if overlap_tok + prev_tok <= self.overlap_tokens:
                        overlap.insert(0, prev)
                        overlap_tok += prev_tok
                    else:
                        break
                current_units = overlap + [unit]
                current_tokens = overlap_tok + unit_tokens
            else:
                current_units.append(unit)
                current_tokens += unit_tokens

        if current_units:
            grouped_texts.append(" ".join(current_units))

        chunks: list[DocumentChunk] = []
        search_cursor = 0
        for idx, chunk_text in enumerate(grouped_texts):
            # Locate approximate character offsets in the original text.
            prefix = chunk_text[: min(32, len(chunk_text))]
            found = cleaned.find(prefix, search_cursor)
            if found == -1:
                found = cleaned.find(prefix)
            start_char = found if found != -1 else search_cursor
            end_char = min(len(cleaned), start_char + len(chunk_text))
            search_cursor = max(search_cursor, start_char + 1)

            chunk_meta = {**base_meta, "doc_id": doc_id, "chunk_index": idx}
            chunks.append(
                DocumentChunk(
                    doc_id=doc_id,
                    chunk_id=f"c{idx:03d}",
                    text=chunk_text,
                    index=idx,
                    start_char=start_char,
                    end_char=end_char,
                    token_count=estimate_tokens(chunk_text),
                    metadata=chunk_meta,
                )
            )
        return chunks
