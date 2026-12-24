"""Hybrid RAG engine combining BM25, dense cosine retrieval, RRF, reranking, and citations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from tracegraph.mcp.security import PromptInjectionScanner
from tracegraph.rag.chunker import DocumentChunk, RecursiveChunker, estimate_tokens
from tracegraph.rag.embedder import DeterministicHashEmbedder, Embedder
from tracegraph.rag.index import BM25Index, DenseVectorIndex, reciprocal_rank_fusion
from tracegraph.rag.reranker import LexicalOverlapReranker, Reranker
from tracegraph.telemetry import TelemetryRecorder

_CITATION_RE = re.compile(r"\[([a-zA-Z0-9_.:-]+#[a-zA-Z0-9_.:-]+)\]")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class RetrievedChunk:
    """Retrieved document chunk with individual and fused ranking scores."""

    chunk: DocumentChunk
    rrf_score: float
    rerank_score: float = 0.0
    bm25_score: float | None = None
    bm25_rank: int | None = None
    vector_score: float | None = None
    vector_rank: int | None = None
    flagged_injection: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.chunk.doc_id,
            "chunk_id": self.chunk.chunk_id,
            "citation": self.chunk.citation_key,
            "text": self.chunk.text,
            "metadata": self.chunk.metadata,
            "rrf_score": self.rrf_score,
            "rerank_score": self.rerank_score,
            "bm25_score": self.bm25_score,
            "bm25_rank": self.bm25_rank,
            "vector_score": self.vector_score,
            "vector_rank": self.vector_rank,
            "flagged_injection": self.flagged_injection,
        }


@dataclass
class RAGAnswer:
    """Grounded answer with inline [doc_id#chunk_id] citations and retrieval diagnostics."""

    query: str
    answer: str
    citations: list[str]
    retrieved: list[RetrievedChunk]
    quarantined_chunks: list[str] = field(default_factory=list)
    citation_grounding_rate: float = 1.0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "answer": self.answer,
            "citations": self.citations,
            "citation_grounding_rate": self.citation_grounding_rate,
            "quarantined_chunks": self.quarantined_chunks,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "retrieved": [item.to_dict() for item in self.retrieved],
        }


class HybridRAGEngine:
    """End-to-end hybrid retrieval and grounded citation synthesis engine."""

    def __init__(
        self,
        chunker: RecursiveChunker | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        scanner: PromptInjectionScanner | None = None,
        telemetry: TelemetryRecorder | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.chunker = chunker or RecursiveChunker()
        self.embedder: Embedder = embedder or DeterministicHashEmbedder()
        self.reranker: Reranker = reranker or LexicalOverlapReranker()
        self.scanner = scanner or PromptInjectionScanner()
        self.telemetry = telemetry
        self.rrf_k = rrf_k

        self.bm25 = BM25Index()
        self.vector_index = DenseVectorIndex()
        self._chunks: dict[str, DocumentChunk] = {}
        self._doc_chunk_keys: dict[str, list[str]] = {}

    @property
    def document_count(self) -> int:
        return len(self._doc_chunk_keys)

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def ingest_document(
        self,
        doc_id: str,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> list[DocumentChunk]:
        # Remove prior version if doc_id is re-ingested.
        if doc_id in self._doc_chunk_keys:
            for old_key in self._doc_chunk_keys[doc_id]:
                self.bm25.remove(old_key)
                self.vector_index.remove(old_key)
                self._chunks.pop(old_key, None)

        chunks = self.chunker.chunk(doc_id=doc_id, text=text, metadata=metadata)
        if not chunks:
            self._doc_chunk_keys[doc_id] = []
            return []

        embeddings = self.embedder.embed([c.text for c in chunks])
        keys: list[str] = []
        for chunk, emb in zip(chunks, embeddings, strict=True):
            key = f"{chunk.doc_id}#{chunk.chunk_id}"
            self._chunks[key] = chunk
            self.bm25.add(key, chunk.text)
            self.vector_index.add(key, emb)
            keys.append(key)

        self._doc_chunk_keys[doc_id] = keys
        return chunks

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
        run_id: str | None = None,
        filter_injections: bool = True,
    ) -> tuple[list[RetrievedChunk], list[str]]:
        if not self._chunks or top_k <= 0:
            return [], []

        def _run_retrieval() -> list[RetrievedChunk]:
            bm25_hits = self.bm25.search(query, top_k=candidate_k)
            q_vec = self.embedder.embed([query])[0]
            vec_hits = self.vector_index.search(q_vec, top_k=candidate_k)
            fused = reciprocal_rank_fusion(bm25_hits, vec_hits, k=self.rrf_k)

            candidates: list[RetrievedChunk] = []
            for hit in fused[:candidate_k]:
                chunk = self._chunks[hit.key]
                candidates.append(
                    RetrievedChunk(
                        chunk=chunk,
                        rrf_score=hit.rrf_score,
                        bm25_score=hit.bm25_score,
                        bm25_rank=hit.bm25_rank,
                        vector_score=hit.vector_score,
                        vector_rank=hit.vector_rank,
                    )
                )
            return candidates

        if self.telemetry and run_id:
            with self.telemetry.start_span(
                run_id=run_id,
                name="rag.retrieve",
                attributes={"rag.top_k": top_k, "rag.candidate_k": candidate_k},
            ) as span:
                candidates = _run_retrieval()
                span.attributes["rag.candidates_returned"] = len(candidates)
        else:
            candidates = _run_retrieval()

        # Scan retrieved chunks for indirect prompt injection payloads.
        safe_candidates: list[RetrievedChunk] = []
        quarantined: list[str] = []
        for cand in candidates:
            scan = self.scanner.scan_text(cand.chunk.text)
            if not scan.is_safe and filter_injections:
                quarantined.append(cand.chunk.citation_key)
                continue
            safe_candidates.append(cand)

        if self.telemetry and run_id:
            with self.telemetry.start_span(
                run_id=run_id,
                name="rag.rerank",
                attributes={
                    "rag.input_candidates": len(safe_candidates),
                    "rag.quarantined_count": len(quarantined),
                    "security.injection_blocked": bool(quarantined),
                },
            ) as span:
                reranked = self.reranker.rerank(query, safe_candidates, top_k=top_k)
                span.attributes["rag.output_count"] = len(reranked)
        else:
            reranked = self.reranker.rerank(query, safe_candidates, top_k=top_k)

        return reranked, quarantined

    @staticmethod
    def compute_citation_grounding_rate(
        answer: str,
        valid_citations: set[str],
    ) -> float:
        """Compute fraction of cited keys that exist in the retrieved context set."""
        found = _CITATION_RE.findall(answer)
        if not found:
            return 0.0 if valid_citations else 1.0
        grounded = sum(1 for key in found if f"[{key}]" in valid_citations)
        return round(grounded / len(found), 4)

    def synthesize_grounded_answer(
        self,
        query: str,
        retrieved: list[RetrievedChunk],
        quarantined: list[str] | None = None,
        run_id: str | None = None,
    ) -> RAGAnswer:
        quarantined = list(quarantined or [])
        if not retrieved:
            answer_text = "No verified supporting context was found for this query."
            return RAGAnswer(
                query=query,
                answer=answer_text,
                citations=[],
                retrieved=[],
                quarantined_chunks=quarantined,
                citation_grounding_rate=1.0,
                prompt_tokens=estimate_tokens(query),
                completion_tokens=estimate_tokens(answer_text),
            )

        # Build an extractive grounded synthesis attaching exact [doc_id#chunk_id] citations.
        top_evidence = retrieved[:3]
        lines: list[str] = []
        used_citations: list[str] = []
        valid_set = {r.chunk.citation_key for r in retrieved}

        for item in top_evidence:
            sentences = [s.strip() for s in _SENTENCE_RE.split(item.chunk.text) if s.strip()]
            lead = sentences[0] if sentences else item.chunk.text.strip()
            citation = item.chunk.citation_key
            lines.append(f"{lead} {citation}")
            if citation not in used_citations:
                used_citations.append(citation)

        answer_text = " ".join(lines)
        grounding_rate = self.compute_citation_grounding_rate(answer_text, valid_set)
        prompt_tokens = estimate_tokens(query) + sum(r.chunk.token_count for r in retrieved)
        completion_tokens = estimate_tokens(answer_text)

        if self.telemetry and run_id:
            with self.telemetry.start_span(
                run_id=run_id,
                name="rag.synthesize",
                attributes={
                    "llm.prompt_tokens": prompt_tokens,
                    "llm.completion_tokens": completion_tokens,
                    "rag.citation_count": len(used_citations),
                    "rag.citation_grounding_rate": grounding_rate,
                },
            ):
                pass

        return RAGAnswer(
            query=query,
            answer=answer_text,
            citations=used_citations,
            retrieved=retrieved,
            quarantined_chunks=quarantined,
            citation_grounding_rate=grounding_rate,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def query(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
        run_id: str | None = None,
    ) -> RAGAnswer:
        retrieved, quarantined = self.retrieve(
            query=query,
            top_k=top_k,
            candidate_k=candidate_k,
            run_id=run_id,
        )
        return self.synthesize_grounded_answer(
            query=query,
            retrieved=retrieved,
            quarantined=quarantined,
            run_id=run_id,
        )
