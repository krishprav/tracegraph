"""Hybrid RAG engine: chunking, BM25 + dense vector indexing, RRF, reranking, and citations."""

from tracegraph.rag.chunker import DocumentChunk, RecursiveChunker
from tracegraph.rag.embedder import (
    DeterministicHashEmbedder,
    Embedder,
    GeminiEmbedder,
    OpenAIEmbedder,
)
from tracegraph.rag.engine import HybridRAGEngine, RAGAnswer, RetrievedChunk
from tracegraph.rag.index import BM25Index, DenseVectorIndex, reciprocal_rank_fusion
from tracegraph.rag.pgvector_store import PgVectorHybridStore
from tracegraph.rag.reranker import CrossEncoderHTTPAdapter, LexicalOverlapReranker, Reranker

__all__ = [
    "BM25Index",
    "CrossEncoderHTTPAdapter",
    "DenseVectorIndex",
    "DeterministicHashEmbedder",
    "DocumentChunk",
    "Embedder",
    "GeminiEmbedder",
    "HybridRAGEngine",
    "LexicalOverlapReranker",
    "OpenAIEmbedder",
    "PgVectorHybridStore",
    "RAGAnswer",
    "RecursiveChunker",
    "Reranker",
    "RetrievedChunk",
    "reciprocal_rank_fusion",
]
