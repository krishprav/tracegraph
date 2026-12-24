"""PostgreSQL + pgvector hybrid search adapter matching db/schema.sql."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from tracegraph.rag.chunker import DocumentChunk


def format_pgvector(vector: Sequence[float]) -> str:
    """Format a Python float sequence as a pgvector literal string."""
    return "[" + ",".join(f"{v:.8f}" for v in vector) + "]"


class PgVectorHybridStore:
    """Hybrid search SQL adapter using pgvector HNSW cosine distance + tsvector GIN + SQL RRF."""

    HYBRID_SEARCH_SQL = """
    WITH vector_ranked AS (
        SELECT
            chunk_id,
            doc_id,
            chunk_index,
            content,
            start_char,
            end_char,
            token_count,
            metadata,
            1 - (embedding <=> %(query_vec)s::vector) AS vector_score,
            ROW_NUMBER() OVER (ORDER BY embedding <=> %(query_vec)s::vector ASC) AS vector_rank
        FROM document_chunks
        ORDER BY embedding <=> %(query_vec)s::vector ASC
        LIMIT %(candidate_k)s
    ),
    lexical_ranked AS (
        SELECT
            chunk_id,
            doc_id,
            chunk_index,
            content,
            start_char,
            end_char,
            token_count,
            metadata,
            ts_rank_cd(tsv, plainto_tsquery('english', %(query_text)s)) AS bm25_score,
            ROW_NUMBER() OVER (
                ORDER BY ts_rank_cd(tsv, plainto_tsquery('english', %(query_text)s)) DESC
            ) AS bm25_rank
        FROM document_chunks
        WHERE tsv @@ plainto_tsquery('english', %(query_text)s)
        ORDER BY bm25_score DESC
        LIMIT %(candidate_k)s
    ),
    combined AS (
        SELECT
            COALESCE(v.chunk_id, l.chunk_id) AS chunk_id,
            COALESCE(v.doc_id, l.doc_id) AS doc_id,
            COALESCE(v.chunk_index, l.chunk_index) AS chunk_index,
            COALESCE(v.content, l.content) AS content,
            COALESCE(v.start_char, l.start_char) AS start_char,
            COALESCE(v.end_char, l.end_char) AS end_char,
            COALESCE(v.token_count, l.token_count) AS token_count,
            COALESCE(v.metadata, l.metadata) AS metadata,
            l.bm25_score,
            l.bm25_rank,
            v.vector_score,
            v.vector_rank,
            (
                COALESCE(%(bm25_weight)s / (%(rrf_k)s + l.bm25_rank), 0.0)
                + COALESCE(%(vector_weight)s / (%(rrf_k)s + v.vector_rank), 0.0)
            ) AS rrf_score
        FROM vector_ranked v
        FULL OUTER JOIN lexical_ranked l ON v.chunk_id = l.chunk_id
    )
    SELECT *
    FROM combined
    ORDER BY rrf_score DESC, doc_id ASC, chunk_id ASC
    LIMIT %(top_k)s;
    """

    def __init__(self, dsn: str, rrf_k: int = 60) -> None:
        self.dsn = dsn
        self.rrf_k = rrf_k

    def build_search_params(
        self,
        query_text: str,
        query_vector: Sequence[float],
        top_k: int = 5,
        candidate_k: int = 20,
        bm25_weight: float = 1.0,
        vector_weight: float = 1.0,
    ) -> dict[str, Any]:
        return {
            "query_text": query_text,
            "query_vec": format_pgvector(query_vector),
            "top_k": top_k,
            "candidate_k": candidate_k,
            "rrf_k": self.rrf_k,
            "bm25_weight": bm25_weight,
            "vector_weight": vector_weight,
        }

    def upsert_document(
        self,
        doc_id: str,
        title: str,
        source: str,
        metadata: dict[str, Any],
        chunks: Sequence[DocumentChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        try:
            import psycopg
        except ImportError as exc:
            raise RuntimeError(
                "psycopg is required for PgVectorHybridStore. "
                "Install with `uv sync --extra postgres`."
            ) from exc

        with psycopg.connect(self.dsn) as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO documents (doc_id, title, source, metadata)
                VALUES (%s, %s, %s, %s::jsonb)
                ON CONFLICT (doc_id) DO UPDATE SET
                    title = EXCLUDED.title,
                    source = EXCLUDED.source,
                    metadata = EXCLUDED.metadata,
                    updated_at = NOW();
                """,
                (doc_id, title, source, json.dumps(metadata)),
            )
            cur.execute("DELETE FROM document_chunks WHERE doc_id = %s;", (doc_id,))
            for chunk, emb in zip(chunks, embeddings, strict=True):
                cur.execute(
                    """
                    INSERT INTO document_chunks (
                        chunk_id, doc_id, chunk_index, content,
                        start_char, end_char, token_count, metadata, embedding
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::vector);
                    """,
                    (
                        f"{doc_id}#{chunk.chunk_id}",
                        doc_id,
                        chunk.index,
                        chunk.text,
                        chunk.start_char,
                        chunk.end_char,
                        chunk.token_count,
                        json.dumps(chunk.metadata),
                        format_pgvector(emb),
                    ),
                )
            conn.commit()
        return len(chunks)

    def hybrid_search(
        self,
        query_text: str,
        query_vector: Sequence[float],
        top_k: int = 5,
        candidate_k: int = 20,
    ) -> list[dict[str, Any]]:
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:
            raise RuntimeError(
                "psycopg is required for PgVectorHybridStore. "
                "Install with `uv sync --extra postgres`."
            ) from exc

        params = self.build_search_params(
            query_text=query_text,
            query_vector=query_vector,
            top_k=top_k,
            candidate_k=candidate_k,
        )
        with psycopg.connect(self.dsn, row_factory=dict_row) as conn, conn.cursor() as cur:
            cur.execute(self.HYBRID_SEARCH_SQL, params)
            return list(cur.fetchall())
