# TraceGraph

TraceGraph is a Python 3.12+ Applied AI runtime combining Hybrid RAG (BM25 + dense vector search with Reciprocal Rank Fusion and reranking), a least-privilege Model Context Protocol (MCP) tool server, a stateful graph agent orchestrator with persistent checkpoints and Human-in-the-Loop (HITL) interrupts, and an LLMOps observability and evaluation gate.

Everything runs offline and deterministically out of the box with no GPU or external API keys required, while providing clean adapters for PostgreSQL (`pgvector` HNSW + `tsvector` GIN), OpenAI/Gemini embeddings, and external cross-encoder rerankers.

## Architecture

```
                         +=============================+
                         |        FastAPI Service      |
                         |  /api/documents  /api/query |
                         |  /api/runs       /api/traces|
                         |  /mcp (HTTP/SSE) /metrics   |
                         +==============+==============+
                                        |
          +=============================+=============================+
          |                             |                             |
          v                             v                             v
+===================+        +====================+        +====================+
| Hybrid RAG Engine |        |  StateGraph Agent  |        |     MCP Server     |
| - RecursiveChunker|        | - Conditional edges|        | - JSON-RPC 2.0     |
| - BM25 + Cosine   |        | - Max-step guard   |        | - Allowlist/Schema |
| - RRF + Reranker  |        | - SQLite/PG ckpts  |        | - Injection guard  |
| - [doc#chunk] cite|        | - HITL interrupts  |        | - Signed HITL token|
+=========+=========+        +==========+=========+        +==========+=========+
          |                             |                             |
          +=============================+=============================+
                                        |
                                        v
                        +===============================+
                        |   LLMOps Telemetry & Evals    |
                        | - OTel-compatible JSON spans  |
                        | - Prometheus /metrics         |
                        | - CI eval gate (Recall, MRR,  |
                        |   faithfulness, security)     |
                        +===============================+
```

## Components

1. **Hybrid RAG Engine (`tracegraph/rag/`)**
   - `chunker.py`: Recursive paragraph, sentence, and token-window chunker with overlap, character offsets, and metadata preservation.
   - `embedder.py`: Pluggable `Embedder` protocol with a local deterministic feature-hashing embedder (`DeterministicHashEmbedder`) plus `OpenAIEmbedder` and `GeminiEmbedder` HTTP adapters.
   - `index.py`: Okapi BM25 lexical index, L2-normalized dense cosine vector index, and Reciprocal Rank Fusion (`reciprocal_rank_fusion`).
   - `reranker.py`: `LexicalOverlapReranker` and `CrossEncoderHTTPAdapter`.
   - `pgvector_store.py` & `db/schema.sql`: PostgreSQL schema with `pgvector` HNSW cosine index, stored `tsvector` GIN index, and SQL-side RRF query.
   - `engine.py`: End-to-end ingestion, hybrid retrieval, indirect prompt-injection quarantine on retrieved chunks, and extractive grounded synthesis with `[doc_id#chunk_id]` citations.

2. **MCP Server & Security (`tracegraph/mcp/`)**
   - `server.py` & `stdio.py`: JSON-RPC 2.0 server implementing `initialize`, `tools/list`, and `tools/call` over HTTP/SSE (`POST /mcp`) and stdio (`tracegraph-mcp-stdio`).
   - `security.py`: Least-privilege `ToolPolicyEngine` enforcing tool allowlists, JSON Schema argument validation, read-only vs. write classification, single-use HMAC-signed HITL approval tokens bound to `(run_id, tool_name, args_hash)`, and `PromptInjectionScanner`.

3. **Stateful Graph Agent Runtime (`tracegraph/graph/`)**
   - `runtime.py`: Cyclic/DAG `StateGraph` with typed state updates, conditional routing, `max_steps` loop budget guard, per-step persistence, and HITL interrupt/resume.
   - `checkpoints.py`: `SQLiteCheckpointStore` (WAL mode) and `PostgresCheckpointStore` keyed by `run_id` and `thread_id`.
   - `agent.py`: End-to-end RAG + MCP + HITL workflow (`scan_input -> retrieve -> plan_action -> execute_tool -> synthesize`).

4. **Observability & CI Evaluation Gate (`tracegraph/telemetry.py`, `tracegraph/eval/`)**
   - `telemetry.py`: Records OpenTelemetry-compatible JSON spans with latency, token counts, estimated USD cost, injection blocks, and citation grounding rate. Served at `GET /api/traces/{run_id}` and `GET /metrics`.
   - `eval/cli.py`: Automated evaluation CLI grading Recall@K, MRR, citation faithfulness, prompt-injection block rate, and MCP tool-policy compliance against `evals/corpus.json` and `evals/dataset.jsonl`. Exits non-zero on regression.

## Quickstart

Install dependencies with `uv`:

```bash
uv sync --extra dev
```

Run the API server locally:

```bash
uv run uvicorn tracegraph.api:app --reload
```

Or run the full stack with PostgreSQL + `pgvector`:

```bash
docker compose up --build
```

## Example Workflow

Ingest a document and run a grounded hybrid RAG query:

```bash
curl -s -X POST http://127.0.0.1:8000/api/documents \
  -H "Content-Type: application/json" \
  -d '{"doc_id":"runbook-1","text":"Write tools require HITL approval before execution."}'

curl -s -X POST http://127.0.0.1:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"query":"What do write tools require before execution?","top_k":3}'
```

Start a stateful agent run that triggers an HITL interrupt on a write tool, then approve and resume from the saved checkpoint:

```bash
curl -s -X POST http://127.0.0.1:8000/api/runs \
  -H "Content-Type: application/json" \
  -d '{"thread_id":"ops-1","query":"Create incident ticket for latency spike"}'

# Approve the returned run_id to mint a bound approval token and resume:
curl -s -X POST http://127.0.0.1:8000/api/runs/<run_id>/approve \
  -H "Content-Type: application/json" \
  -d '{"reviewer":"oncall-eng","comment":"Verified alert in dashboard"}'

# Inspect OpenTelemetry-compatible spans for the run:
curl -s http://127.0.0.1:8000/api/traces/<run_id>
```

Call the MCP endpoint over JSON-RPC 2.0:

```bash
curl -s -X POST http://127.0.0.1:8000/mcp \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}'
```

## Verification

Run linting, tests, and the CI evaluation gate:

```bash
uv run ruff check tracegraph tests
uv run pytest -v
uv run python -m tracegraph.eval.cli --min-recall 0.85 --min-injection-block 1.0
```
