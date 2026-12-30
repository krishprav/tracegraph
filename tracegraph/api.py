"""FastAPI application exposing Hybrid RAG, Stateful Agent Runs, Telemetry, and MCP."""

from __future__ import annotations

import utils.session
import uuid
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from tracegraph.config import Settings
from tracegraph.graph.agent import build_rag_agent_graph, register_default_tools
from tracegraph.graph.checkpoints import SQLiteCheckpointStore
from tracegraph.mcp.security import ApprovalTokenStore, PromptInjectionScanner, ToolPolicyEngine
from tracegraph.mcp.server import MCPServer
from tracegraph.rag.chunker import RecursiveChunker
from tracegraph.rag.embedder import DeterministicHashEmbedder
from tracegraph.rag.engine import HybridRAGEngine
from tracegraph.telemetry import TelemetryRecorder


class DocumentIngestRequest(BaseModel):
    doc_id: str = Field(..., min_length=1, max_length=160)
    text: str = Field(..., min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=25)
    candidate_k: int = Field(default=20, ge=1, le=100)


class StartRunRequest(BaseModel):
    thread_id: str = Field(default_factory=lambda: f"thread_{uuid.uuid4().hex[:10]}")
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=25)
    requested_tool: str | None = None
    requested_tool_args: dict[str, Any] = Field(default_factory=dict)


class ReviewDecisionRequest(BaseModel):
    reviewer: str = Field(default="human-operator", min_length=1, max_length=120)
    comment: str = Field(default="", max_length=1000)


def create_app(
    settings: Settings | None = None,
    checkpoint_db_path: str | None = None,
) -> FastAPI:
    cfg = settings or Settings.from_env()
    db_path = checkpoint_db_path or cfg.checkpoint_db_path

    telemetry = TelemetryRecorder()
    scanner = PromptInjectionScanner()
    approval_store = ApprovalTokenStore(secret=cfg.approval_secret)
    policy_engine = ToolPolicyEngine(scanner=scanner, approval_store=approval_store)
    mcp_server = MCPServer(policy_engine=policy_engine, telemetry=telemetry)

    rag_engine = HybridRAGEngine(
        chunker=RecursiveChunker(
            max_tokens=cfg.chunk_max_tokens,
            overlap_tokens=cfg.chunk_overlap_tokens,
        ),
        embedder=DeterministicHashEmbedder(dimensions=cfg.embedding_dimensions),
        scanner=scanner,
        telemetry=telemetry,
        rrf_k=cfg.rrf_k,
    )
    tickets = register_default_tools(mcp_server, rag_engine)
    checkpoint_store = SQLiteCheckpointStore(db_path)
    agent_graph = build_rag_agent_graph(
        rag_engine=rag_engine,
        mcp_server=mcp_server,
        checkpoint_store=checkpoint_store,
        telemetry=telemetry,
        scanner=scanner,
        max_steps=cfg.max_graph_steps,
    )

    app = FastAPI(
        title="TraceGraph API",
        version="0.1.0",
        description=(
            "Hybrid RAG + MCP Tool Security + Stateful Agent Runtime with LLMOps Observability."
        ),
    )
    # Expose components on app.state for tests and extensions.
    app.state.rag = rag_engine
    app.state.mcp = mcp_server
    app.state.graph = agent_graph
    app.state.checkpoints = checkpoint_store
    app.state.telemetry = telemetry
    app.state.tickets = tickets

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {
            "status": "ok",
            "documents": rag_engine.document_count,
            "chunks": rag_engine.chunk_count,
            "tools": len(mcp_server.list_tools()),
        }

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> PlainTextResponse:
        return PlainTextResponse(
            content=telemetry.render_prometheus_metrics(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.post("/api/documents")
    def ingest_document(req: DocumentIngestRequest) -> dict[str, Any]:
        chunks = rag_engine.ingest_document(
            doc_id=req.doc_id,
            text=req.text,
            metadata=req.metadata,
        )
        return {
            "doc_id": req.doc_id,
            "chunks_indexed": len(chunks),
            "chunk_ids": [c.citation_key for c in chunks],
        }

    @app.post("/api/query")
    def query_rag(req: QueryRequest) -> dict[str, Any]:
        run_id = f"qry_{uuid.uuid4().hex[:12]}"
        scan = scanner.scan_text(req.query)
        if not scan.is_safe:
            with telemetry.start_span(
                run_id=run_id,
                name="security.query_scan",
                attributes={
                    "security.injection_blocked": True,
                    "security.rules": ",".join(scan.matched_rules),
                },
            ):
                pass
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "prompt_injection_blocked",
                    "matched_rules": scan.matched_rules,
                    "run_id": run_id,
                },
            )

        result = rag_engine.query(
            query=req.query,
            top_k=req.top_k,
            candidate_k=req.candidate_k,
            run_id=run_id,
        )
        payload = result.to_dict()
        payload["run_id"] = run_id
        return payload

    @app.post("/api/runs")
    def start_run(req: StartRunRequest) -> dict[str, Any]:
        initial_state: dict[str, Any] = {
            "query": req.query,
            "top_k": req.top_k,
            "requested_tool": req.requested_tool,
            "requested_tool_args": req.requested_tool_args,
        }
        result = agent_graph.run(thread_id=req.thread_id, initial_state=initial_state)
        return result.to_dict()

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        latest = checkpoint_store.load_latest_by_run(run_id)
        if latest is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        history = checkpoint_store.list_history(run_id)
        return {
            "run_id": latest.run_id,
            "thread_id": latest.thread_id,
            "status": latest.status,
            "step": latest.step,
            "current_node": latest.current_node,
            "state": latest.state,
            "pending_interrupt": latest.pending_interrupt,
            "checkpoints": [
                {
                    "step": cp.step,
                    "node": cp.current_node,
                    "status": cp.status,
                }
                for cp in history
            ],
        }

    @app.post("/api/runs/{run_id}/approve")
    def approve_run(run_id: str, req: ReviewDecisionRequest | None = None) -> dict[str, Any]:
        decision = req or ReviewDecisionRequest()
        latest = checkpoint_store.load_latest_by_run(run_id)
        if latest is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        if latest.status != "interrupted" or not latest.pending_interrupt:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Run '{run_id}' is in status '{latest.status}' and has no pending interrupt."
                ),
            )

        payload = latest.pending_interrupt.get("payload") or {}
        tool_name = payload.get("tool_name")
        arguments = payload.get("arguments") or {}
        token = None
        if tool_name:
            token = approval_store.issue(
                run_id=run_id,
                tool_name=tool_name,
                arguments=arguments,
                reviewer=decision.reviewer,
            )

        resumed = agent_graph.resume(
            run_id=run_id,
            resume_update={
                "hitl_decision": "approve",
                "hitl_reviewer": decision.reviewer,
                "hitl_comment": decision.comment,
                "approval_token": token,
            },
        )
        return resumed.to_dict()

    @app.post("/api/runs/{run_id}/reject")
    def reject_run(run_id: str, req: ReviewDecisionRequest | None = None) -> dict[str, Any]:
        decision = req or ReviewDecisionRequest()
        latest = checkpoint_store.load_latest_by_run(run_id)
        if latest is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        if latest.status != "interrupted":
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Run '{run_id}' is in status '{latest.status}' and has no pending interrupt."
                ),
            )

        resumed = agent_graph.resume(
            run_id=run_id,
            resume_update={
                "hitl_decision": "reject",
                "hitl_reviewer": decision.reviewer,
                "hitl_comment": decision.comment or "Rejected by human reviewer.",
                "approval_token": None,
            },
        )
        return resumed.to_dict()

    @app.get("/api/traces/{run_id}")
    def get_trace(run_id: str) -> dict[str, Any]:
        trace = telemetry.get_trace(run_id)
        if trace is None:
            raise HTTPException(status_code=404, detail=f"Trace for run '{run_id}' not found.")
        return trace

    @app.post("/mcp")
    async def mcp_endpoint(request: Request) -> Response:
        try:
            payload = await request.json()
        except Exception as exc:
            err = MCPServer._error_response(None, -32700, f"Parse error: {exc}")
            return Response(
                content=MCPServer.format_sse_message(err),
                media_type="text/event-stream",
            )

        rpc_resp = mcp_server.handle_request(payload)
        accept = request.headers.get("accept", "")
        if "text/event-stream" in accept:
            return Response(
                content=mcp_server.format_sse_message(rpc_resp),
                media_type="text/event-stream",
            )
        from fastapi.responses import JSONResponse

        return JSONResponse(content=rpc_resp)

    return app


app = create_app()


def main() -> None:
    uvicorn.run("tracegraph.api:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    main()
