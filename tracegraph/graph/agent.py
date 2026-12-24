"""Concrete production RAG + MCP + HITL agent workflow built on StateGraph."""

from __future__ import annotations

import uuid
from typing import Any

from tracegraph.graph.checkpoints import CheckpointStore
from tracegraph.graph.runtime import END, InterruptRequest, StateGraph
from tracegraph.mcp.security import PromptInjectionScanner, ToolAccessLevel, ToolDefinition
from tracegraph.mcp.server import MCPServer
from tracegraph.rag.engine import HybridRAGEngine
from tracegraph.telemetry import TelemetryRecorder


def register_default_tools(
    mcp_server: MCPServer,
    rag_engine: HybridRAGEngine,
    ticket_store: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Register read-only and write MCP tools used by the agent workflow."""
    tickets = ticket_store if ticket_store is not None else []

    def _search_kb(args: dict[str, Any]) -> dict[str, Any]:
        top_k = int(args.get("top_k", 3))
        result = rag_engine.query(args["query"], top_k=top_k)
        return {
            "answer": result.answer,
            "citations": result.citations,
            "hit_count": len(result.retrieved),
        }

    def _service_status(args: dict[str, Any]) -> dict[str, Any]:
        service = args["service"]
        return {
            "service": service,
            "status": "healthy",
            "slo_burn_rate": 0.4,
            "region": "us-east-1",
        }

    def _create_ticket(args: dict[str, Any]) -> dict[str, Any]:
        ticket_id = f"INC-{uuid.uuid4().hex[:6].upper()}"
        record = {
            "ticket_id": ticket_id,
            "title": args["title"],
            "severity": args["severity"],
            "summary": args["summary"],
            "status": "open",
        }
        tickets.append(record)
        return record

    def _update_runbook(args: dict[str, Any]) -> dict[str, Any]:
        doc_id = args["doc_id"]
        chunks = rag_engine.ingest_document(
            doc_id=doc_id,
            text=args["content"],
            metadata={"source": "mcp:update_runbook"},
        )
        return {"doc_id": doc_id, "chunks_indexed": len(chunks)}

    mcp_server.register_tool(
        ToolDefinition(
            name="search_knowledge_base",
            description="Run hybrid BM25 + dense vector search over indexed documents.",
            access_level=ToolAccessLevel.READ_ONLY,
            input_schema={
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": {"type": "string", "minLength": 1, "maxLength": 500},
                    "top_k": {"type": "integer"},
                },
                "additionalProperties": False,
            },
            handler=_search_kb,
        )
    )

    mcp_server.register_tool(
        ToolDefinition(
            name="get_service_status",
            description="Check current operational health and SLO burn rate for a service.",
            access_level=ToolAccessLevel.READ_ONLY,
            input_schema={
                "type": "object",
                "required": ["service"],
                "properties": {
                    "service": {"type": "string", "minLength": 1, "maxLength": 100},
                },
                "additionalProperties": False,
            },
            handler=_service_status,
        )
    )

    mcp_server.register_tool(
        ToolDefinition(
            name="create_incident_ticket",
            description="Create a production incident ticket. Requires HITL approval.",
            access_level=ToolAccessLevel.WRITE,
            input_schema={
                "type": "object",
                "required": ["title", "severity", "summary"],
                "properties": {
                    "title": {"type": "string", "minLength": 3, "maxLength": 200},
                    "severity": {"type": "string", "enum": ["sev1", "sev2", "sev3"]},
                    "summary": {"type": "string", "minLength": 5, "maxLength": 2000},
                },
                "additionalProperties": False,
            },
            handler=_create_ticket,
        )
    )

    mcp_server.register_tool(
        ToolDefinition(
            name="update_runbook",
            description="Overwrite an indexed operational runbook. Requires HITL approval.",
            access_level=ToolAccessLevel.WRITE,
            input_schema={
                "type": "object",
                "required": ["doc_id", "content"],
                "properties": {
                    "doc_id": {"type": "string", "minLength": 1, "maxLength": 120},
                    "content": {"type": "string", "minLength": 10, "maxLength": 10000},
                },
                "additionalProperties": False,
            },
            handler=_update_runbook,
        )
    )

    return tickets


def build_rag_agent_graph(
    rag_engine: HybridRAGEngine,
    mcp_server: MCPServer,
    checkpoint_store: CheckpointStore | None = None,
    telemetry: TelemetryRecorder | None = None,
    scanner: PromptInjectionScanner | None = None,
    max_steps: int = 12,
) -> StateGraph:
    """Build the stateful RAG + MCP + HITL workflow graph."""
    guard = scanner or mcp_server.policy.scanner

    def scan_input(state: dict[str, Any]) -> dict[str, Any]:
        query = str(state.get("query", ""))
        scan = guard.scan_text(query)
        if not scan.is_safe:
            if telemetry and state.get("run_id"):
                with telemetry.start_span(
                    run_id=state["run_id"],
                    name="security.input_scan",
                    attributes={
                        "security.injection_blocked": True,
                        "security.risk_score": scan.risk_score,
                        "security.rules": ",".join(scan.matched_rules),
                    },
                ):
                    pass
            return {
                "blocked": True,
                "block_reason": f"Prompt injection detected: {', '.join(scan.matched_rules)}",
                "answer": "Request blocked by prompt-injection guardrail.",
                "citations": [],
                "citation_grounding_rate": 1.0,
            }
        return {"blocked": False, "block_reason": None}

    def retrieve(state: dict[str, Any]) -> dict[str, Any]:
        query = str(state.get("query", ""))
        top_k = int(state.get("top_k", 5))
        run_id = state.get("run_id")
        rag_answer = rag_engine.query(query=query, top_k=top_k, run_id=run_id)
        return {
            "rag_answer": rag_answer.answer,
            "citations": rag_answer.citations,
            "citation_grounding_rate": rag_answer.citation_grounding_rate,
            "quarantined_chunks": rag_answer.quarantined_chunks,
            "retrieved_count": len(rag_answer.retrieved),
        }

    def plan_action(state: dict[str, Any]) -> dict[str, Any]:
        # Support explicit tool requests in state or infer from query intent.
        requested_tool = state.get("requested_tool")
        requested_args = state.get("requested_tool_args") or {}
        if requested_tool:
            return {
                "planned_tool": requested_tool,
                "planned_tool_args": dict(requested_args),
            }

        query_lower = str(state.get("query", "")).lower()
        if any(kw in query_lower for kw in ("create incident", "open ticket", "file incident")):
            return {
                "planned_tool": "create_incident_ticket",
                "planned_tool_args": {
                    "title": f"Incident: {state.get('query', '')[:80]}",
                    "severity": "sev2",
                    "summary": state.get("rag_answer") or str(state.get("query", "")),
                },
            }
        if "service status" in query_lower or "health of" in query_lower:
            return {
                "planned_tool": "get_service_status",
                "planned_tool_args": {"service": state.get("service", "retrieval-api")},
            }
        return {"planned_tool": None, "planned_tool_args": {}}

    def execute_tool(state: dict[str, Any]) -> dict[str, Any] | InterruptRequest:
        tool_name = state.get("planned_tool")
        arguments = dict(state.get("planned_tool_args") or {})
        run_id = state.get("run_id")

        if not tool_name:
            return {"tool_result": None}

        hitl_decision = state.get("hitl_decision")
        if hitl_decision == "reject":
            return {
                "tool_result": {
                    "status": "rejected",
                    "tool": tool_name,
                    "comment": state.get("hitl_comment", "Rejected by human reviewer."),
                }
            }

        tool_def = mcp_server.get_tool(tool_name)
        approval_token = state.get("approval_token")

        if (
            tool_def is not None
            and tool_def.access_level == ToolAccessLevel.WRITE
            and not approval_token
        ):
            return InterruptRequest(
                reason=f"Write tool '{tool_name}' requires Human-in-the-Loop approval.",
                payload={
                    "tool_name": tool_name,
                    "arguments": arguments,
                    "access_level": tool_def.access_level.value,
                },
            )

        rpc_req = {
            "jsonrpc": "2.0",
            "id": f"call-{run_id}",
            "method": "tools/call",
            "params": {
                "name": tool_name,
                "arguments": arguments,
                "approval_token": approval_token,
                "run_id": run_id,
            },
        }
        rpc_resp = mcp_server.handle_request(rpc_req)
        if "error" in rpc_resp:
            return {
                "tool_result": {"status": "error", "error": rpc_resp["error"]},
                "approval_token": None,
            }
        return {
            "tool_result": {
                "status": "ok",
                "output": rpc_resp["result"].get("structuredContent"),
            },
            "approval_token": None,
        }

    def synthesize(state: dict[str, Any]) -> dict[str, Any]:
        base_answer = state.get("rag_answer") or "No context retrieved."
        tool_result = state.get("tool_result")
        if not tool_result:
            return {"answer": base_answer}

        status = tool_result.get("status")
        if status == "rejected":
            suffix = f" Action '{tool_result.get('tool')}' was rejected during HITL review."
        elif status == "error":
            err_msg = tool_result.get("error", {}).get("message", "unknown error")
            suffix = f" Tool execution failed: {err_msg}"
        else:
            suffix = f" Tool result: {tool_result.get('output')}"
        return {"answer": f"{base_answer}{suffix}"}

    graph = StateGraph(
        checkpoint_store=checkpoint_store,
        telemetry=telemetry,
        max_steps=max_steps,
    )
    graph.add_node("scan_input", scan_input)
    graph.add_node("retrieve", retrieve)
    graph.add_node("plan_action", plan_action)
    graph.add_node("execute_tool", execute_tool)
    graph.add_node("synthesize", synthesize)

    graph.set_entry_point("scan_input")
    graph.add_conditional_edges(
        "scan_input",
        lambda st: "blocked" if st.get("blocked") else "continue",
        {"blocked": END, "continue": "retrieve"},
    )
    graph.add_edge("retrieve", "plan_action")
    graph.add_conditional_edges(
        "plan_action",
        lambda st: "tool" if st.get("planned_tool") else "answer",
        {"tool": "execute_tool", "answer": "synthesize"},
    )
    graph.add_edge("execute_tool", "synthesize")
    graph.add_edge("synthesize", END)
    return graph
