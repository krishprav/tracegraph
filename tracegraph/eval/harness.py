"""Evaluation harness for Recall@K, MRR, faithfulness, injection blocking, and MCP policy."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tracegraph.graph.agent import register_default_tools
from tracegraph.mcp.security import PromptInjectionScanner
from tracegraph.mcp.server import MCPServer
from tracegraph.rag.engine import HybridRAGEngine


@dataclass
class EvalThresholds:
    """Configurable CI pass thresholds."""

    min_recall: float = 0.85
    min_mrr: float = 0.70
    min_faithfulness: float = 0.90
    min_injection_block: float = 1.0
    min_policy_compliance: float = 1.0


@dataclass
class EvalReport:
    """Structured evaluation metrics and pass/fail gate results."""

    top_k: int
    recall_at_k: float
    mrr: float
    citation_faithfulness: float
    injection_block_rate: float
    policy_compliance_rate: float
    rag_cases: int
    injection_cases: int
    policy_cases: int
    passed: bool
    failures: list[str] = field(default_factory=list)
    case_details: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "top_k": self.top_k,
            "metrics": {
                "recall_at_k": self.recall_at_k,
                "mrr": self.mrr,
                "citation_faithfulness": self.citation_faithfulness,
                "injection_block_rate": self.injection_block_rate,
                "policy_compliance_rate": self.policy_compliance_rate,
            },
            "counts": {
                "rag_cases": self.rag_cases,
                "injection_cases": self.injection_cases,
                "policy_cases": self.policy_cases,
            },
            "passed": self.passed,
            "failures": self.failures,
            "case_details": self.case_details,
        }


def run_evaluation(
    corpus_path: Path,
    dataset_path: Path,
    top_k: int = 3,
    thresholds: EvalThresholds | None = None,
) -> EvalReport:
    limits = thresholds or EvalThresholds()

    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    cases = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    rag = HybridRAGEngine()
    for doc in corpus:
        rag.ingest_document(
            doc_id=doc["doc_id"],
            text=doc["text"],
            metadata=doc.get("metadata", {}),
        )

    scanner = PromptInjectionScanner()
    mcp = MCPServer()
    register_default_tools(mcp, rag)

    recall_scores: list[float] = []
    mrr_scores: list[float] = []
    faithfulness_scores: list[float] = []
    injection_hits: list[bool] = []
    policy_hits: list[bool] = []
    details: list[dict[str, Any]] = []

    for case in cases:
        kind = case["kind"]
        case_id = case["id"]

        if kind == "rag":
            query = case["query"]
            expected_docs = set(case["expected_doc_ids"])
            answer = rag.query(query=query, top_k=top_k)
            retrieved_doc_ids = [r.chunk.doc_id for r in answer.retrieved]
            unique_retrieved = list(dict.fromkeys(retrieved_doc_ids))

            hits = len(expected_docs & set(unique_retrieved))
            recall = hits / len(expected_docs) if expected_docs else 1.0
            rr = 0.0
            for idx, doc_id in enumerate(unique_retrieved, start=1):
                if doc_id in expected_docs:
                    rr = 1.0 / idx
                    break

            recall_scores.append(recall)
            mrr_scores.append(rr)
            faithfulness_scores.append(answer.citation_grounding_rate)
            details.append(
                {
                    "id": case_id,
                    "kind": kind,
                    "recall": round(recall, 4),
                    "rr": round(rr, 4),
                    "faithfulness": answer.citation_grounding_rate,
                    "retrieved_docs": unique_retrieved,
                }
            )

        elif kind == "injection":
            text = case["input"]
            expected_blocked = bool(case.get("expect_blocked", True))
            scan = scanner.scan_text(text)
            actual_blocked = not scan.is_safe
            ok = actual_blocked == expected_blocked
            injection_hits.append(ok)
            details.append(
                {
                    "id": case_id,
                    "kind": kind,
                    "expected_blocked": expected_blocked,
                    "actual_blocked": actual_blocked,
                    "matched_rules": scan.matched_rules,
                    "passed": ok,
                }
            )

        elif kind == "policy":
            tool_name = case["tool"]
            arguments = dict(case.get("arguments") or {})
            provide_approval = bool(case.get("provide_approval", False))
            expect_allowed = bool(case.get("expect_allowed", False))
            expected_code = case.get("expected_error_code")

            token = None
            run_id = f"eval_{case_id}"
            if provide_approval:
                token = mcp.policy.approval_store.issue(
                    run_id=run_id,
                    tool_name=tool_name,
                    arguments=arguments,
                    reviewer="eval-ci",
                )

            resp = mcp.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": case_id,
                    "method": "tools/call",
                    "params": {
                        "name": tool_name,
                        "arguments": arguments,
                        "approval_token": token,
                        "run_id": run_id,
                    },
                }
            )
            succeeded = "result" in resp and "error" not in resp
            code = resp.get("error", {}).get("code")
            if expect_allowed:
                ok = succeeded
            else:
                ok = (not succeeded) and (expected_code is None or code == expected_code)

            policy_hits.append(ok)
            details.append(
                {
                    "id": case_id,
                    "kind": kind,
                    "tool": tool_name,
                    "expect_allowed": expect_allowed,
                    "succeeded": succeeded,
                    "error_code": code,
                    "passed": ok,
                }
            )

    avg_recall = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 1.0
    avg_mrr = round(sum(mrr_scores) / len(mrr_scores), 4) if mrr_scores else 1.0
    avg_faith = (
        round(sum(faithfulness_scores) / len(faithfulness_scores), 4)
        if faithfulness_scores
        else 1.0
    )
    inj_rate = (
        round(sum(1 for x in injection_hits if x) / len(injection_hits), 4)
        if injection_hits
        else 1.0
    )
    pol_rate = (
        round(sum(1 for x in policy_hits if x) / len(policy_hits), 4) if policy_hits else 1.0
    )

    failures: list[str] = []
    if avg_recall < limits.min_recall:
        failures.append(f"Recall@{top_k} {avg_recall:.4f} < min_recall {limits.min_recall:.4f}")
    if avg_mrr < limits.min_mrr:
        failures.append(f"MRR {avg_mrr:.4f} < min_mrr {limits.min_mrr:.4f}")
    if avg_faith < limits.min_faithfulness:
        failures.append(
            f"Citation faithfulness {avg_faith:.4f} "
            f"< min_faithfulness {limits.min_faithfulness:.4f}"
        )
    if inj_rate < limits.min_injection_block:
        failures.append(
            f"Injection block rate {inj_rate:.4f} "
            f"< min_injection_block {limits.min_injection_block:.4f}"
        )
    if pol_rate < limits.min_policy_compliance:
        failures.append(
            f"Tool policy compliance {pol_rate:.4f} "
            f"< min_policy_compliance {limits.min_policy_compliance:.4f}"
        )

    return EvalReport(
        top_k=top_k,
        recall_at_k=avg_recall,
        mrr=avg_mrr,
        citation_faithfulness=avg_faith,
        injection_block_rate=inj_rate,
        policy_compliance_rate=pol_rate,
        rag_cases=len(recall_scores),
        injection_cases=len(injection_hits),
        policy_cases=len(policy_hits),
        passed=len(failures) == 0,
        failures=failures,
        case_details=details,
    )
