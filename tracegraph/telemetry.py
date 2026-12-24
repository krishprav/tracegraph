"""Structured OpenTelemetry-compatible span tracing and Prometheus metrics."""

from __future__ import annotations

import threading
import time
import uuid
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any


def _new_hex_id(length: int) -> str:
    return uuid.uuid4().hex[:length]


@dataclass
class Span:
    """OpenTelemetry-compatible span record."""

    trace_id: str
    span_id: str
    parent_span_id: str | None
    run_id: str
    name: str
    start_time_ns: int
    end_time_ns: int = 0
    duration_ms: float = 0.0
    status: str = "OK"
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_otel_dict(self) -> dict[str, Any]:
        return {
            "traceId": self.trace_id,
            "spanId": self.span_id,
            "parentSpanId": self.parent_span_id,
            "runId": self.run_id,
            "name": self.name,
            "startTimeUnixNano": self.start_time_ns,
            "endTimeUnixNano": self.end_time_ns,
            "durationMs": round(self.duration_ms, 3),
            "status": {"code": self.status},
            "attributes": dict(self.attributes),
        }


class TelemetryRecorder:
    """Thread-safe in-memory span recorder and Prometheus metric exporter."""

    # Approximate blended token pricing (USD per 1M tokens) for cost estimation.
    PROMPT_COST_PER_MILLION: float = 0.15
    COMPLETION_COST_PER_MILLION: float = 0.60

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._spans_by_run: dict[str, list[Span]] = defaultdict(list)
        self._trace_id_by_run: dict[str, str] = {}
        self._counters: dict[str, float] = defaultdict(float)
        self._latency_sum_ms: dict[str, float] = defaultdict(float)
        self._latency_count: dict[str, int] = defaultdict(int)
        self._grounding_rates: list[float] = []

    def estimate_cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        prompt_cost = (prompt_tokens / 1_000_000.0) * self.PROMPT_COST_PER_MILLION
        completion_cost = (completion_tokens / 1_000_000.0) * self.COMPLETION_COST_PER_MILLION
        return round(prompt_cost + completion_cost, 8)

    def get_or_create_trace_id(self, run_id: str) -> str:
        with self._lock:
            if run_id not in self._trace_id_by_run:
                self._trace_id_by_run[run_id] = _new_hex_id(32)
            return self._trace_id_by_run[run_id]

    @contextmanager
    def start_span(
        self,
        run_id: str,
        name: str,
        parent_span_id: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[Span]:
        trace_id = self.get_or_create_trace_id(run_id)
        span = Span(
            trace_id=trace_id,
            span_id=_new_hex_id(16),
            parent_span_id=parent_span_id,
            run_id=run_id,
            name=name,
            start_time_ns=time.time_ns(),
            attributes=dict(attributes or {}),
        )
        t0 = time.perf_counter()
        try:
            yield span
        except Exception as exc:
            span.status = "ERROR"
            span.attributes["error.type"] = type(exc).__name__
            span.attributes["error.message"] = str(exc)
            raise
        finally:
            span.end_time_ns = time.time_ns()
            span.duration_ms = (time.perf_counter() - t0) * 1000.0
            self.record_span(span)

    def record_span(self, span: Span) -> None:
        with self._lock:
            self._spans_by_run[span.run_id].append(span)
            self._latency_sum_ms[span.name] += span.duration_ms
            self._latency_count[span.name] += 1
            self._counters[f"spans_total:{span.name}:{span.status}"] += 1

            prompt_tokens = int(span.attributes.get("llm.prompt_tokens", 0) or 0)
            completion_tokens = int(span.attributes.get("llm.completion_tokens", 0) or 0)
            if prompt_tokens or completion_tokens:
                cost = self.estimate_cost_usd(prompt_tokens, completion_tokens)
                span.attributes.setdefault("llm.estimated_cost_usd", cost)
                self._counters["tokens_prompt_total"] += prompt_tokens
                self._counters["tokens_completion_total"] += completion_tokens
                self._counters["estimated_cost_usd_total"] += cost

            if "rag.citation_grounding_rate" in span.attributes:
                rate = float(span.attributes["rag.citation_grounding_rate"])
                self._grounding_rates.append(rate)

            if span.attributes.get("security.injection_blocked"):
                self._counters["injection_blocks_total"] += 1

            if span.attributes.get("hitl.interrupted"):
                self._counters["hitl_interrupts_total"] += 1

    def increment(self, metric_name: str, value: float = 1.0) -> None:
        with self._lock:
            self._counters[metric_name] += value

    def get_trace(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            spans = list(self._spans_by_run.get(run_id, []))
            if not spans:
                return None
            trace_id = self._trace_id_by_run.get(run_id, spans[0].trace_id)

        total_duration_ms = round(sum(s.duration_ms for s in spans), 3)
        prompt_tokens = sum(int(s.attributes.get("llm.prompt_tokens", 0) or 0) for s in spans)
        completion_tokens = sum(
            int(s.attributes.get("llm.completion_tokens", 0) or 0) for s in spans
        )
        total_cost = round(
            sum(float(s.attributes.get("llm.estimated_cost_usd", 0.0) or 0.0) for s in spans),
            8,
        )
        grounding_values = [
            float(s.attributes["rag.citation_grounding_rate"])
            for s in spans
            if "rag.citation_grounding_rate" in s.attributes
        ]
        grounding_rate = (
            round(sum(grounding_values) / len(grounding_values), 4) if grounding_values else None
        )

        return {
            "runId": run_id,
            "traceId": trace_id,
            "spanCount": len(spans),
            "summary": {
                "totalDurationMs": total_duration_ms,
                "promptTokens": prompt_tokens,
                "completionTokens": completion_tokens,
                "estimatedCostUsd": total_cost,
                "citationGroundingRate": grounding_rate,
            },
            "spans": [s.to_otel_dict() for s in spans],
        }

    def render_prometheus_metrics(self) -> str:
        lines: list[str] = [
            "# HELP tracegraph_spans_total Total spans recorded by operation and status.",
            "# TYPE tracegraph_spans_total counter",
        ]
        with self._lock:
            counters = dict(self._counters)
            latency_sum = dict(self._latency_sum_ms)
            latency_count = dict(self._latency_count)
            grounding_rates = list(self._grounding_rates)

        for key, val in sorted(counters.items()):
            if key.startswith("spans_total:"):
                _, op_name, status = key.split(":", 2)
                lines.append(
                    f'tracegraph_spans_total{{operation="{op_name}",status="{status}"}} {val}'
                )

        lines.extend(
            [
                "# HELP tracegraph_operation_latency_ms_sum Total latency in ms by operation.",
                "# TYPE tracegraph_operation_latency_ms_sum counter",
            ]
        )
        for op_name, total_ms in sorted(latency_sum.items()):
            lines.append(
                f'tracegraph_operation_latency_ms_sum{{operation="{op_name}"}} {total_ms:.3f}'
            )

        lines.extend(
            [
                "# HELP tracegraph_operation_latency_ms_count Span count by operation.",
                "# TYPE tracegraph_operation_latency_ms_count counter",
            ]
        )
        for op_name, count in sorted(latency_count.items()):
            lines.append(f'tracegraph_operation_latency_ms_count{{operation="{op_name}"}} {count}')

        prompt_tokens = counters.get("tokens_prompt_total", 0.0)
        completion_tokens = counters.get("tokens_completion_total", 0.0)
        total_cost = counters.get("estimated_cost_usd_total", 0.0)
        injection_blocks = counters.get("injection_blocks_total", 0.0)
        hitl_interrupts = counters.get("hitl_interrupts_total", 0.0)
        avg_grounding = (
            sum(grounding_rates) / len(grounding_rates) if grounding_rates else 1.0
        )

        lines.extend(
            [
                "# HELP tracegraph_tokens_total Total tokens processed.",
                "# TYPE tracegraph_tokens_total counter",
                f'tracegraph_tokens_total{{kind="prompt"}} {prompt_tokens}',
                f'tracegraph_tokens_total{{kind="completion"}} {completion_tokens}',
                "# HELP tracegraph_estimated_cost_usd_total Estimated LLM cost in USD.",
                "# TYPE tracegraph_estimated_cost_usd_total counter",
                f"tracegraph_estimated_cost_usd_total {total_cost:.8f}",
                "# HELP tracegraph_injection_blocks_total Prompt injection attempts blocked.",
                "# TYPE tracegraph_injection_blocks_total counter",
                f"tracegraph_injection_blocks_total {injection_blocks}",
                "# HELP tracegraph_hitl_interrupts_total HITL interrupts triggered.",
                "# TYPE tracegraph_hitl_interrupts_total counter",
                f"tracegraph_hitl_interrupts_total {hitl_interrupts}",
                "# HELP tracegraph_citation_grounding_rate Average citation grounding ratio.",
                "# TYPE tracegraph_citation_grounding_rate gauge",
                f"tracegraph_citation_grounding_rate {avg_grounding:.4f}",
            ]
        )
        return "\n".join(lines) + "\n"
