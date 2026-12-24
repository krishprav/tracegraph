"""Cyclic/DAG StateGraph workflow runner with max-step budget guard and HITL interrupts."""

from __future__ import annotations

import copy
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from tracegraph.graph.checkpoints import Checkpoint, CheckpointStore, SQLiteCheckpointStore
from tracegraph.telemetry import TelemetryRecorder

END = "__END__"


@dataclass
class InterruptRequest:
    """Returned by a node when Human-in-the-Loop approval is required before proceeding."""

    reason: str
    payload: dict[str, Any]
    state_update: dict[str, Any] | None = None


NodeFn = Callable[[dict[str, Any]], dict[str, Any] | InterruptRequest]
RouterFn = Callable[[dict[str, Any]], str]


@dataclass
class RunResult:
    """Outcome of starting or resuming a StateGraph run."""

    run_id: str
    thread_id: str
    status: str
    step: int
    current_node: str
    state: dict[str, Any]
    pending_interrupt: dict[str, Any] | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "thread_id": self.thread_id,
            "status": self.status,
            "step": self.step,
            "current_node": self.current_node,
            "state": self.state,
            "pending_interrupt": self.pending_interrupt,
            "error": self.error,
        }


class StateGraph:
    """Stateful workflow engine supporting cycles, conditional edges, checkpoints, and HITL."""

    def __init__(
        self,
        checkpoint_store: CheckpointStore | None = None,
        telemetry: TelemetryRecorder | None = None,
        max_steps: int = 12,
    ) -> None:
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        self.checkpoint_store: CheckpointStore = checkpoint_store or SQLiteCheckpointStore(
            ":memory:"
        )
        self.telemetry = telemetry
        self.max_steps = max_steps

        self._nodes: dict[str, NodeFn] = {}
        self._interrupt_before: set[str] = set()
        self._edges: dict[str, str] = {}
        self._conditional_edges: dict[str, tuple[RouterFn, dict[str, str]]] = {}
        self._entry_point: str | None = None

    def add_node(
        self,
        name: str,
        fn: NodeFn,
        interrupt_before: bool = False,
    ) -> StateGraph:
        if name == END:
            raise ValueError("Cannot register reserved node name END")
        self._nodes[name] = fn
        if interrupt_before:
            self._interrupt_before.add(name)
        return self

    def set_entry_point(self, name: str) -> StateGraph:
        if name not in self._nodes:
            raise ValueError(f"Unknown entry point node: {name}")
        self._entry_point = name
        return self

    def add_edge(self, src: str, dst: str) -> StateGraph:
        if src not in self._nodes:
            raise ValueError(f"Unknown source node: {src}")
        if dst != END and dst not in self._nodes:
            raise ValueError(f"Unknown destination node: {dst}")
        self._edges[src] = dst
        return self

    def add_conditional_edges(
        self,
        src: str,
        router: RouterFn,
        mapping: dict[str, str],
    ) -> StateGraph:
        if src not in self._nodes:
            raise ValueError(f"Unknown source node: {src}")
        for target in mapping.values():
            if target != END and target not in self._nodes:
                raise ValueError(f"Unknown target node in conditional mapping: {target}")
        self._conditional_edges[src] = (router, dict(mapping))
        return self

    def _next_node(self, current: str, state: dict[str, Any]) -> str:
        if current in self._conditional_edges:
            router, mapping = self._conditional_edges[current]
            branch = router(state)
            if branch not in mapping:
                raise RuntimeError(
                    f"Conditional router for '{current}' returned unknown branch '{branch}'"
                )
            return mapping[branch]
        return self._edges.get(current, END)

    def _execute_loop(
        self,
        run_id: str,
        thread_id: str,
        state: dict[str, Any],
        current_node: str,
        step: int,
        skip_first_interrupt_before: bool = False,
    ) -> RunResult:
        while current_node != END:
            if step >= self.max_steps:
                error_msg = f"max_steps_exceeded ({self.max_steps})"
                state["error"] = error_msg
                cp = Checkpoint(
                    run_id=run_id,
                    thread_id=thread_id,
                    step=step,
                    current_node=current_node,
                    status="failed",
                    state=copy.deepcopy(state),
                    pending_interrupt=None,
                )
                self.checkpoint_store.save(cp)
                return RunResult(
                    run_id=run_id,
                    thread_id=thread_id,
                    status="failed",
                    step=step,
                    current_node=current_node,
                    state=state,
                    error=error_msg,
                )

            if current_node in self._interrupt_before and not skip_first_interrupt_before:
                pending = {
                    "node": current_node,
                    "reason": f"HITL approval required before executing node '{current_node}'.",
                    "payload": {},
                }
                cp = Checkpoint(
                    run_id=run_id,
                    thread_id=thread_id,
                    step=step,
                    current_node=current_node,
                    status="interrupted",
                    state=copy.deepcopy(state),
                    pending_interrupt=pending,
                )
                self.checkpoint_store.save(cp)
                if self.telemetry:
                    with self.telemetry.start_span(
                        run_id=run_id,
                        name=f"graph.interrupt.{current_node}",
                        attributes={"hitl.interrupted": True, "graph.node": current_node},
                    ):
                        pass
                return RunResult(
                    run_id=run_id,
                    thread_id=thread_id,
                    status="interrupted",
                    step=step,
                    current_node=current_node,
                    state=state,
                    pending_interrupt=pending,
                )

            skip_first_interrupt_before = False
            node_fn = self._nodes[current_node]

            if self.telemetry:
                with self.telemetry.start_span(
                    run_id=run_id,
                    name=f"graph.node.{current_node}",
                    attributes={"graph.node": current_node, "graph.step": step},
                ) as span:
                    outcome = node_fn(state)
                    if isinstance(outcome, InterruptRequest):
                        span.attributes["hitl.interrupted"] = True
            else:
                outcome = node_fn(state)

            if isinstance(outcome, InterruptRequest):
                if outcome.state_update:
                    state.update(outcome.state_update)
                pending = {
                    "node": current_node,
                    "reason": outcome.reason,
                    "payload": outcome.payload,
                }
                cp = Checkpoint(
                    run_id=run_id,
                    thread_id=thread_id,
                    step=step,
                    current_node=current_node,
                    status="interrupted",
                    state=copy.deepcopy(state),
                    pending_interrupt=pending,
                )
                self.checkpoint_store.save(cp)
                return RunResult(
                    run_id=run_id,
                    thread_id=thread_id,
                    status="interrupted",
                    step=step,
                    current_node=current_node,
                    state=state,
                    pending_interrupt=pending,
                )

            if isinstance(outcome, dict):
                state.update(outcome)

            next_node = self._next_node(current_node, state)
            step += 1
            cp = Checkpoint(
                run_id=run_id,
                thread_id=thread_id,
                step=step,
                current_node=next_node,
                status="completed" if next_node == END else "running",
                state=copy.deepcopy(state),
                pending_interrupt=None,
            )
            self.checkpoint_store.save(cp)
            current_node = next_node

        return RunResult(
            run_id=run_id,
            thread_id=thread_id,
            status="completed",
            step=step,
            current_node=END,
            state=state,
            pending_interrupt=None,
        )

    def run(
        self,
        thread_id: str,
        initial_state: dict[str, Any],
        run_id: str | None = None,
    ) -> RunResult:
        if self._entry_point is None:
            raise RuntimeError("Entry point is not configured on StateGraph.")

        actual_run_id = run_id or f"run_{uuid.uuid4().hex[:12]}"
        state = copy.deepcopy(initial_state)
        state["run_id"] = actual_run_id
        state["thread_id"] = thread_id

        initial_cp = Checkpoint(
            run_id=actual_run_id,
            thread_id=thread_id,
            step=0,
            current_node=self._entry_point,
            status="running",
            state=copy.deepcopy(state),
            pending_interrupt=None,
        )
        self.checkpoint_store.save(initial_cp)

        return self._execute_loop(
            run_id=actual_run_id,
            thread_id=thread_id,
            state=state,
            current_node=self._entry_point,
            step=0,
        )

    def resume(
        self,
        run_id: str,
        resume_update: dict[str, Any] | None = None,
    ) -> RunResult:
        latest = self.checkpoint_store.load_latest_by_run(run_id)
        if latest is None:
            raise KeyError(f"Unknown run_id: {run_id}")
        if latest.status != "interrupted":
            raise ValueError(
                f"Run '{run_id}' is in status '{latest.status}' and cannot be resumed."
            )

        state = copy.deepcopy(latest.state)
        if resume_update:
            state.update(resume_update)

        return self._execute_loop(
            run_id=latest.run_id,
            thread_id=latest.thread_id,
            state=state,
            current_node=latest.current_node,
            step=latest.step,
            skip_first_interrupt_before=True,
        )
