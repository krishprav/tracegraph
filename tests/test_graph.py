"""Unit tests for StateGraph cycles, max-step guard, SQLite checkpoints, and HITL resume."""

from __future__ import annotations

from pathlib import Path

from tracegraph.graph.checkpoints import SQLiteCheckpointStore
from tracegraph.graph.runtime import END, InterruptRequest, StateGraph


def test_stategraph_cyclic_workflow_and_checkpoints(tmp_path: Path) -> None:
    db_file = tmp_path / "checkpoints.sqlite3"
    store = SQLiteCheckpointStore(str(db_file))
    graph = StateGraph(checkpoint_store=store, max_steps=10)

    graph.add_node("inc", lambda st: {"count": st.get("count", 0) + 1})
    graph.set_entry_point("inc")
    graph.add_conditional_edges(
        "inc",
        lambda st: "done" if st["count"] >= 3 else "loop",
        {"done": END, "loop": "inc"},
    )

    result = graph.run(thread_id="thread-cyc", initial_state={"count": 0})
    assert result.status == "completed"
    assert result.state["count"] == 3
    assert result.step == 3

    latest = store.load_latest_by_thread("thread-cyc")
    assert latest is not None
    assert latest.run_id == result.run_id
    assert len(store.list_history(result.run_id)) == 4
    store.close()


def test_stategraph_max_steps_budget_guard() -> None:
    graph = StateGraph(max_steps=3)
    graph.add_node("spin", lambda st: {"ticks": st.get("ticks", 0) + 1})
    graph.set_entry_point("spin")
    graph.add_edge("spin", "spin")

    result = graph.run(thread_id="thread-loop", initial_state={"ticks": 0})
    assert result.status == "failed"
    assert result.error is not None
    assert "max_steps_exceeded" in result.error
    assert result.state["ticks"] == 3


def test_stategraph_hitl_interrupt_and_resume() -> None:
    store = SQLiteCheckpointStore(":memory:")
    graph = StateGraph(checkpoint_store=store, max_steps=10)

    def prepare(state: dict) -> dict:
        return {"prepared": True}

    def sensitive_step(state: dict):
        if not state.get("approved"):
            return InterruptRequest(
                reason="Approval needed",
                payload={"action": "write_db"},
            )
        return {"written": True}

    graph.add_node("prepare", prepare)
    graph.add_node("sensitive", sensitive_step)
    graph.set_entry_point("prepare")
    graph.add_edge("prepare", "sensitive")
    graph.add_edge("sensitive", END)

    paused = graph.run(thread_id="t-hitl", initial_state={})
    assert paused.status == "interrupted"
    assert paused.current_node == "sensitive"
    assert paused.pending_interrupt is not None
    assert paused.pending_interrupt["payload"] == {"action": "write_db"}

    resumed = graph.resume(paused.run_id, resume_update={"approved": True})
    assert resumed.status == "completed"
    assert resumed.state["prepared"] is True
    assert resumed.state["written"] is True
    store.close()
