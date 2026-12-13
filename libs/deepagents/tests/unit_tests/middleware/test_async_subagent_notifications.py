"""Unit tests for async subagent notification event details.

Covers `_check_event`, which builds the proactive task-outcome notification the
parent agent sees when a tracked async subagent task reaches a terminal status.
"""

from typing import Any, cast

from langgraph_sdk.schema import Run, Thread

from deepagents.middleware.async_subagents import _WAITING, AsyncTask, _check_event


def _task(**overrides: Any) -> AsyncTask:
    base: dict[str, Any] = {
        "task_id": "task-1",
        "agent_name": "researcher",
        "thread_id": "thread-1",
        "run_id": "run-old",
        "status": "running",
    }
    base.update(overrides)
    return cast("AsyncTask", base)


def _run(**overrides: Any) -> Run:
    base: dict[str, Any] = {"status": "success", "run_id": "run-123"}
    base.update(overrides)
    return cast("Run", base)


def _thread(**overrides: Any) -> Thread:
    base: dict[str, Any] = {"status": "idle", "values": {"messages": []}, "interrupts": {}}
    base.update(overrides)
    return cast("Thread", base)


def test_check_event_error_surfaces_real_server_error() -> None:
    """An errored task's notification carries the server's real error.

    The notification must carry the server's real error, not a generic
    placeholder, so the parent learns *why* the subagent failed.
    """
    event = _check_event(
        _task(),
        _run(status="error", error="connection refused: ECONNREFUSED"),
        _thread(),
        "error",
    )
    assert event is not None
    assert event["status"] == "error"
    assert event["error"] == "connection refused: ECONNREFUSED"


def test_check_event_error_falls_back_gracefully_without_server_error():
    """When the server reports no error detail, a placeholder is used."""
    event = _check_event(
        _task(),
        _run(status="error"),
        _thread(),
        "error",
    )
    assert event is not None
    assert event["error"] == "The async subagent encountered an error."


def test_check_event_success_still_surfaces_real_result():
    """The success path still surfaces the real result."""
    event = _check_event(
        _task(),
        _run(status="success"),
        _thread(),
        "success",
    )
    assert event is not None
    assert event["status"] == "success"
    assert any(block.get("text") == "(completed with no output messages)" for block in event["result"])


def test_check_event_waiting_surfaces_interrupts():
    """A waiting task's notification surfaces pending interrupts."""
    event = _check_event(
        _task(),
        _run(status="success"),
        _thread(status="interrupted", interrupts={"k": [{"id": "i1", "value": "approve?"}]}),
        _WAITING,
    )
    assert event is not None
    assert event["status"] == _WAITING
    assert event["interrupts"] == [{"id": "i1", "value": "approve?"}]


def test_check_event_non_terminal_status_returns_none():
    """Non-terminal statuses produce no notification."""
    assert _check_event(_task(), _run(status="running"), _thread(), "running") is None
