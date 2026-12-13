"""Unit tests for `_overflow_clip` tail-ToolMessage clipping."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from deepagents.backends.protocol import BackendProtocol, WriteResult
from deepagents.middleware._overflow_clip import _aclip_overflow_tail, _clip_overflow_tail


class _RecordingBackend(BackendProtocol):
    """Minimal in-memory backend recording writes."""

    def __init__(self, initial_files: dict[str, str] | None = None) -> None:
        self.files: dict[str, str] = dict(initial_files or {})
        self.write_calls: list[str] = []

    def write(self, file_path: str, content: str) -> WriteResult:
        self.write_calls.append(file_path)
        self.files[file_path] = content
        return WriteResult(path=file_path)

    async def awrite(self, file_path: str, content: str) -> WriteResult:
        return self.write(file_path, content)


def _already_evicted_stub(tool_call_id: str, prefix: str = "/large_tool_results") -> str:
    return (
        f"Tool result too large, the result of this tool call {tool_call_id} was saved in the filesystem at this path: "
        f"{prefix}/{tool_call_id}\n\nYou can read the result from the filesystem by using the read_file tool."
    )


def test_clip_overflow_tail_skips_already_evicted_tool_message() -> None:
    """Already-evicted ToolMessages must not overwrite their saved /large_tool_results/ file."""
    original_content = "FULL ORIGINAL RESULT " * 500
    backend = _RecordingBackend({"/large_tool_results/tc_1": original_content})
    msgs: list[Any] = [
        HumanMessage(content="hi"),
        AIMessage(content="", tool_calls=[{"id": "tc_1", "name": "grep", "args": {}}]),
        ToolMessage(content=_already_evicted_stub("tc_1"), tool_call_id="tc_1", name="grep", id="tm_1"),
    ]

    updated, replacements = _clip_overflow_tail(
        msgs,
        backend,
        keep=("tokens", 1),
        max_input_tokens=100,
        token_counter=lambda _m: 1000,
        large_tool_results_prefix="/large_tool_results",
    )

    assert replacements == []
    assert updated == msgs
    assert backend.write_calls == []
    assert backend.files["/large_tool_results/tc_1"] == original_content


async def test_aclip_overflow_tail_skips_already_evicted_tool_message() -> None:
    """Async overflow clipping must not overwrite already-evicted /large_tool_results/ files."""
    original_content = "FULL ORIGINAL RESULT " * 500
    backend = _RecordingBackend({"/large_tool_results/tc_1": original_content})
    msgs: list[Any] = [
        HumanMessage(content="hi"),
        AIMessage(content="", tool_calls=[{"id": "tc_1", "name": "grep", "args": {}}]),
        ToolMessage(content=_already_evicted_stub("tc_1"), tool_call_id="tc_1", name="grep", id="tm_1"),
    ]

    updated, replacements = await _aclip_overflow_tail(
        msgs,
        backend,
        keep=("tokens", 1),
        max_input_tokens=100,
        token_counter=lambda _m: 1000,
        large_tool_results_prefix="/large_tool_results",
    )

    assert replacements == []
    assert updated == msgs
    assert backend.write_calls == []
    assert backend.files["/large_tool_results/tc_1"] == original_content


def test_clip_overflow_tail_still_offloads_non_evicted_message() -> None:
    """Non-evicted ToolMessages are still offloaded on overflow."""
    backend = _RecordingBackend()
    msgs: list[Any] = [
        HumanMessage(content="hi"),
        AIMessage(content="", tool_calls=[{"id": "tc_2", "name": "grep", "args": {}}]),
        ToolMessage(content="large output " * 200, tool_call_id="tc_2", name="grep", id="tm_2"),
    ]

    _updated, replacements = _clip_overflow_tail(
        msgs,
        backend,
        keep=("tokens", 1),
        max_input_tokens=100,
        token_counter=lambda _m: 1000,
        large_tool_results_prefix="/large_tool_results",
    )

    assert len(replacements) == 1
    assert backend.write_calls == ["/large_tool_results/tc_2"]
    assert backend.files["/large_tool_results/tc_2"] == "large output " * 200
