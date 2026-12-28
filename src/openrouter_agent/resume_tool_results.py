"""Deliver results for pending async tool tasks. Mirrors upstream `inner-loop/resume-tool-results.ts`."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

from typing_extensions import Literal, TypeAlias

from ._utils import json_dumps, maybe_await, validate_schema
from .call_model import call_model
from .conversation_state import append_to_messages, update_state
from .tool_executor import compute_tool_fingerprint, find_tool_by_name
from .tool_task import TASK_RESULT_BOUNDARY
from .tool_types import PendingAsyncTool, Tool, get_tool_function, is_client_tool, is_unified_tool

#: `{"task_id" or "call_id": str}` plus either `"output"` or `"error"`. Errors may set
#: `"status"` to "failed" (default), "cancelled", or "expired".
ResumeToolResultEntry: TypeAlias = Mapping[str, Any]
#: A `call_model` request without `state`, `input`, or approval decisions.
ResumeRunConfig: TypeAlias = Mapping[str, Any]
#: The model-facing `tool_task_result` payload (camelCase keys).
ToolTaskResultEnvelope: TypeAlias = Dict[str, Any]


class ToolTaskAlreadySettledError(Exception):
    """Raised when a task was already settled: guards against double resolution and
    replayed webhooks. Opt out with `if_settled="ignore"`."""

    def __init__(self, task_id: str, call_id: str) -> None:
        super().__init__(f'Tool task "{task_id}" (call {call_id}) has already been settled')
        self.name = "ToolTaskAlreadySettledError"
        self.task_id = task_id
        self.call_id = call_id


def build_task_result_envelope(
    *, tool: str, task_id: str, call_id: str, status: str, result: Any = None, error: Optional[str] = None
) -> ToolTaskResultEnvelope:
    envelope: ToolTaskResultEnvelope = {
        "type": "tool_task_result",
        "tool": tool,
        "taskId": task_id,
        "callId": call_id,
        "status": status,
    }
    if status == "completed":
        envelope["result"] = result
    if error is not None:
        envelope["error"] = error
    return envelope


def build_task_result_message(*envelopes: ToolTaskResultEnvelope) -> Dict[str, Any]:
    """The user-role message carrying results. Never a second `function_call_output`: the
    placeholder already paired the call, and providers reject duplicates."""
    body = "\n".join(json_dumps(envelope) for envelope in envelopes)
    return {"role": "user", "content": f"{TASK_RESULT_BOUNDARY}\n{body}"}


def _resolve_pending_task(
    entry: ResumeToolResultEntry, pending: Sequence[PendingAsyncTool], settled_ids: Set[str], if_settled: str
) -> Optional[PendingAsyncTool]:
    task_id, call_id = entry.get("task_id"), entry.get("call_id")
    label = task_id if task_id is not None else call_id
    task = next(
        (t for t in pending if (t.task_id == task_id if task_id is not None else t.call_id == call_id)),
        None,
    )
    if task is None:
        # States saved without the entry still list the call id.
        if call_id is None or call_id not in settled_ids:
            raise ValueError(f'resume_tool_results: no pending async tool task found for "{label}"')
        if if_settled == "ignore":
            return None
        raise ToolTaskAlreadySettledError(str(label), call_id)
    # Settled tasks stay in the list with a terminal status, so a replay lands here.
    if task.call_id in settled_ids or task.status != "working":
        if if_settled == "ignore":
            return None
        raise ToolTaskAlreadySettledError(task.task_id, task.call_id)
    return task


async def _assert_fingerprint(task: PendingAsyncTool, tool: Tool, reason: str) -> None:
    if task.tool_fingerprint is not None and await compute_tool_fingerprint(tool) != task.tool_fingerprint:
        raise ValueError(
            f'resume_tool_results: task "{task.task_id}" belongs to a different "{task.name}" tool definition '
            f"(schema mismatch) — {reason}."
        )


async def _assert_ownership(
    task: PendingAsyncTool,
    expect_tool: Optional[Tool],
    expect_tool_name: Optional[str],
    tools: Optional[Sequence[Tool]],
) -> None:
    expected = expect_tool_name
    if expect_tool is not None and is_client_tool(expect_tool):
        expected = get_tool_function(expect_tool).get("name")
    if expected is not None and task.name != expected:
        raise ValueError(
            f'resume_tool_results: task "{task.task_id}" belongs to tool "{task.name}", not "{expected}" — use the '
            "owning tool's completion methods (or the untyped resume_tool_results entry point)."
        )
    bound = expect_tool
    if bound is None and expected is not None:
        bound = find_tool_by_name(tools or [], expected)
    if bound is not None:
        await _assert_fingerprint(task, bound, "use the owning tool's completion methods")


async def _validate_output(output: Any, task: PendingAsyncTool, tools: Optional[Sequence[Tool]]) -> Any:
    if tools is None:
        return output
    tool = find_tool_by_name(tools, task.name)
    if tool is None:
        # Passing `tools` asks for validation; do not silently skip it.
        raise ValueError(
            f'resume_tool_results: task "{task.task_id}" belongs to tool "{task.name}", which is not in the supplied '
            "tools list — its output cannot be validated. Include the tool, or omit `tools` to skip validation "
            "explicitly."
        )
    await _assert_fingerprint(task, tool, "its output cannot be validated against a substitute tool")
    return validate_schema(get_tool_function(tool).get("output_schema"), output) if is_unified_tool(tool) else output


async def resume_tool_results(
    client: Any,
    *,
    state: Any,
    results: Sequence[ResumeToolResultEntry],
    tools: Optional[Sequence[Tool]] = None,
    if_settled: Literal["throw", "ignore"] | str = "throw",
    run: Optional[ResumeRunConfig] = None,
    expect_tool_name: Optional[str] = None,
    expect_tool: Optional[Tool] = None,
    options: Optional[Mapping[str, Any]] = None,
) -> Any:
    """Record results for pending async tasks, typically from another process.

    Prefer the deferred tool's own `resolve` / `fail` / `cancel`, which always carry its
    schema. Every entry is checked before anything is saved. With `run`, the conversation
    continues at once and its `ModelResult` is returned; otherwise None is returned and
    the results ride along on the next `call_model` with this state. When every entry was
    skipped by `if_settled="ignore"`, nothing runs.

    - Security: authenticate the caller first, and pass `tools`. Without it, outputs are
      appended unvalidated.
    - Concurrency: this is a read-modify-write on `state`. Serialize calls per
      conversation, or settle several tasks in one call.
    - Hooks: PostToolUse and PostToolUseFailure do not fire here.
    """
    current = await maybe_await(state.load())
    if current is None:
        raise ValueError("resume_tool_results: no conversation state found for the given state accessor")

    pending: List[PendingAsyncTool] = list(current.pending_async_tools or [])
    settled_ids = set(current.settled_async_call_ids or [])
    messages: List[Dict[str, Any]] = []
    settled_now: Dict[str, str] = {}

    for entry in results:
        task = _resolve_pending_task(entry, pending, settled_ids, if_settled)
        if task is None:
            continue
        await _assert_ownership(task, expect_tool, expect_tool_name, tools)
        if "output" in entry and entry.get("error") is None:
            status, error = "completed", None
            result = await _validate_output(entry["output"], task, tools)
        else:
            status, error, result = entry.get("status") or "failed", entry.get("error") or "Task failed", None
        messages.append(
            build_task_result_message(
                build_task_result_envelope(
                    tool=task.name,
                    task_id=task.task_id,
                    call_id=task.call_id,
                    status=status,
                    result=result,
                    error=error,
                )
            )
        )
        settled_now[task.call_id] = status if status in ("completed", "cancelled") else "failed"
        settled_ids.add(task.call_id)

    if not messages:
        return None

    next_pending = [replace(t, status=settled_now[t.call_id]) if t.call_id in settled_now else t for t in pending]
    updates: Dict[str, Any] = {
        "messages": append_to_messages(current.messages, messages),
        "settled_async_call_ids": [*(current.settled_async_call_ids or []), *settled_now],
        "pending_async_tools": next_pending,
    }
    # Only advance a status this delivery owns: an approval, HITL, or client-tool pause must
    # survive it, and a finished conversation is reopened only when asked to run.
    if current.status in ("awaiting_async_tools", "in_progress") or (current.status == "complete" and run is not None):
        # Orphaned tasks never settle, so they do not keep the conversation waiting.
        still_working = any(t.status == "working" and not t.orphaned for t in next_pending)
        updates["status"] = "awaiting_async_tools" if still_working else "in_progress"
    await maybe_await(state.save(update_state(current, updates)))

    if run is None:
        return None
    return call_model(
        client,
        {**run, "input": [], "tools": run.get("tools") or tools, "state": state},
        options,
    )
