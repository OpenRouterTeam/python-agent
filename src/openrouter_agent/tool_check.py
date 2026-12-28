"""The single universal `task` tool. Mirrors upstream `tool-check.ts`.

One static wire definition addresses every running task by `taskId`; behavior
stays with the owning tool's `check` config. Input and view keys are camelCase
because the model reads and writes them.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from pydantic import BaseModel, ConfigDict, Field, StrictInt
from typing_extensions import Literal

from .tool_task import js_json, now_ms
from .tool_types import PendingAsyncTool, Tool, ToolType, get_tool_function, is_long_running_tool

#: Reserved name of the task-interaction tool.
TASK_TOOL_NAME = "task"

_DESCRIPTION = (
    "Interact with a long-running task started by another tool: check progress (status, recent logs, or the full "
    "transcript), steer it with a message, fetch its result, or cancel it. Task ids come from pending tool outputs."
)
_ACTIONS = ["check", "steer", "result", "cancel"]
_VIEWS = ["status", "logs", "transcript"]


class TaskToolInput(BaseModel):
    """Arguments of the `task` tool, as the model sends them."""

    model_config = ConfigDict(populate_by_name=True)

    task_id: str = Field(alias="taskId")
    action: Optional[Literal["check", "steer", "result", "cancel"]] = None
    view: Optional[Literal["status", "logs", "transcript"]] = None
    tail: Optional[StrictInt] = Field(default=None, gt=0, le=200)
    message: Optional[str] = None
    reason: Optional[str] = None
    params: Optional[Dict[str, Any]] = None


#: Upstream exports the Zod schema under this name; here the model is the schema.
TaskToolInputSchema = TaskToolInput

# Hand-written so the wire schema matches upstream's (plain optional properties,
# not Pydantic's `anyOf: [..., null]`).
_TASK_TOOL_PARAMETERS: Dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "properties": {
        "taskId": {"type": "string", "description": "Task id from a pending tool output."},
        "action": {
            "type": "string",
            "enum": _ACTIONS,
            "description": (
                "'check' (default): progress views. 'steer': send guidance to the running task. 'result': the final "
                "result if settled, else current status. 'cancel': stop the task."
            ),
        },
        "view": {
            "type": "string",
            "enum": _VIEWS,
            "description": (
                "For action=check: 'status' (default) is a one-line state; 'logs' returns recent progress entries; "
                "'transcript' returns full detail."
            ),
        },
        "tail": {
            "type": "integer",
            "exclusiveMinimum": 0,
            "maximum": 200,
            "description": "For view=logs: how many recent entries. Default 20.",
        },
        "message": {"type": "string", "description": "For action=steer: the guidance to send."},
        "reason": {"type": "string", "description": "For action=cancel: why."},
        "params": {
            "type": "object",
            "propertyNames": {"type": "string"},
            "additionalProperties": {},
            "description": "Extra parameters for the tool's custom check handler, when it declares one.",
        },
    },
    "required": ["taskId"],
    "additionalProperties": False,
}


def build_task_tool_api_definition() -> Dict[str, Any]:
    """The wire definition. Identical no matter how many long-running tools are registered."""
    return {
        "type": "function",
        "name": TASK_TOOL_NAME,
        "description": _DESCRIPTION,
        "strict": None,
        "parameters": _TASK_TOOL_PARAMETERS,
    }


def has_task_tool_name_collision(tools: Sequence[Tool]) -> bool:
    """Whether a user tool already claims the reserved name (possible for hand-built tools)."""
    return any(get_tool_function(candidate).get("name") == TASK_TOOL_NAME for candidate in tools)


def needs_task_tool(tools: Sequence[Tool]) -> bool:
    """Whether to register the task tool: some tool is long-running and the name is free."""
    long_running = any(is_long_running_tool(candidate) for candidate in tools)
    if long_running and has_task_tool_name_collision(tools):
        warnings.warn(
            f'[AsyncTools] a user tool is named "{TASK_TOOL_NAME}" — the built-in task tool is disabled; '
            "models cannot check on long-running tasks.",
            stacklevel=3,
        )
        return False
    return long_running


def build_task_tool_stub() -> Tool:
    """Placeholder tool for engine bookkeeping around task-tool answers. Never executed."""
    return {
        "type": ToolType.Function.value,
        "function": {"name": TASK_TOOL_NAME, "input_schema": TaskToolInput},
    }


def resolve_check_config(check: Any) -> Tuple[Any, Optional[Callable[..., Any]]]:
    """A tool's `check` config as `(schema, execute)`."""
    if not isinstance(check, Mapping):
        return None, None
    return check.get("schema"), check.get("execute")


def _entry_size(data: Any) -> int:
    return len(data) if isinstance(data, str) else len(js_json(data))


def default_check_result(
    *, view: Optional[str], tail: Optional[int], turn_context: Mapping[str, Any], max_transcript_chars: int
) -> Any:
    """The SDK's default status / logs / transcript views."""
    task = turn_context.get("task")
    if task is None:
        return {"error": "unknown_task", "hint": "No task context available for this check call."}
    status_view = task.status_view()
    if view == "transcript":
        return {**status_view, "transcript": task.transcript(max_transcript_chars)}
    if view != "logs":
        return status_view

    # Newest entries win within the same character budget as the transcript view.
    entries: List[Any] = task.tail_logs(tail if tail is not None else 20)
    budget = max_transcript_chars
    first_kept = len(entries)
    for index in range(len(entries) - 1, -1, -1):
        size = _entry_size(entries[index].data)
        if size > budget:
            break
        budget -= size
        first_kept = index
    kept = entries[first_kept:]
    if not kept and entries:
        # Never answer with nothing when progress exists.
        newest = entries[-1]
        body = newest.data if isinstance(newest.data, str) else js_json(newest.data)
        kept = [replace(newest, data=f"{body[: max(0, max_transcript_chars - 12)]}…[truncated]")]
    result = {**status_view, "logs": [asdict(entry) for entry in kept]}
    if len(kept) < len(entries):
        result["note"] = (
            f"Truncated to the {len(kept)} most recent entries (character budget); "
            "use view: 'transcript' or a smaller tail for more."
        )
    return result


def persisted_task_check_result(*, view: Optional[str], pending: PendingAsyncTool) -> Dict[str, Any]:
    """Answer a check from persisted state, when the task is not live in this process."""
    base: Dict[str, Any] = {
        "taskId": pending.task_id,
        "toolName": pending.name,
        "mode": pending.mode,
        "status": pending.status,
        "startedAt": pending.started_at,
        "elapsedMs": now_ms() - pending.started_at,
    }
    if pending.last_log is not None:
        base["lastLog"] = pending.last_log["text"]
    if pending.poll_after_ms is not None:
        base["pollAfterMs"] = pending.poll_after_ms
    if pending.expires_at is not None:
        base["expiresAt"] = pending.expires_at
    if pending.orphaned:
        base["orphaned"] = True
        base["note"] = "This task was detached; its result will not be delivered."

    def with_note(note: str) -> str:
        # The orphaned warning is the actionable part; keep it in front.
        return f"{base['note']} {note}" if "note" in base else note

    if view == "logs":
        logs = [] if pending.last_log is None else [{"at": pending.last_log["at"], "data": pending.last_log["text"]}]
        return {**base, "logs": logs, "note": with_note("Full logs are not retained across processes.")}
    if view == "transcript":
        reason = (
            "No transcript available — this task is owned by an external system."
            if pending.mode == "defer"
            else "No transcript available — the task ran in a previous process."
        )
        return {**base, "transcript": "", "note": with_note(reason)}
    return base
