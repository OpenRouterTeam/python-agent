"""Façade over the async-tool subsystem. Mirrors upstream `async-tools.ts`; re-exports only."""

from __future__ import annotations

from .async_tool_registry import AsyncToolRegistry, SettledToolTask, render_last_log
from .tool_check import (
    TASK_TOOL_NAME,
    TaskToolInput,
    build_task_tool_stub,
    default_check_result,
    has_task_tool_name_collision,
    persisted_task_check_result,
    resolve_check_config,
)
from .tool_concurrency import Semaphore, acquire_all
from .tool_task import TASK_RESULT_BOUNDARY, ToolTask, ToolTaskMode

__all__ = [
    "AsyncToolRegistry",
    "Semaphore",
    "SettledToolTask",
    "TASK_RESULT_BOUNDARY",
    "TASK_TOOL_NAME",
    "TaskToolInput",
    "ToolTask",
    "ToolTaskMode",
    "acquire_all",
    "build_task_tool_stub",
    "default_check_result",
    "has_task_tool_name_collision",
    "persisted_task_check_result",
    "render_last_log",
    "resolve_check_config",
]
