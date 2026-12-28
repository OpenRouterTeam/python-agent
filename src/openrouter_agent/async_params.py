from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence, Union

from typing_extensions import Literal, TypedDict

from ._utils import maybe_await
from .tool_set_types import TOOL_SET_SNAPSHOT as TOOL_SET_SNAPSHOT, strip_tool_set_snapshot_metadata


class AsyncToolsOptions(TypedDict, total=False):
    """Behavior of background and deferred tools."""

    #: What to do when the run would end with background tasks in flight.
    #: "drain" (default) waits and lets the model use late results; "detach"
    #: returns at once and drops them; "cancel" aborts them.
    on_run_end: Literal["drain", "detach", "cancel"]
    #: Bound on the total drain wait. Default 30_000.
    drain_timeout_ms: float
    #: Extra no-tool model turns granted while draining. Default 2.
    max_drain_turns: int
    #: Register the universal `task` tool. Default True.
    checkins: bool
    #: Character cap for the `transcript` and `logs` views. Default 20_000.
    max_transcript_chars: int


class CallModelInput(TypedDict, total=False):
    model: str
    input: Any
    tools: Sequence[Any]
    #: Names of the client tools exposed to the model. Server tools are always kept.
    active_tools: Sequence[str]
    stop_when: Any
    state: Any
    require_approval: Any
    #: Duplicate IDs are ignored; an ID in both lists raises before anything runs.
    approve_tool_calls: Sequence[str]
    reject_tool_calls: Sequence[str]
    context: Mapping[str, Any]
    shared_context_schema: Any
    on_turn_start: Any
    on_turn_end: Any
    allow_final_response: Any
    strict_final_response: bool
    hooks: Any
    #: "full" (default) replays every event to late consumers; "active-consumers"
    #: drops events once every attached consumer has read them.
    stream_replay: Literal["full", "active-consumers"]
    #: `True` or a config dict. See `DoomLoopConfig`.
    doom_loop: Any
    #: A `CancelSignal` or `asyncio.Event` that cancels the whole run.
    signal: Any
    #: Default execution deadline for tools without their own `timeout_ms`.
    tool_timeout_ms: float
    #: `n`, or `{"round": n, "background": n}`. Rounds are unbounded and the
    #: background pool holds 16 by default.
    tool_concurrency: Union[int, Mapping[str, int]]
    async_tools: AsyncToolsOptions


CallModelInputWithState = CallModelInput


class ResolvedCallModelInput(TypedDict, total=False):
    model: str
    input: Any
    tools: Sequence[Mapping[str, Any]]
    stream: bool


#: Request keys handled by the engine and never sent to the API.
CLIENT_ONLY_FIELDS = frozenset(
    {
        "active_tools",
        "stop_when",
        "state",
        "require_approval",
        "approve_tool_calls",
        "reject_tool_calls",
        "context",
        "shared_context_schema",
        "on_turn_start",
        "on_turn_end",
        "allow_final_response",
        "strict_final_response",
        "hooks",
        "stream_replay",
        "doom_loop",
        "signal",
        "tool_timeout_ms",
        "tool_concurrency",
        "async_tools",
    }
)


def has_async_functions(request: Mapping[str, Any]) -> bool:
    return any(callable(value) for key, value in request.items() if key not in CLIENT_ONLY_FIELDS)


async def resolve_async_functions(request: Mapping[str, Any], turn_context: Mapping[str, Any]) -> Dict[str, Any]:
    source: Dict[Any, Any] = dict(request)
    strip_tool_set_snapshot_metadata(source)
    resolved: Dict[str, Any] = {}
    for key, value in source.items():
        if key in CLIENT_ONLY_FIELDS:
            continue
        if callable(value):
            try:
                resolved[key] = await maybe_await(value(turn_context))
            except Exception as error:
                raise RuntimeError(f'Failed to resolve async function for field "{key}": {error}') from error
        else:
            resolved[key] = value
    return resolved
