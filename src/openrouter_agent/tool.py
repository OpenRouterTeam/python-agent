from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional

from .agent_tool import agent_tool_builder
from .tool_check import TASK_TOOL_NAME
from .tool_types import SHARED_CONTEXT_KEY, McpToolAnnotations, ToolLoopKey, ToolType, is_client_tool


class BuiltDeferredTool(Dict[str, Any]):
    """A `lifecycle="deferred"` tool: an ordinary tool dict plus typed completion methods.

    Each method takes `state` (the conversation's accessor) and `task_id`. With `run`
    (a `call_model` request without `state` / `input`) the conversation continues at once
    and a `ModelResult` is returned; without it the outcome is recorded on state, None is
    returned, and the next `call_model` with that state delivers it. A task that already
    settled raises `ToolTaskAlreadySettledError` unless `if_settled="ignore"`.

    Security: these inject values the model treats as tool results. Authenticate the
    webhook or caller first; the SDK cannot.
    """

    async def resolve(self, client: Any, *, state: Any, task_id: str, output: Any, **options: Any) -> Any:
        """Supply the task's result. Validated against the tool's `output_schema`."""
        return await self._complete(client, state, {"task_id": task_id, "output": output}, **options)

    async def fail(self, client: Any, *, state: Any, task_id: str, error: Any, **options: Any) -> Any:
        """Report the task as failed."""
        message = str(error) if error is not None else "Task failed"
        return await self._complete(client, state, {"task_id": task_id, "error": message}, **options)

    async def cancel(
        self, client: Any, *, state: Any, task_id: str, reason: Optional[str] = None, **options: Any
    ) -> Any:
        """Report the task as cancelled."""
        entry = {"task_id": task_id, "error": reason or "Task cancelled", "status": "cancelled"}
        return await self._complete(client, state, entry, **options)

    async def _complete(
        self,
        client: Any,
        state: Any,
        entry: Dict[str, Any],
        *,
        run: Optional[Mapping[str, Any]] = None,
        if_settled: str = "throw",
        options: Optional[Mapping[str, Any]] = None,
    ) -> Any:
        # Imported late: resume_tool_results -> call_model -> model_result -> tool.
        from .resume_tool_results import resume_tool_results

        if run is not None:
            others: List[Any] = [candidate for candidate in run.get("tools") or [] if candidate is not self]
            run = {**run, "tools": [self, *others]}
        this: Any = self
        return await resume_tool_results(
            client,
            state=state,
            tools=[this],
            results=[entry],
            if_settled=if_settled,
            run=run,
            expect_tool=this,
            options=options,
        )


#: The completion methods of a deferred tool.
DeferredToolMethods = BuiltDeferredTool


def _create_tool(
    *,
    name: str,
    input_schema: Any = None,
    description: Optional[str] = None,
    execute: Any = None,
    output_schema: Any = None,
    event_schema: Any = None,
    context_schema: Any = None,
    next_turn_params: Any = None,
    require_approval: Any = None,
    on_tool_called: Any = None,
    on_response_received: Any = None,
    to_model_output: Any = None,
    strict: Optional[bool] = None,
    wire_input_schema: Optional[Mapping[str, Any]] = None,
    loop_key: Optional[ToolLoopKey] = None,
    timeout_ms: Optional[float] = None,
    max_concurrency: Optional[int] = None,
    run: Optional[Callable[..., Any]] = None,
    lifecycle: Optional[str] = None,
    ack: Any = None,
    grace_ms: Optional[float] = None,
    poll_after_ms: Optional[int] = None,
    check: Any = None,
    log_limits: Optional[Mapping[str, int]] = None,
) -> Dict[str, Any]:
    """Define a client tool.

    Pass exactly one behavior: `execute` (a function or async generator),
    `execute=False` (manual), `on_tool_called` (human in the loop), or `run`.

    `run(params, ctx)` takes a `lifecycle`:

    - `"sync"` (default): awaited in the round, like `execute`.
    - `"background"`: the loop does not wait. Work done within `grace_ms` (250)
      behaves like a sync call; otherwise the model gets a placeholder and the
      result is delivered when it settles.
    - `"deferred"`: `run` may return `ctx["defer"](task_id)` to pause the
      conversation until `resolve` / `fail` / `cancel` is called on the tool.

    An async-generator `run` logs its yields. Python generators cannot return a
    value, so the final yield is the result.
    """
    if name == SHARED_CONTEXT_KEY:
        raise ValueError('Tool name "shared" is reserved for shared context. Choose a different name.')
    if name == TASK_TOOL_NAME:
        raise ValueError(
            f'Tool name "{TASK_TOOL_NAME}" is reserved for the built-in task-interaction tool. Choose a different name.'
        )
    fn: Dict[str, Any] = {"name": name, "input_schema": input_schema}
    optional = {
        "description": description,
        "output_schema": output_schema,
        "event_schema": event_schema,
        "context_schema": context_schema,
        "next_turn_params": next_turn_params,
        "require_approval": require_approval,
        "to_model_output": to_model_output,
        "strict": strict,
        "loop_key": loop_key,
        "timeout_ms": timeout_ms,
        "max_concurrency": max_concurrency,
    }
    fn.update({key: value for key, value in optional.items() if value is not None})
    if wire_input_schema is not None:
        if execute is not False:
            raise ValueError(f'Tool "{name}": wire_input_schema is only supported on manual tools (execute=False).')
        fn["wire_input_schema"] = wire_input_schema

    if run is not None:
        return _build_unified_tool(
            fn,
            run,
            lifecycle or "sync",
            {
                "ack": ack,
                "grace_ms": grace_ms,
                "poll_after_ms": poll_after_ms,
                "check": check,
                "log_limits": log_limits,
            },
        )

    if on_tool_called is not None:
        if output_schema is None:
            raise ValueError(f'HITL tool "{name}" must declare an output_schema.')
        fn["on_tool_called"] = on_tool_called
        if on_response_received is not None:
            fn["on_response_received"] = on_response_received
    elif execute is not False:
        if execute is None:
            raise ValueError(f'Tool "{name}" must provide execute, execute=False, on_tool_called, or run.')
        fn["execute"] = execute
    return {"type": ToolType.Function.value, "function": fn}


def _build_unified_tool(
    fn: Dict[str, Any], run: Callable[..., Any], lifecycle: str, options: Mapping[str, Any]
) -> Dict[str, Any]:
    name = fn["name"]
    if lifecycle not in ("sync", "background", "deferred"):
        raise ValueError(f'Tool "{name}": lifecycle must be "sync", "background", or "deferred", got {lifecycle!r}')
    if lifecycle != "sync" and fn.get("output_schema") is None:
        raise ValueError(
            f"Tool \"{name}\" (lifecycle: '{lifecycle}') must declare an output_schema. Long-running results are "
            "validated when they settle — possibly long after the round that started them."
        )
    fn["run"] = run
    fn["lifecycle"] = lifecycle
    fn.update({key: value for key, value in options.items() if value is not None})
    built = {"type": ToolType.Function.value, "function": fn}
    return BuiltDeferredTool(built) if lifecycle == "deferred" else built


class _ToolFactory:
    """Type of `tool`: callable, with the agent builder attached as `tool.agent`."""

    agent = staticmethod(agent_tool_builder)
    __call__ = staticmethod(_create_tool)


tool = _ToolFactory()


def server_tool(config: Dict[str, Any], id: Optional[str] = None) -> Dict[str, Any]:
    """A tool OpenRouter runs. `id` is its tool-set identity (default `server:{type}`)."""
    if id == "":
        raise ValueError("Server tool ID must not be empty")
    return {
        "_brand": "server-tool",
        "config": dict(config),
        "id": id if id is not None else f"server:{config.get('type')}",
    }


def mark_mcp(
    tool_to_mark: Dict[str, Any],
    *,
    loop_key: Optional[ToolLoopKey] = None,
    annotations: Optional[McpToolAnnotations] = None,
    wire_input_schema: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Add the additive MCP brand to an already-built client tool (see
    `is_mcp_tool`). Non-mutating: returns a shallow copy carrying `_mcp`, so
    the tool's execution is unchanged. Used by MCP integrations to mark wrapped
    remote tools.

    `loop_key` sets the tool's doom-loop identity, `annotations` records the
    server's `tools/list` hints on the tool, and `wire_input_schema` is the
    server's own argument schema, sent to the model verbatim while
    `input_schema` keeps validating calls.
    """
    marked = {**tool_to_mark, "_mcp": True}
    if annotations is not None:
        marked["annotations"] = annotations
    overrides = {"loop_key": loop_key, "wire_input_schema": wire_input_schema}
    overrides = {key: value for key, value in overrides.items() if value is not None}
    if overrides and is_client_tool(marked):
        marked["function"] = {**marked["function"], **overrides}
    return marked
