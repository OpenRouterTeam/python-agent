from __future__ import annotations

import inspect
from dataclasses import dataclass, replace
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Sequence, Union

from pydantic import BaseModel

from ._utils import (
    callable_name,
    dump,
    is_content_array,
    json_dumps,
    json_loads_maybe,
    maybe_await,
    schema_to_json_schema,
    validate_schema,
)
from .doom_loop import fingerprint_key_material
from .tool_context import (
    ToolContextStore,
    ToolExecutionExtras,
    build_tool_execute_context,
    build_tool_run_context,
)
from .tool_types import (
    ParsedToolCall,
    Tool,
    get_tool_function,
    is_client_tool,
    is_deferred_handle,
    is_generator_tool,
    is_hitl_tool,
    is_mcp_tool,
    is_server_tool,
    is_unified_tool,
)


def convert_zod_to_json_schema(schema: Any) -> Dict[str, Any]:
    return schema_to_json_schema(schema)


def sanitize_json_schema(schema: Any) -> Any:
    from ._utils import sanitize_json_schema as _sanitize

    return _sanitize(schema)


def _try_validate(schema: Any, value: Any) -> bool:
    if schema is None:
        return False
    try:
        validate_schema(schema, value)
    except Exception:
        return False
    return True


def convert_tools_to_api_format(tools: Sequence[Tool]) -> List[Dict[str, Any]]:
    converted: List[Dict[str, Any]] = []
    for item in tools:
        if is_server_tool(item):
            config = item.get("config", {})
            converted.append(dict(config) if isinstance(config, Mapping) else {})
            continue
        fn = get_tool_function(item)
        api: Dict[str, Any] = {
            "type": "function",
            "name": fn.get("name"),
            "description": fn.get("description") or None,
            "strict": fn.get("strict"),
            "parameters": sanitize_json_schema(dict(fn["wire_input_schema"]))
            if fn.get("wire_input_schema") is not None
            else schema_to_json_schema(fn.get("input_schema")),
        }
        converted.append(api)
    return converted


def _source_text(value: Any) -> str:
    try:
        return inspect.getsource(value)
    except (OSError, TypeError):
        return callable_name(value)


def _without_titles(schema: Any) -> Any:
    """Drop Pydantic's generated titles: renaming a model does not change its contract."""
    if isinstance(schema, list):
        return [_without_titles(item) for item in schema]
    if isinstance(schema, dict):
        return {k: _without_titles(v) for k, v in schema.items() if not (k == "title" and isinstance(v, str))}
    return schema


def _describe_schema(schema: Any) -> Dict[str, Any]:
    """Structure plus the constraints JSON Schema cannot express (validators, extra-key
    policy), so a looser schema of the same shape does not fingerprint the same."""
    description: Dict[str, Any] = {"json_schema": _without_titles(schema_to_json_schema(schema))}
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        description["extra"] = str(schema.model_config.get("extra"))
        description["strict"] = bool(schema.model_config.get("strict"))
        decorators = schema.__pydantic_decorators__
        validators: List[str] = []
        for group in ("validators", "field_validators", "root_validators", "model_validators"):
            for name, decorator in sorted(getattr(decorators, group, {}).items()):
                validators.append(f"{group}:{name}:{_source_text(decorator.func)}")
        description["validators"] = validators
    elif not isinstance(schema, dict) and callable(schema):
        description["callable"] = _source_text(schema)
    return description


async def compute_tool_fingerprint(tool: Tool) -> Optional[str]:
    """SHA-256 of a client tool's name and schemas. Saved on pending async tasks so a
    different tool with the same name cannot settle them."""
    if not is_client_tool(tool):
        return None
    fn = get_tool_function(tool)
    output_schema = fn.get("output_schema") if is_unified_tool(tool) else None
    return await fingerprint_key_material(
        {
            "name": fn.get("name"),
            "input": _describe_schema(fn.get("input_schema")),
            "output": _describe_schema(output_schema) if output_schema is not None else None,
        }
    )


def _with_tool_call(turn_context: Optional[Mapping[str, Any]], tool_call: ParsedToolCall) -> Dict[str, Any]:
    """Fill `tool_call` with the wire-shaped `function_call` item, unless the caller set it."""
    context = dict(turn_context or {})
    if context.get("tool_call") is None:
        context["tool_call"] = {
            "type": "function_call",
            "id": tool_call.id,
            "callId": tool_call.id,
            "name": tool_call.name,
            "arguments": json_dumps(tool_call.arguments) if tool_call.arguments is not None else "{}",
        }
    return context


async def execute_regular_tool(
    tool: Tool, tool_call: ParsedToolCall, context: Optional[Mapping[str, Any]] = None
) -> Dict[str, Any]:
    fn = get_tool_function(tool)
    source = "mcp" if is_mcp_tool(tool) else "client"
    try:
        args = validate_schema(fn.get("input_schema"), tool_call.arguments)
        result = await maybe_await(fn["execute"](args, context))
        if fn.get("output_schema") is not None:
            result = validate_schema(fn.get("output_schema"), result)
        return {"tool_call_id": tool_call.id, "tool_name": tool_call.name, "source": source, "result": result}
    except Exception as exc:
        return {
            "tool_call_id": tool_call.id,
            "tool_name": tool_call.name,
            "source": source,
            "result": None,
            "error": exc,
        }


async def execute_generator_tool(
    tool: Tool,
    tool_call: ParsedToolCall,
    context: Optional[Mapping[str, Any]] = None,
    on_preliminary_result: Optional[Callable[[str, Any], Any]] = None,
) -> Dict[str, Any]:
    fn = get_tool_function(tool)
    source = "mcp" if is_mcp_tool(tool) else "client"
    try:
        args = validate_schema(fn.get("input_schema"), tool_call.arguments)
        produced = fn["execute"](args, context)
        if not hasattr(produced, "__aiter__"):
            produced = await maybe_await(produced)
        final = None
        has_final = False
        last_value = None
        has_value = False
        broad_event_schema = fn.get("event_schema") is dict
        pending_output = None
        has_pending_output = False

        async def emit_preliminary(event: Any) -> None:
            if on_preliminary_result is not None:
                await maybe_await(on_preliminary_result(tool_call.id, event))

        async for value in produced:
            has_value = True
            last_value = value
            if broad_event_schema:
                # A dict event schema accepts every yield, so only the last yield can be the output.
                if has_pending_output:
                    await emit_preliminary(pending_output)
                    has_pending_output = False
                if _try_validate(fn.get("output_schema"), value):
                    pending_output = value
                    has_pending_output = True
                else:
                    await emit_preliminary(value)
                continue
            matches_output = _try_validate(fn.get("output_schema"), value)
            matches_event = _try_validate(fn.get("event_schema"), value)
            if matches_output and not matches_event and not has_final:
                final = validate_schema(fn.get("output_schema"), value)
                has_final = True
                continue
            if fn.get("event_schema") is not None:
                value = validate_schema(fn.get("event_schema"), value)
            await emit_preliminary(value)
        if has_pending_output:
            final = validate_schema(fn.get("output_schema"), pending_output)
            has_final = True
        if not has_final:
            if not has_value:
                raise ValueError(f'Generator tool "{tool_call.name}" completed without yielding a final output')
            final = validate_schema(fn.get("output_schema"), last_value)
        return {
            "tool_call_id": tool_call.id,
            "tool_name": tool_call.name,
            "source": source,
            "result": final,
        }
    except Exception as exc:
        return {
            "tool_call_id": tool_call.id,
            "tool_name": tool_call.name,
            "source": source,
            "result": None,
            "error": exc,
        }


async def execute_hitl_tool(
    tool: Tool, tool_call: ParsedToolCall, context: Optional[Mapping[str, Any]] = None
) -> Optional[Dict[str, Any]]:
    fn = get_tool_function(tool)
    source = "mcp" if is_mcp_tool(tool) else "client"
    try:
        args = validate_schema(fn.get("input_schema"), tool_call.arguments)
        result = await maybe_await(fn["on_tool_called"](args, context))
        if result is None:
            return None
        result = validate_schema(fn.get("output_schema"), result)
        return {"tool_call_id": tool_call.id, "tool_name": tool_call.name, "source": source, "result": result}
    except Exception as exc:
        return {
            "tool_call_id": tool_call.id,
            "tool_name": tool_call.name,
            "source": source,
            "result": None,
            "error": exc,
        }


@dataclass(frozen=True)
class AsyncToolInvocation:
    """A `run` call that may escape its round.

    - `"background"`: `run()` starts the body and returns its validated result.
    - `"defer"`: the body returned a deferred handle; `task_id` identifies the external task.
    """

    async_mode: str
    run: Optional[Callable[[], Awaitable[Any]]] = None
    ack: Any = None
    grace_ms: float = 250
    task_id: str = ""
    poll_after_ms: Optional[int] = None
    expires_at: Optional[int] = None


def is_async_tool_invocation(value: Any) -> bool:
    return isinstance(value, AsyncToolInvocation)


async def _drive_generator(fn: Mapping[str, Any], produced: Any, on_yield: Callable[[Any], None]) -> Any:
    """Consume an async-generator `run` and return its final value.

    Upstream uses the generator's return value, which Python async generators do not
    have, so the final yield is the result. Only a yield that could be that result (it
    satisfies `output_schema`, or no `output_schema` narrows it down) is held back until
    the next one arrives; all others are logged as they come.
    """
    output_schema, event_schema = fn.get("output_schema"), fn.get("event_schema")
    held: List[Any] = []
    last: Any = None

    def log(value: Any) -> None:
        on_yield(validate_schema(event_schema, value) if event_schema is not None else value)

    async for value in produced:
        if held:
            log(held.pop())
        last = value
        if is_deferred_handle(value) or output_schema is None or _try_validate(output_schema, value):
            held.append(value)
        else:
            log(value)
    return held[0] if held else last


async def prepare_unified_invocation(
    tool: Tool,
    tool_call: ParsedToolCall,
    turn_context: Optional[Mapping[str, Any]] = None,
    on_preliminary_result: Optional[Callable[[str, Any], Any]] = None,
    context_store: Optional[ToolContextStore] = None,
    shared_context_schema: Any = None,
    extras: Optional[ToolExecutionExtras] = None,
) -> Union[Dict[str, Any], AsyncToolInvocation]:
    """Run a `run`-based tool, or prepare it when its lifecycle is asynchronous."""
    if not is_unified_tool(tool):
        raise ValueError(f'Tool "{tool_call.name}" is not a unified run() tool')
    fn = get_tool_function(tool)
    lifecycle = fn.get("lifecycle", "sync")
    outcome: Dict[str, Any] = {
        "tool_call_id": tool_call.id,
        "tool_name": tool_call.name,
        "source": "mcp" if is_mcp_tool(tool) else "client",
        "result": None,
    }
    extras = extras or ToolExecutionExtras()
    engine_log = extras.run_extras.get("log")

    def on_yield(event: Any) -> None:
        if engine_log is not None:
            engine_log(event)
        if on_preliminary_result is not None:
            on_preliminary_result(tool_call.id, event)

    def log(entry: Any) -> None:
        # Bare strings are progress notes and skip the event schema.
        event_schema = fn.get("event_schema")
        on_yield(entry if event_schema is None or isinstance(entry, str) else validate_schema(event_schema, entry))

    async def invoke() -> Any:
        produced = fn["run"](args, context)
        if hasattr(produced, "__aiter__"):
            value = await _drive_generator(fn, produced, on_yield)
        else:
            value = await maybe_await(produced)
        if is_deferred_handle(value):
            if lifecycle != "deferred":
                raise RuntimeError(
                    f"Tool \"{tool_call.name}\": run() returned a DeferredHandle but lifecycle is '{lifecycle}'. "
                    "Only lifecycle='deferred' tools may defer."
                )
            return value
        return validate_schema(fn.get("output_schema"), value)

    try:
        args = validate_schema(fn.get("input_schema"), tool_call.arguments)
        context = build_tool_run_context(
            tool,
            _with_tool_call(turn_context, tool_call),
            context_store,
            shared_context_schema,
            replace(extras, run_extras={**extras.run_extras, "log": log}),
        )
        ack = fn.get("ack")
        if lifecycle == "background":
            return AsyncToolInvocation(
                async_mode="background",
                run=invoke,
                ack=ack(args) if callable(ack) else ack,
                grace_ms=fn.get("grace_ms", 250),
            )
        value = await invoke()
        if not is_deferred_handle(value):
            return {**outcome, "result": value}
        if not isinstance(value.task_id, str) or not 0 < len(value.task_id) <= 256:
            raise ValueError(f'Tool "{tool_call.name}": ctx["defer"]() task_id must be 1-256 characters')
        if value.ack is not None:
            ack = value.ack
        elif callable(ack):
            ack = ack(args)
        return AsyncToolInvocation(
            async_mode="defer",
            task_id=value.task_id,
            ack=ack,
            poll_after_ms=value.poll_after_ms if value.poll_after_ms is not None else fn.get("poll_after_ms"),
            expires_at=value.expires_at,
        )
    except Exception as exc:
        return {**outcome, "error": exc}


async def execute_tool(
    tool: Tool,
    tool_call: ParsedToolCall,
    turn_context: Optional[Mapping[str, Any]] = None,
    on_preliminary_result: Optional[Callable[[str, Any], Any]] = None,
    context_store: Optional[ToolContextStore] = None,
    shared_context_schema: Any = None,
    extras: Optional[ToolExecutionExtras] = None,
) -> Any:
    """Execute one call.

    Returns a result dict (with `error` set on failure), an `AsyncToolInvocation` for
    background and deferred tools, or None when a HITL tool paused.
    """
    if not is_client_tool(tool):
        return None
    if is_unified_tool(tool) and not is_hitl_tool(tool):
        return await prepare_unified_invocation(
            tool, tool_call, turn_context, on_preliminary_result, context_store, shared_context_schema, extras
        )
    try:
        context = build_tool_execute_context(
            tool, _with_tool_call(turn_context, tool_call), context_store, shared_context_schema, extras
        )
    except Exception as exc:
        # A context that fails its schema is a tool failure: reported, and seen by hooks.
        return {
            "tool_call_id": tool_call.id,
            "tool_name": tool_call.name,
            "source": "mcp" if is_mcp_tool(tool) else "client",
            "result": None,
            "error": exc,
        }
    if is_hitl_tool(tool):
        return await execute_hitl_tool(tool, tool_call, context)
    if is_generator_tool(tool):
        return await execute_generator_tool(tool, tool_call, context, on_preliminary_result)
    if callable(get_tool_function(tool).get("execute")):
        return await execute_regular_tool(tool, tool_call, context)
    return None


def find_tool_by_name(tools: Sequence[Tool], name: str) -> Optional[Tool]:
    return next((t for t in tools if is_client_tool(t) and get_tool_function(t).get("name") == name), None)


def _plain_items(value: Any) -> Any:
    """A list schema of models validates to models; content arrays must be plain dicts."""
    return [dump(item) for item in value] if isinstance(value, list) else value


def _format_hook_error(message: str, original: Any) -> Any:
    """Error payload that keeps the caller's output. A content array stays content, with
    the error as a leading text block."""
    if is_content_array(original):
        return [{"type": "input_text", "text": json_dumps({"error": message})}, *original]
    return json_dumps({"error": message, "originalOutput": original})


async def apply_on_response_received_hooks(
    input_items: Any,
    tools: Optional[Sequence[Tool]],
    turn_context: Optional[Mapping[str, Any]] = None,
    context_store: Optional[ToolContextStore] = None,
    shared_context_schema: Any = None,
) -> Any:
    if not tools:
        return input_items
    items = input_items if isinstance(input_items, list) else [input_items]
    # Items echoed back from a live turn are SDK pydantic models, not dicts.
    as_mappings = [item if isinstance(item, Mapping) else dump(item) for item in items]
    call_names: Dict[str, str] = {}
    for entry in as_mappings:
        if isinstance(entry, Mapping) and entry.get("type") == "function_call":
            call_names[str(entry.get("callId") or entry.get("call_id") or entry.get("id"))] = str(entry.get("name", ""))
    rewritten: List[Any] = []
    changed = False
    for original, item in zip(items, as_mappings, strict=True):
        if not (isinstance(item, Mapping) and item.get("type") == "function_call_output"):
            rewritten.append(original)
            continue
        call_id = str(item.get("callId") or item.get("call_id") or "")
        name = call_names.get(call_id)
        tool = next(
            (
                candidate
                for candidate in tools
                if is_hitl_tool(candidate) and get_tool_function(candidate).get("name") == name
            ),
            None,
        )
        if tool is None:
            rewritten.append(original)
            continue
        hook = get_tool_function(tool).get("on_response_received")
        output_schema = get_tool_function(tool).get("output_schema")
        ctx = build_tool_execute_context(tool, turn_context, context_store, shared_context_schema)
        new_item = dict(item)
        raw = json_loads_maybe(new_item.get("output"))
        if not hook:
            if output_schema is None:
                rewritten.append(original)
                continue
            try:
                validated = _plain_items(validate_schema(output_schema, raw))
                serialized = validated if is_content_array(validated) else json_dumps(validated)
            except Exception as exc:
                new_item["output"] = _format_hook_error(str(exc), raw)
                changed = True
                rewritten.append(new_item)
                continue
            if serialized == new_item.get("output"):
                rewritten.append(original)
            else:
                new_item["output"] = serialized
                changed = True
                rewritten.append(new_item)
            continue
        try:
            transformed = await maybe_await(hook(raw, ctx))
            transformed = _plain_items(validate_schema(output_schema, transformed))
            new_item["output"] = transformed if is_content_array(transformed) else json_dumps(transformed)
        except Exception as exc:
            new_item["output"] = _format_hook_error(str(exc), raw)
        changed = True
        rewritten.append(new_item)
    if not isinstance(input_items, list):
        return rewritten[0]
    return rewritten if changed else input_items
