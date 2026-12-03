from __future__ import annotations

import asyncio
import dataclasses
import json
import time
import warnings
from typing import Any, AsyncIterator, Dict, List, Mapping, Optional, Sequence, Tuple

from pydantic import BaseModel

from ._utils import (
    dump,
    get_field,
    is_async_iterable,
    json_dumps,
    maybe_await,
    sdk_request_kwargs,
    set_field,
    validate_schema,
)
from .async_params import resolve_async_functions
from .conversation_state import (
    append_to_messages,
    create_initial_state,
    create_rejected_result,
    create_unsent_result,
    generate_conversation_id,
    parsed_tool_input,
    partition_tool_calls,
    unsent_results_to_api_format,
    update_state,
)
from .next_turn_params import apply_next_turn_params_to_request, execute_next_turn_params_functions
from .stop_conditions import is_stop_condition_met
from .stream_transformers import (
    assert_streamed_tool_calls_match_response,
    extract_text_from_response,
    extract_tool_calls_from_response,
)
from .tool_context import ToolContextStore, resolve_context
from .tool_executor import apply_on_response_received_hooks, execute_tool
from .tool_types import (
    ParsedToolCall,
    StepResult,
    Tool,
    UnsentToolResult,
    assert_unique_client_tool_names,
    get_tool_function,
    is_auto_resolvable_tool,
    is_client_tool,
    is_manual_tool,
    is_mcp_tool,
    tool_has_approval_configured,
)
from .turn_context import normalize_input_to_array

GetResponseOptions = Dict[str, Any]

#: Default directive appended as a final user message on the forced final
#: turn (`allow_final_response` defaulting to on, or explicitly `True`).
#: Forbidding tools via `tool_choice: "none"` alone is not enough: models
#: that emit tool-call syntax as text will attempt another call and leak it
#: into `content` as unparsed text unless they are told this is the final
#: turn. Pass a non-empty string to `allow_final_response` to override the
#: wording, or `""` to append no message at all (legacy behavior).
DEFAULT_FINAL_RESPONSE_DIRECTIVE = (
    "You have reached the tool-use limit, and tools are no longer available. "
    "Do not attempt to call any more tools. Using the information you already have, "
    "write your final answer now."
)

#: Safety cap on turns so a misbehaving loop cannot spin forever.
_MAX_TURNS = 20

#: Cap consecutive Stop-hook force_resume overrides so a misbehaving handler
#: cannot spin the loop forever.
_MAX_FORCE_RESUME_OVERRIDES = 3


def _now_ms() -> int:
    return int(time.time() * 1000)


def _extract_model_call_usage(usage: Any) -> Optional[Dict[str, Any]]:
    """Map the response's usage block onto the hook-facing ModelCallUsage
    shape. Returns None when the response carried no usage accounting."""
    if usage is None:
        return None
    input_details = get_field(usage, "input_tokens_details")
    output_details = get_field(usage, "output_tokens_details")
    result: Dict[str, Any] = {
        "input_tokens": int(get_field(usage, "input_tokens", 0) or 0),
        "output_tokens": int(get_field(usage, "output_tokens", 0) or 0),
        "total_tokens": int(get_field(usage, "total_tokens", 0) or 0),
        "cached_tokens": int(get_field(input_details, "cached_tokens", 0) or 0) if input_details is not None else 0,
        "reasoning_tokens": int(get_field(output_details, "reasoning_tokens", 0) or 0)
        if output_details is not None
        else 0,
    }
    cost = get_field(usage, "cost", None)
    if cost is not None:
        result["cost"] = cost
    return result


def _describe_non_record(value: Any) -> str:
    """Name a value's runtime type using upstream's JS vocabulary
    (`null`, `array`, `string`, `number`, `boolean`, `object`)."""
    if value is None:
        return "null"
    if isinstance(value, (list, tuple)):
        return "array"
    if isinstance(value, str):
        return "string"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    return "object"


def _tool_input_for_hooks(tool: Tool, arguments: Any) -> Dict[str, Any]:
    parsed = parsed_tool_input(tool, arguments)
    if isinstance(parsed, Mapping):
        return dict(parsed)
    return dict(arguments) if isinstance(arguments, Mapping) else {}


def _revalidate_mutated_arguments(tool: Tool, mutated: Any) -> Any:
    if isinstance(mutated, str):
        return mutated
    try:
        validated = validate_schema(get_tool_function(tool).get("input_schema"), mutated)
    except Exception:
        return mutated
    if isinstance(validated, BaseModel):
        return validated.model_dump(by_alias=True)
    return validated


def _is_text_content_part(part: Any) -> bool:
    return get_field(part, "type") in {"input_text", "text"} and isinstance(get_field(part, "text"), str)


def _extract_user_message_prompt(value: Any) -> Optional[str]:
    if get_field(value, "role") != "user":
        return None
    content = get_field(value, "content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = [get_field(part, "text") for part in content if _is_text_content_part(part)]
        if texts:
            return "\n".join(texts)
    return None


def _find_latest_user_prompt_index(items: Sequence[Any]) -> int:
    for index in range(len(items) - 1, -1, -1):
        if _extract_user_message_prompt(items[index]) is not None:
            return index
    return -1


def _update_field(item: Any, name: str, value: Any) -> Any:
    if isinstance(item, Mapping):
        return {**item, name: value}
    return set_field(item, name, value)


def _replace_user_message_prompt(item: Any, mutated_prompt: str) -> Any:
    content = get_field(item, "content")
    if isinstance(content, str):
        return _update_field(item, "content", mutated_prompt)
    if isinstance(content, list):
        new_parts: List[Any] = []
        replaced = False
        for part in content:
            if _is_text_content_part(part):
                if not replaced:
                    new_parts.append(_update_field(part, "text", mutated_prompt))
                    replaced = True
            else:
                new_parts.append(part)
        return _update_field(item, "content", new_parts)
    return item


def _request_tool_choice(request: Mapping[str, Any]) -> Any:
    if "tool_choice" in request:
        return request["tool_choice"]
    return request.get("toolChoice")


def _is_forced_tool_choice(tool_choice: Any) -> bool:
    """Whether a caller-configured tool choice requires this turn to call a tool.

    `"required"`, a specific-tool choice (`{"type": "function", "name": ...}`,
    `{"type": "web_search_preview"}`, ...), and `allowed_tools` with
    `mode: "required"` force a call; `"auto"`, `"none"`, `allowed_tools` with
    `mode: "auto"`, and an absent choice do not.
    """
    if tool_choice is None or isinstance(tool_choice, str):
        return tool_choice == "required"
    if get_field(tool_choice, "type") == "allowed_tools":
        return get_field(tool_choice, "mode") == "required"
    return True


def _relax_forced_tool_choice(tool_choice: Any) -> Any:
    """Relax a tool choice that *forces* a tool call for follow-up turns after a
    tool round has executed (upstream DEV-785).

    - `"required"` -> `"auto"`
    - a specific-tool choice -> `"auto"`
    - `allowed_tools` with `mode: "required"` -> the same set with `mode: "auto"`
      (the constraint on *which* tools may be used still applies)
    - unforced choices pass through unchanged.
    """
    if tool_choice is None or isinstance(tool_choice, str):
        return "auto" if tool_choice == "required" else tool_choice
    if get_field(tool_choice, "type") == "allowed_tools":
        return (
            _update_field(tool_choice, "mode", "auto") if get_field(tool_choice, "mode") == "required" else tool_choice
        )
    return "auto"


def _forced_tool_choice_key(tool_choice: Any) -> Optional[str]:
    """Stable identity for a forced choice; None means tools are not forced."""
    if not _is_forced_tool_choice(tool_choice):
        return None
    return json.dumps(dump(tool_choice), sort_keys=True, separators=(",", ":"), default=str)


class ModelResult:
    def __init__(self, options: Mapping[str, Any]) -> None:
        assert_unique_client_tool_names(options.get("tools"))
        self.options = dict(options)
        self._run_task: Optional[asyncio.Task[Any]] = None
        self._final_response: Any = None
        self._events: List[Any] = []
        self._tool_calls: List[ParsedToolCall] = []
        self._tool_outputs: List[Any] = []
        self._steps: List[StepResult] = []
        self._state: Any = None
        self._fresh_items_for_state: List[Any] = []
        self._context_store: Optional[ToolContextStore] = None
        self._condition = asyncio.Condition()
        self._run_done = False
        self._hooks = self.options.get("hooks")
        self._session_id = ""
        self._resuming_from_client_tools = False
        self._session_start_emitted = False
        self._session_end_emitted = False
        self._all_tool_rounds = 0
        # Forced caller tool choice policy (upstream DEV-785 / #114): a forced
        # choice is one-shot -- once a response dispatched under it called a
        # tool, follow-up turns get the relaxed form until the configured
        # choice changes (e.g. via next_turn_params).
        self._configured_tool_choice: Any = None
        self._consumed_forced_tool_choice_key: Optional[str] = None
        self._session_usage: Dict[str, Any] = {
            "model_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "cached_tokens": 0,
            "reasoning_tokens": 0,
            "cost": 0.0,
            "has_cost": False,
        }
        if (self.options.get("approve_tool_calls") or self.options.get("reject_tool_calls")) and not self.options.get(
            "state"
        ):
            raise ValueError("approve_tool_calls and reject_tool_calls require a state accessor")

    # -- transport -----------------------------------------------------------

    async def _send(self, request: Mapping[str, Any]) -> Any:
        client = self.options["client"]
        kwargs = sdk_request_kwargs(request)
        # Normalize input items at the transport boundary only — internal
        # state and stream events keep the upstream TS shapes:
        #  - Response items echoed back from a live turn are SDK pydantic
        #    models (e.g. OutputMessageItem); the request validator wants
        #    plain dicts, so dump() them.
        #  - Internal items use upstream's camelCase callId; the generated
        #    Python SDK validates snake_case call_id.
        if isinstance(kwargs.get("input"), list):
            normalized = []
            for item in kwargs["input"]:
                if not isinstance(item, Mapping):
                    item = dump(item)
                if isinstance(item, Mapping) and "callId" in item:
                    item = {("call_id" if k == "callId" else k): v for k, v in item.items()}
                normalized.append(item)
            kwargs["input"] = normalized
        request_options = dict(self.options.get("options") or {})
        headers = request_options.pop("headers", None) or request_options.pop("http_headers", None)
        if headers:
            kwargs["http_headers"] = dict(headers)
        kwargs.update(sdk_request_kwargs(request_options))
        responses = getattr(getattr(client, "beta"), "responses")
        if hasattr(responses, "send_async"):
            return await maybe_await(responses.send_async(**kwargs))
        return await asyncio.to_thread(responses.send, **kwargs)

    async def _coerce_response(self, value: Any) -> Any:
        if hasattr(value, "ok") and getattr(value, "ok") is False:
            raise getattr(value, "error", RuntimeError("Responses API request failed"))
        if is_async_iterable(value):
            completed = None
            received: List[Any] = []
            async for event in value:
                await self._append_event(event)
                received.append(event)
                typ = get_field(event, "type")
                if typ in {"response.completed", "response.incomplete"}:
                    completed = get_field(event, "response")
                if typ == "response.failed":
                    raise RuntimeError(str(get_field(event, "message", "Response failed")))
            if completed is None:
                raise RuntimeError("Stream ended without response.completed")
            assert_streamed_tool_calls_match_response(received, completed)
            return completed
        for attr in ("value", "response", "result"):
            if hasattr(value, attr):
                inner = getattr(value, attr)
                if inner is not None:
                    value = inner
                    break
        if isinstance(value, Mapping) and "value" in value and len(value) <= 2:
            value = value["value"]
        if isinstance(value, list) and value and all(isinstance(item, Mapping) and "type" in item for item in value):
            completed = None
            for event in value:
                await self._append_event(event)
                if event.get("type") in {"response.completed", "response.incomplete"}:
                    completed = event.get("response")
            if completed is not None:
                assert_streamed_tool_calls_match_response(value, completed)
            return completed or {"id": "response_from_events", "output": []}
        return value

    async def _send_and_track(self, request: Mapping[str, Any], turn_type: str, turn_number: int) -> Any:
        """Send a request, coerce its response, and emit PostModelCall for it."""
        started = time.monotonic()
        response = await self._coerce_response(await self._send(request))
        await self._emit_post_model_call(response, started, turn_type, turn_number)
        return response

    async def _append_event(self, event: Any) -> None:
        async with self._condition:
            self._events.append(event)
            self._condition.notify_all()

    def _ensure_task(self) -> asyncio.Task[Any]:
        if self._run_task is None:
            self._run_task = asyncio.create_task(self._run())
        return self._run_task

    # -- state -----------------------------------------------------------

    async def _load_state(self) -> None:
        accessor = self.options.get("state")
        if accessor is None:
            return
        loaded = await maybe_await(accessor.load())
        self._resuming_from_client_tools = bool(loaded is not None and loaded.status == "awaiting_client_tools")
        self._state = loaded or create_initial_state()
        # A completed conversation starts a new logical run that may force its
        # first tool call again; a paused one keeps its consumed forced choice.
        if loaded is not None and loaded.status != "complete":
            self._consumed_forced_tool_choice_key = loaded.consumed_forced_tool_choice_key
        if not self._resuming_from_client_tools:
            self._state = update_state(self._state, {"status": "in_progress"})
            await maybe_await(accessor.save(self._state))

    async def _save_state(self, **updates: Any) -> None:
        accessor = self.options.get("state")
        if accessor is None or self._state is None:
            return
        if updates.get("status") == "complete":
            # Terminal exit: a later conversational turn may force again.
            self._consumed_forced_tool_choice_key = None
        self._state = update_state(
            self._state,
            {**updates, "consumed_forced_tool_choice_key": self._consumed_forced_tool_choice_key},
        )
        await maybe_await(accessor.save(self._state))

    def _response_output_items(self, response: Any) -> List[Any]:
        output = get_field(response, "output", []) or []
        return output if isinstance(output, list) else [output]

    async def _save_response_to_state(self, response: Any) -> None:
        if self._state is None:
            return
        messages = self._state.messages
        if self._fresh_items_for_state:
            messages = append_to_messages(messages, self._fresh_items_for_state)
            self._fresh_items_for_state = []
        messages = append_to_messages(messages, self._response_output_items(response))
        updates: Dict[str, Any] = {"messages": messages, "previous_response_id": get_field(response, "id")}
        if self._resuming_from_client_tools:
            # Manual calls stay durable until a resume request actually
            # produces a response -- clearing before the request would lose
            # the only copy if that request failed.
            updates["pending_tool_calls"] = None
            updates["status"] = "in_progress"
            self._resuming_from_client_tools = False
        await self._save_state(**updates)

    async def _save_tool_outputs_to_state(self, outputs: Sequence[Any]) -> None:
        if self._state is None or not outputs:
            return
        await self._save_state(messages=append_to_messages(self._state.messages, list(outputs)))

    async def _persist_client_tools_pause(self, response: Any, unresolved_calls: Sequence[ParsedToolCall]) -> None:
        """Persist state when the loop stops because of unresolved manual
        (client-executed) tool calls -- tools with neither `execute` nor
        `on_tool_called`. Mirrors the HITL pause path but uses the distinct
        `awaiting_client_tools` status so callers can tell the two apart.

        Without a StateAccessor nothing is persisted: `get_pending_tool_calls()`
        returns `[]` and the caller must read the unresolved calls off the
        response output directly.
        """
        self._final_response = response
        if self.options.get("state") is None or not unresolved_calls:
            return
        await self._save_state(pending_tool_calls=list(unresolved_calls), status="awaiting_client_tools")

    def _validate_final_response(self, response: Any, allow_empty_output: bool = False) -> None:
        """Validate the final response has required fields.

        The message prefixes (`Invalid final response: missing required
        fields`, `Invalid final response: empty or invalid output`) are
        load-bearing -- callers match on them. Detail naming the actual defect
        is appended after them; never reword the prefixes. This is a pure
        array-length check, so a `function_call`-only output passes.
        """
        response_id = get_field(response, "id")
        output = get_field(response, "output")
        # Mirrors upstream's JS truthiness check: a falsy scalar output counts as
        # missing, while an empty list/dict is present (and handled below).
        output_missing = output is None or (not isinstance(output, (list, Mapping)) and not output)
        if not response_id or output_missing:
            missing: List[str] = []
            if not response_id:
                missing.append("id")
            if output_missing:
                missing.append("output")
            raise ValueError(f"Invalid final response: missing required fields: {', '.join(missing)}")
        if not isinstance(output, list) or len(output) == 0:
            if allow_empty_output:
                return
            if isinstance(output, list):
                detail = (
                    f'output array is empty (length 0) for response "{response_id}". '
                    "The model returned no output items. This can happen when the provider returns an "
                    "empty final turn; see the strict_final_response/allow_final_response options"
                )
            else:
                detail = f'output is not an array (got {_describe_non_record(output)}) for response "{response_id}"'
            raise ValueError(f"Invalid final response: empty or invalid output \u2014 {detail}")

    # -- hooks -----------------------------------------------------------

    def _has_approval_configured(self, tools: Sequence[Tool]) -> bool:
        if self.options.get("require_approval"):
            return True
        return any(tool_has_approval_configured(t) for t in tools)

    async def _emit_session_start(self, tools: Sequence[Tool]) -> None:
        if not self._hooks:
            return
        self._hooks.set_session_id(self._session_id)
        await self._hooks.emit(
            "SessionStart",
            {
                "config": {
                    "has_tools": bool(tools),
                    "has_approval": self._has_approval_configured(tools),
                    "has_state": self.options.get("state") is not None,
                }
            },
            session_id=self._session_id,
        )
        self._session_start_emitted = True

    async def _emit_session_end(self, reason: str) -> None:
        if not self._hooks or not self._session_start_emitted or self._session_end_emitted:
            return
        self._session_end_emitted = True
        payload: Dict[str, Any] = {"reason": reason}
        if self._session_usage["model_calls"] > 0:
            payload["total_usage"] = self._snapshot_session_usage()
        try:
            await self._hooks.emit("SessionEnd", payload, session_id=self._session_id)
        except Exception as error:  # noqa: BLE001 - teardown must never mask the real error
            warnings.warn(f"[SessionEnd] error during session teardown: {error}", stacklevel=2)

    def _snapshot_session_usage(self) -> Dict[str, Any]:
        """Materialize the running session aggregate as a fresh
        `SessionUsageTotals` dict. `cost` is present only when at least one
        response reported it (a summed `0` from cost-less responses would read
        as "free" rather than "unknown").

        Single source of truth for both `SessionEnd.total_usage` and the
        public `get_usage()` accessor, so the two cannot drift.
        """
        totals: Dict[str, Any] = {
            "model_calls": self._session_usage["model_calls"],
            "input_tokens": self._session_usage["input_tokens"],
            "output_tokens": self._session_usage["output_tokens"],
            "total_tokens": self._session_usage["total_tokens"],
            "cached_tokens": self._session_usage["cached_tokens"],
            "reasoning_tokens": self._session_usage["reasoning_tokens"],
        }
        if self._session_usage["has_cost"]:
            totals["cost"] = self._session_usage["cost"]
        return totals

    async def _emit_post_model_call(self, response: Any, started_at: float, turn_type: str, turn_number: int) -> None:
        # Accumulation runs unconditionally -- before the hooks short-circuit --
        # because `get_usage()` surfaces these totals to callers who configured
        # no hooks at all. Only the hook emit is gated on a HooksManager.
        usage = _extract_model_call_usage(get_field(response, "usage"))
        self._session_usage["model_calls"] += 1
        if usage:
            self._session_usage["input_tokens"] += usage["input_tokens"]
            self._session_usage["output_tokens"] += usage["output_tokens"]
            self._session_usage["total_tokens"] += usage["total_tokens"]
            self._session_usage["cached_tokens"] += usage["cached_tokens"]
            self._session_usage["reasoning_tokens"] += usage["reasoning_tokens"]
            if usage.get("cost") is not None:
                self._session_usage["cost"] += usage["cost"]
                self._session_usage["has_cost"] = True
        if not self._hooks:
            return
        payload = {
            "session_id": self._session_id,
            "response_id": get_field(response, "id", ""),
            "model": get_field(response, "model", "") or "",
            "duration_ms": (time.monotonic() - started_at) * 1000,
            "turn_type": turn_type,
            "turn_number": turn_number,
        }
        if usage:
            payload["usage"] = usage
        await self._hooks.emit("PostModelCall", payload, session_id=self._session_id)

    async def _emit_permission_request(self, call: ParsedToolCall, tools: Sequence[Tool]) -> Tuple[str, Optional[str]]:
        if not self._hooks:
            return "ask_user", None
        if isinstance(call.arguments, str):
            # Raw-string arguments mean the model produced invalid JSON. Fail
            # closed (fall through to the human approval flow).
            return "ask_user", None

        tool = next(
            (t for t in tools if is_client_tool(t) and get_tool_function(t).get("name") == call.name),
            None,
        )
        require_approval = get_tool_function(tool).get("require_approval") if tool else None
        if callable(require_approval) or self.options.get("require_approval"):
            risk_level = "high"
        elif require_approval is True:
            risk_level = "medium"
        else:
            risk_level = "low"

        tool_input = (
            _tool_input_for_hooks(tool, call.arguments)
            if tool is not None
            else (call.arguments if isinstance(call.arguments, dict) else {})
        )
        emitted = await self._hooks.emit(
            "PermissionRequest",
            {
                "tool_name": call.name,
                "tool_input": tool_input,
                "risk_level": risk_level,
            },
            tool_name=call.name,
            session_id=self._session_id,
        )
        if not emitted.results:
            return "ask_user", None
        last = emitted.results[-1]
        return last.get("decision", "ask_user"), last.get("reason")

    async def _maybe_run_user_prompt_submit(self, input_value: Any) -> Any:
        if not self._hooks or input_value is None:
            return input_value

        if isinstance(input_value, str):
            prompt = input_value
            emitted = await self._hooks.emit("UserPromptSubmit", {"prompt": prompt}, session_id=self._session_id)
            if emitted.blocked:
                reject = next((r.get("reject") for r in emitted.results if r.get("reject")), None)
                raise ValueError(reject if isinstance(reject, str) else "Prompt rejected by hook")
            if emitted.mutated:
                return emitted.final_payload.get("prompt", prompt)
            return input_value

        if isinstance(input_value, list):
            target_index = _find_latest_user_prompt_index(input_value)
            if target_index == -1:
                return input_value
            extracted = _extract_user_message_prompt(input_value[target_index])
            if extracted is None:
                return input_value
            emitted = await self._hooks.emit("UserPromptSubmit", {"prompt": extracted}, session_id=self._session_id)
            if emitted.blocked:
                reject = next((r.get("reject") for r in emitted.results if r.get("reject")), None)
                raise ValueError(reject if isinstance(reject, str) else "Prompt rejected by hook")
            if not emitted.mutated:
                return input_value
            mutated_prompt = emitted.final_payload.get("prompt", extracted)
            new_items = list(input_value)
            new_items[target_index] = _replace_user_message_prompt(new_items[target_index], mutated_prompt)
            return new_items

        single_prompt = _extract_user_message_prompt(input_value)
        if single_prompt is not None:
            emitted = await self._hooks.emit("UserPromptSubmit", {"prompt": single_prompt}, session_id=self._session_id)
            if emitted.blocked:
                reject = next((r.get("reject") for r in emitted.results if r.get("reject")), None)
                raise ValueError(reject if isinstance(reject, str) else "Prompt rejected by hook")
            if not emitted.mutated:
                return input_value
            mutated_prompt = emitted.final_payload.get("prompt", single_prompt)
            return _replace_user_message_prompt(input_value, mutated_prompt)

        return input_value

    async def _inject_append_prompt_message(self, prompt: str, current_request: Dict[str, Any]) -> None:
        injected = {"role": "user", "content": prompt}
        if self._state is not None:
            next_messages = append_to_messages(self._state.messages, [injected])
            self._state = update_state(self._state, {"messages": next_messages})
            if self.options.get("state") is not None:
                await self._save_state()
        current_input = current_request.get("input")
        if isinstance(current_input, list):
            current_input.append(injected)
        elif current_input:
            current_request["input"] = [{"role": "user", "content": current_input}, injected]
        else:
            current_request["input"] = [injected]

    async def _run_stop_hook(self, force_resume_count: int, current_request: Dict[str, Any]) -> str:
        """Emit the Stop hook when a stop_when condition halts the loop.
        Returns "resume" when the loop should continue, "stop" otherwise."""
        if not self._hooks:
            return "stop"
        emitted = await self._hooks.emit("Stop", {"reason": "max_turns"}, session_id=self._session_id)
        should_force_resume = any(r.get("force_resume") is True for r in emitted.results)
        append_prompt = "\n".join(
            r.get("append_prompt")
            for r in emitted.results
            if isinstance(r.get("append_prompt"), str) and r.get("append_prompt")
        )
        if append_prompt:
            await self._inject_append_prompt_message(append_prompt, current_request)
        if not should_force_resume:
            return "stop"
        if force_resume_count >= _MAX_FORCE_RESUME_OVERRIDES:
            warnings.warn(
                f"[Stop hook] force_resume honored {_MAX_FORCE_RESUME_OVERRIDES} times without new "
                "progress; stopping to prevent an infinite loop.",
                stacklevel=2,
            )
            return "stop"
        return "resume"

    # -- tool execution ----------------------------------------------------

    def _find_tool(self, name: str, tools: Sequence[Tool]) -> Optional[Tool]:
        return next((t for t in tools if is_client_tool(t) and get_tool_function(t).get("name") == name), None)

    async def _emit_pre_tool_use(self, tool: Tool, call: ParsedToolCall) -> Tuple[Optional[str], ParsedToolCall]:
        """Emit PreToolUse with schema-parsed arguments and re-validate any mutation."""
        assert self._hooks is not None
        original_input = _tool_input_for_hooks(tool, call.arguments)
        pre = await self._hooks.emit(
            "PreToolUse",
            {"tool_name": call.name, "tool_input": original_input},
            tool_name=call.name,
            session_id=self._session_id,
            normalize_payload=lambda payload: {
                **payload,
                "tool_input": _tool_input_for_hooks(tool, payload.get("tool_input")),
            },
        )
        if pre.blocked:
            block = next((r.get("block") for r in pre.results if r.get("block")), None)
            reason = block if isinstance(block, str) else "Blocked by PreToolUse hook"
            return reason, call
        if pre.mutated:
            mutated_inputs = [r["mutated_input"] for r in pre.results if r.get("mutated_input") is not None]
            raw_mutated = mutated_inputs[-1] if mutated_inputs else pre.final_payload.get("tool_input")
            revalidated = _revalidate_mutated_arguments(tool, raw_mutated)
            return None, dataclasses.replace(call, arguments=revalidated)
        return None, call

    async def _run_tool_with_hooks(
        self, tool: Tool, call: ParsedToolCall, context: Mapping[str, Any]
    ) -> Dict[str, Any]:
        """Execute a single tool and emit the PreToolUse/PostToolUse/
        PostToolUseFailure lifecycle hooks around it.

        Returns a tagged outcome:
        - `{"type": "parse_error", "call", "error_message"}` -- the model
          produced invalid JSON for this call's arguments. No hooks fire.
        - `{"type": "hook_blocked", "call", "reason"}` -- PreToolUse blocked
          the call.
        - `{"type": "execution", "call", "result"}` -- the tool ran (or
          paused, if `result` is `None` for a HITL tool). `call` reflects any
          `mutated_input` piped by PreToolUse.
        """
        if isinstance(call.arguments, str):
            error_message = (
                f'Failed to parse tool call arguments for "{call.name}": The model provided invalid JSON. '
                f'Raw arguments received: "{call.arguments}". '
                "Please provide valid JSON arguments for this tool call."
            )
            return {"type": "parse_error", "call": call, "error_message": error_message}

        effective_call = call
        if self._hooks and call.pre_tool_use_applied is not True:
            blocked_reason, effective_call = await self._emit_pre_tool_use(tool, call)
            if blocked_reason is not None:
                return {"type": "hook_blocked", "call": call, "reason": blocked_reason}

        started = time.monotonic()
        result = await execute_tool(
            tool,
            effective_call,
            context,
            self._record_preliminary,
            self._context_store,
            self.options.get("shared_context_schema"),
        )
        duration_ms = (time.monotonic() - started) * 1000

        if self._hooks and result is not None:
            tool_input = _tool_input_for_hooks(tool, effective_call.arguments)
            if result.get("error") is not None:
                await self._hooks.emit(
                    "PostToolUseFailure",
                    {"tool_name": effective_call.name, "tool_input": tool_input, "error": str(result["error"])},
                    tool_name=effective_call.name,
                    session_id=self._session_id,
                )
            else:
                await self._hooks.emit(
                    "PostToolUse",
                    {
                        "tool_name": effective_call.name,
                        "tool_input": tool_input,
                        "tool_output": result.get("result"),
                        "duration_ms": duration_ms,
                    },
                    tool_name=effective_call.name,
                    session_id=self._session_id,
                )

        return {"type": "execution", "call": effective_call, "result": result}

    async def _prepare_tool_calls_for_approval(
        self,
        calls: Sequence[ParsedToolCall],
        tools: Sequence[Tool],
    ) -> Tuple[List[ParsedToolCall], List[UnsentToolResult]]:
        """Apply PreToolUse once before approval classification."""
        prepared: List[ParsedToolCall] = []
        blocked: List[UnsentToolResult] = []
        for call in calls:
            tool = self._find_tool(call.name, tools)
            if (
                not self._hooks
                or call.pre_tool_use_applied is True
                or isinstance(call.arguments, str)
                or not tool
                or not is_auto_resolvable_tool(tool)
            ):
                prepared.append(call)
                continue

            blocked_reason, effective_call = await self._emit_pre_tool_use(tool, call)
            if blocked_reason is not None:
                blocked.append(create_rejected_result(call.id, call.name, blocked_reason))
                continue

            prepared.append(dataclasses.replace(effective_call, pre_tool_use_applied=True))

        return prepared, blocked

    async def _resolve_approval_gate(
        self,
        calls: Sequence[ParsedToolCall],
        tools: Sequence[Tool],
        turn_context: Mapping[str, Any],
    ) -> Tuple[List[ParsedToolCall], List[ParsedToolCall], List[UnsentToolResult]]:
        """Return pending calls, executable calls, and resolved rejection results."""
        prepared, resolved_results = await self._prepare_tool_calls_for_approval(calls, tools)
        partition = await partition_tool_calls(
            prepared,
            tools,
            turn_context,
            self.options.get("require_approval"),
        )
        needs_approval = list(partition["requires_approval"])
        pending: List[ParsedToolCall] = []
        allowed_occurrences: set[int] = set()
        denied_occurrences: set[int] = set()

        if needs_approval and self._hooks:
            for call in needs_approval:
                decision, reason = await self._emit_permission_request(call, tools)
                if decision == "allow":
                    allowed_occurrences.add(id(call))
                elif decision == "deny":
                    denied_occurrences.add(id(call))
                    resolved_results.append(
                        create_rejected_result(call.id, call.name, reason or "Denied by PermissionRequest hook")
                    )
                else:
                    pending.append(call)
        else:
            pending.extend(needs_approval)

        pending_occurrences = {id(call) for call in pending}
        auto_execute_occurrences = {id(call) for call in partition["auto_execute"]}
        executable = [
            call
            for call in prepared
            if id(call) not in pending_occurrences
            and id(call) not in denied_occurrences
            and (id(call) in allowed_occurrences or id(call) in auto_execute_occurrences)
        ]
        return pending, executable, resolved_results

    async def _execute_calls_to_unsent_results(
        self,
        calls: Sequence[ParsedToolCall],
        tools: Sequence[Tool],
        turn_context: Mapping[str, Any],
    ) -> List[UnsentToolResult]:
        """Execute and persist auto-resolvable calls before an approval pause."""
        results: List[UnsentToolResult] = []
        for call in calls:
            tool = self._find_tool(call.name, tools)
            if not tool or not is_auto_resolvable_tool(tool):
                continue
            outcome = await self._run_tool_with_hooks(tool, call, {**turn_context, "tool_call": call})
            if outcome["type"] == "parse_error":
                results.append(create_rejected_result(call.id, call.name, outcome["error_message"]))
            elif outcome["type"] == "hook_blocked":
                results.append(create_rejected_result(call.id, call.name, outcome["reason"]))
            elif outcome["result"] is None:
                # HITL tools cannot produce an unsent result until resumed.
                continue
            elif outcome["result"].get("error") is not None:
                results.append(create_rejected_result(call.id, call.name, str(outcome["result"]["error"])))
            else:
                effective_call = outcome["call"]
                _, model_output = await self._model_output_value(effective_call, tool, outcome["result"].get("result"))
                results.append(create_unsent_result(effective_call.id, effective_call.name, model_output))
        return results

    async def _record_preliminary(self, call_id: str, value: Any) -> None:
        await self._append_event(
            {
                "type": "tool.preliminary_result",
                "toolCallId": call_id,
                "tool_call_id": call_id,
                "result": value,
                "timestamp": _now_ms(),
            }
        )

    async def _model_output_value(self, call: ParsedToolCall, tool: Tool, value: Any) -> Tuple[bool, Any]:
        """Apply `to_model_output` to a successful result. Returns
        `(is_content, value)`: a content array to send as-is, or a value to
        JSON-encode."""
        converter = get_tool_function(tool).get("to_model_output")
        if not converter:
            return False, value
        converted = await maybe_await(converter({"output": value, "input": parsed_tool_input(tool, call.arguments)}))
        if isinstance(converted, Mapping) and converted.get("type") == "content":
            return True, converted.get("value", [])
        if isinstance(converted, Mapping) and converted.get("type") == "json":
            return False, converted.get("value")
        return False, value

    async def _tool_result_to_output(
        self, call: ParsedToolCall, tool: Tool, result: Mapping[str, Any]
    ) -> Dict[str, Any]:
        if result.get("error") is not None:
            output: Any = json_dumps({"error": str(result["error"])})
        else:
            is_content, value = await self._model_output_value(call, tool, result.get("result"))
            output = value if is_content else json_dumps(value)
        return {"type": "function_call_output", "id": f"output_{call.id}", "callId": call.id, "output": output}

    def _rejected_output(self, call_id: str, reason: str) -> Dict[str, Any]:
        return {
            "type": "function_call_output",
            "id": f"output_{call_id}",
            "callId": call_id,
            "output": json_dumps({"error": reason}),
        }

    # -- the main loop -----------------------------------------------------

    async def _run(self) -> Any:
        session_end_reason = "complete"
        hooks = self._hooks
        try:
            await self._load_state()
            self._session_id = self._state.id if self._state is not None else generate_conversation_id()

            tools: Sequence[Tool] = self.options.get("tools") or []
            await self._emit_session_start(tools)

            request = await resolve_async_functions(self.options["request"], {"number_of_turns": 0})
            request["stream"] = True
            base_input = request.get("input")

            if hooks and base_input is not None:
                base_input = await self._maybe_run_user_prompt_submit(base_input)
                request["input"] = base_input

            historical_input = normalize_input_to_array(self._state.messages) if self._state is not None else []
            fresh_input = normalize_input_to_array(base_input)
            if self.options.get("context") is not None:
                resolved_context = await resolve_context(self.options.get("context"), {"number_of_turns": 0})
                self._context_store = ToolContextStore(resolved_context)
            if tools and fresh_input:
                historical_function_calls = [
                    item for item in historical_input if get_field(item, "type") == "function_call"
                ]
                synthetic_input = [*historical_function_calls, *fresh_input]
                hooked_input = await apply_on_response_received_hooks(
                    synthetic_input,
                    tools,
                    {"number_of_turns": 0},
                    self._context_store,
                    self.options.get("shared_context_schema"),
                )
                hooked_array = normalize_input_to_array(hooked_input)
                fresh_input = hooked_array[len(historical_function_calls) :]
            if self._state is not None:
                request["input"] = append_to_messages(historical_input, fresh_input)
                if not (
                    self._state.pending_tool_calls
                    and (self.options.get("approve_tool_calls") or self.options.get("reject_tool_calls"))
                ):
                    self._fresh_items_for_state = list(fresh_input)
            elif fresh_input:
                request["input"] = fresh_input

            self._configured_tool_choice = _request_tool_choice(request)
            # A forced choice consumed before a pause stays relaxed on the
            # resumed run's first request (persisted in state).
            current_request = (
                self._apply_tool_choice_policy(request)
                if self._consumed_forced_tool_choice_key is not None
                else request
            )
            is_resume_turn = self._resuming_from_client_tools
            if (
                self._state is not None
                and self._state.pending_tool_calls
                and (self.options.get("approve_tool_calls") or self.options.get("reject_tool_calls"))
            ):
                current_request = await self._build_resume_request(current_request)
                is_resume_turn = True

            final_response = None
            force_resume_count = 0
            pending_final_directive = False

            for turn_number in range(_MAX_TURNS):
                if self.options.get("on_turn_start"):
                    await maybe_await(self.options["on_turn_start"]({"number_of_turns": turn_number}))
                await self._append_event(
                    {
                        "type": "turn.start",
                        "turnNumber": turn_number,
                        "turn_number": turn_number,
                        "timestamp": _now_ms(),
                    }
                )
                if turn_number == 0:
                    turn_type = "resume" if is_resume_turn else "initial"
                elif pending_final_directive:
                    turn_type = "final"
                else:
                    turn_type = "tool_round"
                pending_final_directive = False

                response = await self._send_and_track(current_request, turn_type, turn_number)
                await self._append_event(
                    {
                        "type": "turn.end",
                        "turnNumber": turn_number,
                        "turn_number": turn_number,
                        "timestamp": _now_ms(),
                    }
                )
                if self.options.get("on_turn_end"):
                    await maybe_await(self.options["on_turn_end"]({"number_of_turns": turn_number}, response))
                calls = extract_tool_calls_from_response(response)
                if calls:
                    self._commit_tool_choice_dispatch(current_request)
                self._tool_calls.extend(calls)
                final_response = response
                await self._save_response_to_state(response)
                text = extract_text_from_response(response)
                step = StepResult(
                    step_type="initial" if turn_number == 0 else "continue",
                    text=text,
                    tool_calls=calls,
                    tool_results=[],
                    response=response,
                    usage=get_field(response, "usage"),
                )
                self._steps.append(step)
                if not calls or not tools:
                    await self._save_state(status="complete")
                    break

                stop_when = self.options.get("stop_when")
                stop_conditions = list(stop_when) if isinstance(stop_when, list) else ([stop_when] if stop_when else [])
                stopped_by_stop_when = False
                while stop_conditions and await is_stop_condition_met(stop_conditions, self._steps):
                    stop_decision = await self._run_stop_hook(force_resume_count, current_request)
                    if stop_decision == "resume":
                        # Zero-cost retry: re-check the stop condition against
                        # the SAME already-fetched response/steps -- no new
                        # model request. Bare force_resume alone typically
                        # doesn't change anything the condition inspects, so
                        # this burns through the consecutive-override cap
                        # quickly unless append_prompt (injected above) or
                        # external state changes what the condition sees.
                        force_resume_count += 1
                        continue
                    session_end_reason = "max_turns"
                    stopped_by_stop_when = True
                    break

                if stopped_by_stop_when:
                    allow_final_response = self.options.get("allow_final_response")
                    final_response_enabled = allow_final_response is not False
                    resolvable_pending = [c for c in calls if self._call_is_auto_resolvable(c, tools)]
                    if not final_response_enabled and turn_number == 0 and resolvable_pending:
                        # Upstream runs the approval check on the first response
                        # even when stop_when is already met: an approval-gated
                        # call still pauses, but with allow_final_response=False
                        # its auto-executable siblings must NOT run -- they are
                        # recorded as skipped so the resume turn stays well-formed.
                        if await self._pause_for_approval_skipping_siblings(calls, tools, current_request):
                            self._final_response = final_response
                            return final_response
                    if final_response_enabled and resolvable_pending:
                        self._assert_unique_call_ids(calls, tools)
                        turn_context = {"number_of_turns": turn_number + 1, "turn_request": current_request}
                        requires_approval, executable_calls, gate_results = await self._resolve_approval_gate(
                            calls, tools, turn_context
                        )
                        if requires_approval:
                            if self.options.get("state") is None:
                                names = ", ".join(call.name for call in requires_approval)
                                raise ValueError(
                                    f"Tool(s) require approval but no state accessor is configured: {names}"
                                )
                            gate_results.extend(
                                await self._execute_calls_to_unsent_results(executable_calls, tools, turn_context)
                            )
                            await self._save_state(
                                pending_tool_calls=requires_approval,
                                unsent_tool_results=gate_results or None,
                                status="awaiting_approval",
                            )
                            self._final_response = final_response
                            return final_response

                        final_outputs: List[Any] = unsent_results_to_api_format(gate_results)
                        resolved_gate_ids = {result.call_id for result in gate_results}
                        for call in executable_calls:
                            if call.id in resolved_gate_ids:
                                continue
                            matching_tool = self._find_tool(call.name, tools)
                            if matching_tool and is_auto_resolvable_tool(matching_tool):
                                outcome = await self._run_tool_with_hooks(matching_tool, call, turn_context)
                                if outcome["type"] == "parse_error":
                                    final_outputs.append(self._rejected_output(call.id, outcome["error_message"]))
                                elif outcome["type"] == "hook_blocked":
                                    final_outputs.append(self._rejected_output(call.id, outcome["reason"]))
                                else:
                                    result = outcome["result"]
                                    if result is not None:
                                        output = await self._tool_result_to_output(
                                            outcome["call"], matching_tool, result
                                        )
                                        final_outputs.append(output)
                                        self._tool_outputs.append(output)
                                        await self._append_event(
                                            {
                                                "type": "tool.call_output",
                                                "output": output,
                                                "timestamp": _now_ms(),
                                            }
                                        )
                            else:
                                final_outputs.append(
                                    {
                                        "type": "function_call_output",
                                        "id": f"output_{call.id}",
                                        "callId": call.id,
                                        "output": "Tool execution skipped: step limit reached.",
                                    }
                                )
                        await self._save_tool_outputs_to_state(final_outputs)
                        current_request = self._build_final_request(
                            current_request, response, final_outputs, allow_final_response
                        )
                        pending_final_directive = True
                        continue
                    break

                self._assert_unique_call_ids(calls, tools)
                turn_context = {"number_of_turns": turn_number + 1, "turn_request": current_request}
                requires_approval, executable_calls, hook_resolved_unsent = await self._resolve_approval_gate(
                    calls,
                    tools,
                    turn_context,
                )

                if requires_approval:
                    if self.options.get("state") is None:
                        names = ", ".join(call.name for call in requires_approval)
                        raise ValueError(f"Tool(s) require approval but no state accessor is configured: {names}")
                    hook_resolved_unsent.extend(
                        await self._execute_calls_to_unsent_results(executable_calls, tools, turn_context)
                    )
                    save_kwargs: Dict[str, Any] = {
                        "pending_tool_calls": requires_approval,
                        "status": "awaiting_approval",
                    }
                    if hook_resolved_unsent:
                        save_kwargs["unsent_tool_results"] = hook_resolved_unsent
                    await self._save_state(**save_kwargs)
                    self._final_response = final_response
                    return final_response

                outputs: List[Any] = unsent_results_to_api_format(hook_resolved_unsent) if hook_resolved_unsent else []
                paused: List[ParsedToolCall] = []
                # Calls whose tool body ran without error; only these may drive next_turn_params.
                executed_calls: List[ParsedToolCall] = []
                for call in executable_calls:
                    tool = self._find_tool(call.name, tools)
                    if not tool or not is_auto_resolvable_tool(tool):
                        continue
                    turn_context = {
                        "number_of_turns": turn_number + 1,
                        "tool_call": call,
                        "turn_request": current_request,
                    }
                    outcome = await self._run_tool_with_hooks(tool, call, turn_context)
                    if outcome["type"] == "parse_error":
                        await self._append_event(
                            {
                                "type": "tool.result",
                                "toolCallId": call.id,
                                "tool_call_id": call.id,
                                "source": "mcp" if is_mcp_tool(tool) else "client",
                                "result": {"error": outcome["error_message"]},
                                "timestamp": _now_ms(),
                            }
                        )
                        output = self._rejected_output(call.id, outcome["error_message"])
                        outputs.append(output)
                        self._tool_outputs.append(output)
                        await self._append_event({"type": "tool.call_output", "output": output, "timestamp": _now_ms()})
                        continue
                    if outcome["type"] == "hook_blocked":
                        output = self._rejected_output(call.id, outcome["reason"])
                        outputs.append(output)
                        self._tool_outputs.append(output)
                        await self._append_event({"type": "tool.call_output", "output": output, "timestamp": _now_ms()})
                        continue

                    effective_call = outcome["call"]
                    result = outcome["result"]
                    if result is None:
                        paused.append(call)
                        continue
                    await self._append_event(
                        {
                            "type": "tool.result",
                            "toolCallId": call.id,
                            "tool_call_id": call.id,
                            "source": result.get("source", "mcp" if is_mcp_tool(tool) else "client"),
                            "result": {"error": str(result["error"])}
                            if result.get("error") is not None
                            else result.get("result"),
                            "preliminaryResults": result.get("preliminary_results"),
                            "preliminary_results": result.get("preliminary_results"),
                            "timestamp": _now_ms(),
                        }
                    )
                    output = await self._tool_result_to_output(effective_call, tool, result)
                    outputs.append(output)
                    if result.get("error") is None:
                        executed_calls.append(effective_call)
                    self._tool_outputs.append(output)
                    await self._append_event({"type": "tool.call_output", "output": output, "timestamp": _now_ms()})
                    step.tool_results.append(result)

                if paused:
                    await self._save_tool_outputs_to_state(outputs)
                    await self._save_state(pending_tool_calls=paused, status="awaiting_hitl")
                    self._final_response = final_response
                    return final_response

                await self._save_tool_outputs_to_state(outputs)

                resolved_ids = {get_field(o, "callId") for o in outputs}
                unresolved_calls = [c for c in calls if c.id not in resolved_ids]
                if unresolved_calls:
                    await self._persist_client_tools_pause(response, unresolved_calls)
                    return final_response

                if not outputs:
                    break
                self._all_tool_rounds += 1
                force_resume_count = 0
                next_params = await execute_next_turn_params_functions(executed_calls, tools, current_request)
                if next_params:
                    if "tool_choice" in next_params or "toolChoice" in next_params:
                        # A tool-computed tool_choice becomes the new caller-level
                        # policy, not a one-turn override (upstream #114).
                        camel_choice = next_params.pop("toolChoice", None)
                        self._configured_tool_choice = next_params.pop("tool_choice", camel_choice)
                    current_request = apply_next_turn_params_to_request(current_request, next_params)
                current_request = self._build_followup_request(current_request, response, outputs)
            else:
                raise RuntimeError("call_model exceeded the 20-turn safety limit")

            # Tolerate an empty final response after at least one completed
            # tool round (mini-class models intermittently return an empty
            # final turn after the tool call was the answer): retry once,
            # then accept the empty output rather than reporting failure --
            # unless strict_final_response opts back into the legacy throw.
            can_tolerate_empty = self._all_tool_rounds > 0 and self.options.get("strict_final_response") is not True
            output = get_field(final_response, "output")
            is_empty_output = isinstance(output, list) and len(output) == 0
            if can_tolerate_empty and is_empty_output:
                retry_turn_number = self._all_tool_rounds + 1
                final_response = await self._retry_current_request(current_request, retry_turn_number)
                await self._save_response_to_state(final_response)
                output = get_field(final_response, "output")
                is_empty_output = isinstance(output, list) and len(output) == 0

            allow_empty_output = can_tolerate_empty and is_empty_output
            self._validate_final_response(final_response, allow_empty_output)
            self._final_response = final_response
            await self._save_state(status="complete")
            return final_response
        except Exception:
            session_end_reason = "error"
            raise
        finally:
            try:
                await self._emit_session_end(session_end_reason)
                if hooks:
                    await hooks.drain()
            except Exception as error:  # noqa: BLE001 - teardown must never mask the real error
                warnings.warn(f"[SessionEnd] error during session teardown: {error}", stacklevel=2)
            async with self._condition:
                self._run_done = True
                self._condition.notify_all()

    async def _pause_for_approval_skipping_siblings(
        self, calls: Sequence[ParsedToolCall], tools: Sequence[Tool], current_request: Mapping[str, Any]
    ) -> bool:
        """Pause at the approval gate without executing any call.

        Returns True when the turn paused as `awaiting_approval`; False when no
        call needs approval (the caller then ends the run as a stop_when exit).
        """
        self._assert_unique_call_ids(calls, tools)
        turn_context = {"number_of_turns": 1, "turn_request": current_request}
        requires_approval, executable_calls, gate_results = await self._resolve_approval_gate(
            calls, tools, turn_context
        )
        if not requires_approval:
            return False
        if self.options.get("state") is None:
            names = ", ".join(call.name for call in requires_approval)
            raise ValueError(f"Tool(s) require approval but no state accessor is configured: {names}")
        resolved_ids = {result.call_id for result in gate_results}
        skipped = [
            create_rejected_result(call.id, call.name, "Tool execution skipped: stop condition met")
            for call in executable_calls
            if call.id not in resolved_ids
        ]
        unsent = [*skipped, *gate_results]
        await self._save_state(
            pending_tool_calls=list(requires_approval),
            unsent_tool_results=unsent or None,
            status="awaiting_approval",
        )
        return True

    def _call_is_auto_resolvable(self, call: ParsedToolCall, tools: Sequence[Tool]) -> bool:
        tool = self._find_tool(call.name, tools)
        return bool(tool and is_auto_resolvable_tool(tool))

    def _assert_unique_call_ids(self, calls: Sequence[ParsedToolCall], tools: Sequence[Tool]) -> None:
        """Refuse a batch the loop would execute when two calls share a `call_id`.

        Approvals, rejections and tool outputs are all matched to calls by that
        id, so a repeated id would let one decision apply to a different call.
        The batch runs nothing. Batches with no executable calls are left to the
        caller, who owns correlation for manual tools.
        """
        if not any(self._call_is_auto_resolvable(call, tools) for call in calls):
            return
        seen: set[str] = set()
        for call in calls:
            if call.id in seen:
                raise ValueError(
                    f'Response contains more than one function_call with call_id "{call.id}"; '
                    "refusing to execute the batch because tool outputs are matched to calls by call_id."
                )
            seen.add(call.id)

    async def _build_resume_request(self, request: Mapping[str, Any]) -> Dict[str, Any]:
        self._fresh_items_for_state = []
        approved = set(self.options.get("approve_tool_calls") or [])
        rejected = set(self.options.get("reject_tool_calls") or [])
        outputs: List[Any] = []
        if self._state is not None and self._state.unsent_tool_results:
            outputs.extend(unsent_results_to_api_format(self._state.unsent_tool_results))
        pending: List[ParsedToolCall] = self._state.pending_tool_calls if self._state is not None else []
        unsent_ids = [result.call_id for result in (self._state.unsent_tool_results or [])] if self._state else []
        seen_ids: set[str] = set(unsent_ids)
        for call in pending or []:
            if call.id in seen_ids:
                raise ValueError(
                    f'Saved state has more than one tool call with call_id "{call.id}"; '
                    "refusing to resume because approvals are matched to calls by call_id."
                )
            seen_ids.add(call.id)
        for call in pending or []:
            tool = self._find_tool(call.name, self.options.get("tools") or [])
            if call.id in rejected:
                outputs.append(self._rejected_output(call.id, "Tool call rejected by user"))
            elif call.id in approved and tool and is_auto_resolvable_tool(tool):
                turn_context = {"number_of_turns": 0}
                outcome = await self._run_tool_with_hooks(tool, call, turn_context)
                if outcome["type"] == "parse_error":
                    outputs.append(self._rejected_output(call.id, outcome["error_message"]))
                elif outcome["type"] == "hook_blocked":
                    outputs.append(self._rejected_output(call.id, outcome["reason"]))
                elif outcome["result"] is not None:
                    outputs.append(await self._tool_result_to_output(outcome["call"], tool, outcome["result"]))
        updated_messages = append_to_messages(self._state.messages, outputs) if self._state is not None else outputs
        await self._save_state(
            messages=updated_messages,
            pending_tool_calls=None,
            unsent_tool_results=None,
            status="in_progress",
        )
        return {**dict(request), "input": updated_messages, "stream": True}

    async def _iter_events_live(self) -> AsyncIterator[Any]:
        self._ensure_task()
        index = 0
        while True:
            async with self._condition:
                while index >= len(self._events) and not self._run_done:
                    await self._condition.wait()
                if index < len(self._events):
                    event = self._events[index]
                    index += 1
                elif self._run_done:
                    break
                else:
                    continue
            yield event
        await self.get_response()

    def _build_followup_request(
        self,
        request: Mapping[str, Any],
        response: Any,
        outputs: Sequence[Any],
    ) -> Dict[str, Any]:
        output_items = get_field(response, "output", []) or []
        if not isinstance(output_items, list):
            output_items = [output_items]
        base_request = self._apply_tool_choice_policy(request)
        return {
            **base_request,
            "input": [*normalize_input_to_array(request.get("input")), *output_items, *outputs],
            "stream": True,
        }

    def _effective_tool_choice(self) -> Any:
        configured = self._configured_tool_choice
        key = _forced_tool_choice_key(configured)
        if key is not None and key == self._consumed_forced_tool_choice_key:
            return _relax_forced_tool_choice(configured)
        return configured

    def _commit_tool_choice_dispatch(self, dispatched_request: Mapping[str, Any]) -> None:
        """A response that called a tool was materialized: if it was dispatched
        under the caller's (policy-derived) choice, a forced choice is now
        consumed and an unforced one clears the consumed key. Engine overrides
        (`"none"` on the final turn / retry) never commit caller state."""
        dispatched = _request_tool_choice(dispatched_request)
        if json.dumps(dump(dispatched), sort_keys=True, default=str) != json.dumps(
            dump(self._effective_tool_choice()), sort_keys=True, default=str
        ):
            return
        self._consumed_forced_tool_choice_key = _forced_tool_choice_key(self._configured_tool_choice)

    def _apply_tool_choice_policy(self, request: Mapping[str, Any]) -> Dict[str, Any]:
        """Derive the caller-configured tool choice for a follow-up turn.

        A forced choice that was already consumed this run is relaxed (see
        `_relax_forced_tool_choice`); a different forced value re-arms. Engine
        overrides (`"none"` for the final turn / empty-final retry) are applied
        after this and still win.
        """
        updated = {k: v for k, v in request.items() if k not in {"tool_choice", "toolChoice"}}
        effective = self._effective_tool_choice()
        if effective is not None:
            updated["tool_choice"] = effective
        return updated

    def _build_final_request(
        self, request: Mapping[str, Any], response: Any, outputs: Sequence[Any], allow_final_response: Any
    ) -> Dict[str, Any]:
        new_request = self._build_followup_request(request, response, outputs)
        # Forbid tool calls without dropping the `tools` block: removing it
        # would invalidate the prompt-cache prefix.
        if new_request.get("tools") is not None:
            new_request["tool_choice"] = "none"
        directive = (
            DEFAULT_FINAL_RESPONSE_DIRECTIVE
            if allow_final_response is True or allow_final_response is None
            else allow_final_response
        )
        if isinstance(directive, str) and directive:
            new_request["input"] = [
                *normalize_input_to_array(new_request.get("input")),
                {"role": "user", "content": directive},
            ]
        return new_request

    async def _retry_current_request(self, current_request: Mapping[str, Any], turn_number: int) -> Any:
        """Re-send the current resolved request once, forcing `tool_choice:
        "none"` when tools are present so the retry coerces a text turn
        instead of a fresh (silently dropped) function call."""
        new_request = dict(current_request)
        if new_request.get("tools") is not None:
            new_request["tool_choice"] = "none"
        new_request["stream"] = True
        return await self._send_and_track(new_request, "retry", turn_number)

    # -- public streaming/result surface ------------------------------------

    async def get_response(self) -> Any:
        return await self._ensure_task()

    async def get_text(self) -> str:
        response = await self.get_response()
        return extract_text_from_response(response)

    async def get_text_stream(self) -> AsyncIterator[str]:
        self._ensure_task()
        yielded = False
        index = 0
        while True:
            async with self._condition:
                while index >= len(self._events) and not self._run_done:
                    await self._condition.wait()
                if index < len(self._events):
                    event = self._events[index]
                    index += 1
                elif self._run_done:
                    break
                else:
                    continue
            if get_field(event, "type") == "response.output_text.delta":
                yielded = True
                yield str(get_field(event, "delta", ""))
        await self.get_response()
        if not yielded:
            text = extract_text_from_response(self._final_response)
            if text:
                yield text

    async def get_reasoning_stream(self) -> AsyncIterator[str]:
        async for event in self._iter_events_live():
            if get_field(event, "type") == "response.reasoning_text.delta":
                yield str(get_field(event, "delta", ""))

    async def get_tool_stream(self) -> AsyncIterator[Dict[str, Any]]:
        async for event in self._iter_events_live():
            typ = get_field(event, "type")
            if typ == "response.function_call_arguments.delta":
                yield {"type": "delta", "content": get_field(event, "delta", "")}
            elif typ == "tool.preliminary_result":
                yield {
                    "type": "preliminary_result",
                    "toolCallId": get_field(event, "toolCallId"),
                    "tool_call_id": get_field(event, "tool_call_id", get_field(event, "toolCallId")),
                    "result": get_field(event, "result"),
                }
            elif typ == "tool.result":
                yield {
                    "type": "tool_result",
                    "toolCallId": get_field(event, "toolCallId"),
                    "tool_call_id": get_field(event, "tool_call_id", get_field(event, "toolCallId")),
                    "source": get_field(event, "source", "client"),
                    "result": get_field(event, "result"),
                    "preliminaryResults": get_field(event, "preliminaryResults"),
                    "preliminary_results": get_field(event, "preliminary_results"),
                }
            elif typ == "tool.call_output":
                yield {"type": "tool_call_output", "output": get_field(event, "output")}
            elif typ in {"turn.start", "turn.end"}:
                yield {
                    "type": typ,
                    "turnNumber": get_field(event, "turnNumber"),
                    "turn_number": get_field(event, "turn_number", get_field(event, "turnNumber")),
                    "timestamp": get_field(event, "timestamp"),
                }

    async def get_tool_calls_stream(self) -> AsyncIterator[ParsedToolCall]:
        seen_ids = set()
        names: Dict[str, str] = {}
        call_ids: Dict[str, str] = {}
        buffers: Dict[str, List[str]] = {}
        yielded_from_stream = False

        async for event in self._iter_events_live():
            typ = get_field(event, "type")
            if typ == "response.output_item.added":
                item = get_field(event, "item", {})
                if get_field(item, "type") == "function_call":
                    item_id = str(get_field(item, "id", get_field(item, "callId", "")))
                    names[item_id] = str(get_field(item, "name", ""))
                    call_ids[item_id] = str(get_field(item, "callId", get_field(item, "call_id", item_id)))
                    buffers.setdefault(item_id, [])
            elif typ == "response.function_call_arguments.delta":
                item_id = str(get_field(event, "itemId", get_field(event, "item_id", get_field(event, "callId", ""))))
                buffers.setdefault(item_id, []).append(str(get_field(event, "delta", "")))
            elif typ == "response.function_call_arguments.done":
                item_id = str(get_field(event, "itemId", get_field(event, "item_id", get_field(event, "callId", ""))))
                raw = get_field(event, "arguments", "".join(buffers.get(item_id, [])))
                try:
                    args = json.loads(raw) if isinstance(raw, str) else raw
                except json.JSONDecodeError:
                    args = raw
                call = ParsedToolCall(
                    id=call_ids.get(item_id, item_id),
                    name=names.get(item_id, str(get_field(event, "name", ""))),
                    arguments=args,
                )
                seen_ids.add(call.id)
                yielded_from_stream = True
                yield call

        for call in self._tool_calls:
            if call.id not in seen_ids and (not yielded_from_stream or call.id):
                yield call

    async def get_tool_calls(self) -> List[ParsedToolCall]:
        await self.get_response()
        return list(self._tool_calls)

    async def get_full_responses_stream(self) -> AsyncIterator[Any]:
        async for event in self._iter_events_live():
            yield event

    async def get_new_messages_stream(self) -> AsyncIterator[Any]:
        yielded = []
        yielded_call_ids = set()

        def should_yield(item: Any) -> bool:
            if get_field(item, "type") != "function_call":
                return True
            name = get_field(item, "name")
            call_id = get_field(item, "callId", get_field(item, "call_id", get_field(item, "id", None)))
            if call_id in yielded_call_ids:
                return False
            matching = next(
                (
                    candidate
                    for candidate in self.options.get("tools") or []
                    if is_client_tool(candidate) and get_tool_function(candidate).get("name") == name
                ),
                None,
            )
            if not matching or not is_manual_tool(matching):
                return False
            if call_id is not None:
                yielded_call_ids.add(call_id)
            return True

        async for event in self._iter_events_live():
            typ = get_field(event, "type")
            if typ == "tool.call_output":
                item = get_field(event, "output")
                yielded.append(item)
                yield item
            if typ == "response.output_item.done":
                item = get_field(event, "item")
                if should_yield(item):
                    yielded.append(item)
                    yield item
        for item in normalize_input_to_array(get_field(self._final_response, "output", [])):
            if item not in yielded and should_yield(item):
                yield item
        for output in self._tool_outputs:
            if output not in yielded:
                yield output

    async def get_items_stream(self) -> AsyncIterator[Any]:
        async for item in self.get_new_messages_stream():
            yield item

    async def get_context_updates(self) -> AsyncIterator[Dict[str, Any]]:
        await self.get_response()
        if self._context_store:
            yield self._context_store.get_snapshot()

    async def get_full_chat_stream(self) -> AsyncIterator[Dict[str, Any]]:
        async for delta in self.get_text_stream():
            yield {"type": "content.delta", "delta": delta}
        yield {"type": "message.complete", "response": await self.get_response()}

    async def requires_approval(self) -> bool:
        await self.get_response()
        state = self._state
        return bool(
            state
            and (
                state.status in {"awaiting_approval", "awaiting_hitl", "awaiting_client_tools"}
                or state.pending_tool_calls
            )
        )

    async def get_pending_tool_calls(self) -> List[ParsedToolCall]:
        await self.get_response()
        return list(self._state.pending_tool_calls or []) if self._state else []

    async def get_state(self) -> Any:
        await self.get_response()
        return self._state

    async def get_usage(self) -> Dict[str, Any]:
        """Aggregate token/cost usage across **every** model call this run made.

        Covers the initial request, each tool-round follow-up, the empty-final
        retry, the `allow_final_response` final turn, and approval-resume
        requests. Same `SessionUsageTotals` shape (and the same numbers) as the
        `SessionEnd` hook's `total_usage`: `model_calls`, `input_tokens`,
        `output_tokens`, `total_tokens`, `cached_tokens`, `reasoning_tokens`,
        plus `cost` only when the server reported cost for at least one call.

        `get_response()` returns only the **final** round's response, so in a
        multi-round tool loop the earlier generations' tokens are otherwise
        unreachable without a hook. This gates on run completion like
        `get_response()`. On a run that paused (approval / HITL / client tools)
        or failed, it returns the totals accrued so far -- `model_calls: 0`
        with zeroed tokens when no model call completed.

        Unlike `get_response()`, this never raises for a failed run: cost
        accounting usually runs in a `finally`/`except` where a second raise
        would mask the original error. Await `get_response()` to observe the
        failure itself.
        """
        try:
            await self._ensure_task()
        except asyncio.CancelledError:
            # Only swallow the run task's own cancellation; cancellation of the
            # caller must still propagate.
            if self._run_task is None or not self._run_task.cancelled():
                raise
            warnings.warn("[get_usage] run was cancelled; reporting totals accrued so far", stacklevel=2)
        except Exception as error:  # noqa: BLE001 - "never raises" contract, see docstring
            warnings.warn(f"[get_usage] run failed; reporting totals accrued so far: {error}", stacklevel=2)
        return self._snapshot_session_usage()

    def cancel(self) -> None:
        if self._run_task is not None:
            self._run_task.cancel()
