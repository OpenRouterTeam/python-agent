from __future__ import annotations

import asyncio
import dataclasses
import time
import warnings
from typing import (
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    Dict,
    FrozenSet,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from ._utils import (
    dump,
    get_field,
    is_async_iterable,
    json_dumps,
    json_loads_maybe,
    maybe_await,
    sdk_request_kwargs,
    set_field,
    to_snake,
    validate_schema,
)
from .async_params import has_async_functions, resolve_async_functions
from .async_tools import (
    TASK_RESULT_BOUNDARY,
    TASK_TOOL_NAME,
    AsyncToolRegistry,
    Semaphore,
    SettledToolTask,
    TaskToolInput,
    ToolTask,
    acquire_all,
    build_task_tool_stub,
    default_check_result,
    has_task_tool_name_collision,
    persisted_task_check_result,
    render_last_log,
    resolve_check_config,
)
from .cancellation import CancelSignal, RunAbortedError, abort_exception, link_signal
from .conversation_state import (
    append_to_messages,
    create_initial_state,
    create_rejected_result,
    create_unsent_result,
    extract_text_from_response as extract_all_text,
    generate_conversation_id,
    parsed_tool_input,
    partition_tool_calls,
    tool_requires_approval,
    unsent_results_to_api_format,
    update_state,
)
from .doom_loop import (
    DoomLoopCallRecord,
    DoomLoopMonitor,
    DoomLoopVerdict,
    LoopKeyResolution,
    canonicalize_key_material,
    resolve_doom_loop_option,
    resolve_loop_key_material,
)
from .next_turn_params import apply_next_turn_params_to_request, execute_next_turn_params_functions
from .stop_conditions import is_stop_condition_met
from .stream_transformers import (
    assert_streamed_tool_calls_match_response,
    build_tool_call_stream,
    extract_text_from_response,
    extract_tool_calls_from_response,
    items_stream_handlers,
    response_has_tool_calls,
    stream_termination_events,
)
from .tool_context import ToolContextStore, ToolExecutionExtras, resolve_context
from .tool_event_broadcaster import ToolEventBroadcaster
from .tool_executor import (
    AsyncToolInvocation,
    apply_on_response_received_hooks,
    compute_tool_fingerprint,
    execute_tool,
    find_tool_by_name,
    is_async_tool_invocation,
)
from .tool_types import (
    ConversationState,
    DeferredHandle,
    ParsedToolCall,
    PartialResponse,
    PendingAsyncTool,
    StepResult,
    Tool,
    UnsentToolResult,
    assert_unique_client_tool_names,
    get_tool_function,
    is_agent_tool,
    is_auto_resolvable_tool,
    is_client_tool,
    is_long_running_tool,
    is_manual_tool,
    is_mcp_tool,
    is_unified_tool,
    tool_has_approval_configured,
)
from .turn_context import normalize_input_to_array, output_to_input_items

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


def _tool_input_for_hooks(tool: Tool, arguments: Any) -> Dict[str, Any]:
    parsed = parsed_tool_input(tool, arguments)
    if isinstance(parsed, Mapping):
        return dict(parsed)
    return dict(arguments) if isinstance(arguments, Mapping) else {}


def _is_text_content_part(part: Any) -> bool:
    return get_field(part, "type") in {"input_text", "text"} and isinstance(get_field(part, "text"), str)


def _extract_user_message_prompt(value: Any) -> Optional[str]:
    if get_field(value, "role") != "user":
        return None
    content = get_field(value, "content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # An image-only message is still the latest prompt (""): judging an older one
        # instead would let it past a guard.
        return "\n".join(get_field(part, "text") for part in content if _is_text_content_part(part))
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
        if not replaced:
            new_parts.append({"type": "input_text", "text": mutated_prompt})
        return _update_field(item, "content", new_parts)
    return item


#: Pending call IDs listed in a "conversation is paused" error.
_MAX_PENDING_IDS_IN_ERROR = 10

_CLIENT_OUTPUT_TYPES = {"message", "reasoning", "function_call"}
#: Output-item fields that vary per invocation or hold the result, not the request.
_VOLATILE_SERVER_TOOL_FIELDS = {"id", "type", "status", "output", "result", "results", "error"}

_WEB_SEARCH_OUTPUT = frozenset({"web_search_call"})
#: Output item types of the server tools whose items are not named after the tool.
_SERVER_TOOL_OUTPUT_TYPES: Dict[str, FrozenSet[str]] = {
    "web_search": _WEB_SEARCH_OUTPUT,
    "web_search_2025_08_26": _WEB_SEARCH_OUTPUT,
    "web_search_preview": _WEB_SEARCH_OUTPUT,
    "web_search_preview_2025_03_11": _WEB_SEARCH_OUTPUT,
    # May arrive in either form.
    "openrouter:web_search": frozenset({"web_search_call", "openrouter:web_search"}),
    "file_search": frozenset({"file_search_call"}),
    "image_generation": frozenset({"image_generation_call"}),
    "openrouter:datetime": frozenset({"openrouter:datetime"}),
}

#: Returned by a deadline race when the deadline fired first.
_TIMED_OUT: Any = object()
_GRACE_ELAPSED: Any = object()


class ToolTimeoutError(Exception):
    """A tool execution exceeded its `timeout_ms`."""

    code = "tool_timeout"


def _call_id_of(item: Any) -> Any:
    return get_field(item, "callId", get_field(item, "call_id", get_field(item, "id")))


def _is_forced_tool_choice(choice: Any) -> bool:
    """Whether a tool choice requires this turn to call a tool."""
    if choice is None or isinstance(choice, str):
        return choice == "required"
    return get_field(choice, "type") != "allowed_tools" or get_field(choice, "mode") == "required"


def _relax_forced_tool_choice(choice: Any) -> Any:
    """Drop only the force: an `allowed_tools` allowlist keeps its tools with mode "auto"."""
    if not _is_forced_tool_choice(choice):
        return choice
    if get_field(choice, "type") == "allowed_tools":
        fields = choice.model_dump(by_alias=True, exclude_none=True) if hasattr(choice, "model_dump") else dict(choice)
        return {**fields, "mode": "auto"}
    return "auto"


def _forced_tool_choice_key(choice: Any) -> Optional[str]:
    return canonicalize_key_material(choice) if _is_forced_tool_choice(choice) else None


def _server_tool_identity(item: Any) -> Optional[Dict[str, Any]]:
    """What a server-tool output item says was asked, or None when it echoes nothing."""
    fields = item if isinstance(item, Mapping) else dump(item)
    if not isinstance(fields, Mapping):
        return None
    identity = {
        key: value for key, value in fields.items() if key not in _VOLATILE_SERVER_TOOL_FIELDS and value is not None
    }
    return identity or None


def _is_server_tool_item(item: Any) -> bool:
    kind = get_field(item, "type")
    return isinstance(kind, str) and kind not in _CLIENT_OUTPUT_TYPES and kind != "function_call_output"


@dataclasses.dataclass
class _Prepared:
    """PreToolUse outcome (or doom-loop block) parked between the approval gate and execution."""

    call: ParsedToolCall
    blocked_reason: Optional[str] = None
    mutated: bool = False


class _RunBinding:
    """Connects a call's run context to its `ToolTask`, which exists only once the call
    escapes the round. Logs, handlers, and transcripts set before that are buffered."""

    def __init__(self) -> None:
        self.task: Optional[ToolTask] = None
        self._logs: List[Any] = []
        self._handler: Optional[Callable[[Any], Any]] = None
        self._transcript: Any = None
        self._on_task_id: Optional[Callable[[str], Any]] = None

    def log(self, entry: Any) -> None:
        if self.task is None:
            self._logs.append(entry)
        else:
            self.task.append_log(entry, "text" if isinstance(entry, str) else "event")

    def on_message(self, handler: Callable[[Any], Any]) -> None:
        if self.task is None:
            self._handler = handler
        else:
            self.task.on_message(handler)

    def set_transcript_source(self, source: Any) -> None:
        if self.task is None:
            self._transcript = source
        else:
            self.task.transcript_source = source

    def on_task_id(self, callback: Callable[[str], Any]) -> None:
        self._on_task_id = callback

    def bind(self, task: ToolTask) -> None:
        self.task = task
        if self._on_task_id is not None:
            self._on_task_id(task.task_id)
        logs, self._logs = self._logs, []
        for entry in logs:
            self.log(entry)
        if self._handler is not None:
            task.on_message(self._handler)
        if self._transcript is not None:
            task.transcript_source = self._transcript

    def extras(self, tool: Tool) -> Dict[str, Callable[..., Any]]:
        extras: Dict[str, Callable[..., Any]] = {
            "log": self.log,
            "on_message": self.on_message,
            "set_transcript_source": self.set_transcript_source,
            "on_task_id": self.on_task_id,
        }
        if get_tool_function(tool).get("lifecycle") == "deferred":
            extras["defer"] = DeferredHandle
        return extras


@dataclasses.dataclass
class _TaskHandle:
    """The view of a task handed to `check["execute"]` as `turn_context["task"]`."""

    _task: ToolTask
    _registry: AsyncToolRegistry
    _max_transcript_chars: int

    @property
    def task_id(self) -> str:
        return self._task.task_id

    @property
    def tool_name(self) -> str:
        return self._task.tool_name

    @property
    def mode(self) -> str:
        return self._task.mode

    def status(self) -> str:
        return self._task.status

    def status_view(self) -> Dict[str, Any]:
        return self._task.to_status_view()

    def tail_logs(self, n: int) -> List[Any]:
        return self._task.tail_logs(n)

    def transcript(self, max_chars: Optional[int] = None) -> str:
        return self._task.render_transcript(max_chars if max_chars is not None else self._max_transcript_chars)

    def send(self, message: Any) -> None:
        self._task.send(message)

    def cancel(self, reason: Optional[str] = None) -> bool:
        return self._registry.cancel_task(self._task.task_id, reason)


@dataclasses.dataclass
class _Round:
    """What one tool round produced."""

    outputs: List[Dict[str, Any]] = dataclasses.field(default_factory=list)
    paused: List[ParsedToolCall] = dataclasses.field(default_factory=list)
    deferred: List[PendingAsyncTool] = dataclasses.field(default_factory=list)
    #: Calls whose body ran without error, with the input it ran on. Only these may
    #: drive `next_turn_params`.
    executed: List[ParsedToolCall] = dataclasses.field(default_factory=list)


class ModelResult:
    """One run, consumable in several ways at once. See the `get_*` methods."""

    def __init__(self, options: Mapping[str, Any]) -> None:
        self.options = dict(options)
        self._tools: List[Tool] = list(self.options.get("tools") or [])
        assert_unique_client_tool_names(self._tools)

        # A repeated ID must not run a gated tool twice, and an ID in both lists has no
        # safe meaning.
        self._approved = list(dict.fromkeys(self.options.get("approve_tool_calls") or []))
        self._rejected = list(dict.fromkeys(self.options.get("reject_tool_calls") or []))
        self._accessor = self.options.get("state")
        if (self._approved or self._rejected) and self._accessor is None:
            raise ValueError("approve_tool_calls and reject_tool_calls require a state accessor")
        conflicting = [call_id for call_id in self._approved if call_id in self._rejected]
        if conflicting:
            raise ValueError(
                f"Tool call IDs cannot be both approved and rejected: {', '.join(conflicting)}. "
                "Pass each pending call ID in exactly one of approve_tool_calls or reject_tool_calls."
            )

        self._init_task: Optional[asyncio.Task[None]] = None
        self._run_task: Optional[asyncio.Task[None]] = None
        self._broadcaster = ToolEventBroadcaster(self.options.get("stream_replay") or "full")
        self._initial_response: Any = None
        self._final_response: Any = None
        self._resolved_request: Optional[Dict[str, Any]] = None
        self._initial_request: Optional["asyncio.Task[Dict[str, Any]]"] = None
        self._rounds: List[Tuple[Any, StepResult]] = []
        # Whether the current response arrived as events; those that did not, by `turn.end` event.
        self._streamed = False
        self._unstreamed: List[Tuple[Any, Any]] = []
        self._context_store: Optional[ToolContextStore] = None

        self._state: Optional[ConversationState] = None
        self._fresh_items: List[Any] = []
        self._resuming_paused_run = False
        self._resuming_from_client_tools = False
        self._resuming_from_async_tools = False

        self._hooks = self.options.get("hooks")
        self._session_id = ""
        self._session_start_emitted = False
        self._session_end_emitted = False
        self._usage: Dict[str, Any] = {
            "model_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "cached_tokens": 0,
            "reasoning_tokens": 0,
        }
        self._usage_cost: Optional[float] = None

        # Approval bookkeeping. A response's calls pass each gate at most once per run.
        self._hook_denied: Dict[str, str] = {}
        self._prepared: Dict[str, _Prepared] = {}
        self._gates_done: Set[Tuple[str, str, int]] = set()
        # Each response with its tool calls, parsed once. The index is the response's identity.
        self._parsed_responses: List[Tuple[Any, List[ParsedToolCall]]] = []

        # A forced tool choice is spent once it produced a call, until its resolved value changes.
        self._consumed_choice_key: Optional[str] = None
        self._configured_choice: Any = None
        self._configured_choice_key: Optional[str] = None
        self._effective_choice: Any = None
        self._prepared_choice_commit: Optional[Tuple[str, Optional[str]]] = None
        self._dispatched_choice_commit: Optional[Tuple[str, Optional[str]]] = None
        self._caller_choice_dispatched = False

        doom_config = resolve_doom_loop_option(self.options.get("doom_loop"))
        self._doom_monitor = DoomLoopMonitor(doom_config) if doom_config is not None else None
        self._escalation = doom_config.escalation if doom_config is not None else None
        self._pending_escalation: Optional[DoomLoopVerdict] = None
        self._doom_stop: Optional[DoomLoopVerdict] = None
        self._pending_steer: List[str] = []
        self._doom_round = 0
        # Per-round decision for each (tool, fingerprint): duplicates share it.
        self._doom_decisions: Dict[Tuple[str, str], Tuple[str, Optional[str]]] = {}
        # Loop keys resolved while declaring the round, so user code runs once per call.
        self._doom_keys: Dict[str, LoopKeyResolution] = {}

        # Aborted by the caller's `signal`, by `cancel()`, or when the run fails.
        self._signal = CancelSignal()
        self._unlinks: List[Callable[[], None]] = []
        self._tool_signals: Dict[str, CancelSignal] = {}
        self._detached: "Set[asyncio.Future[Any]]" = set()
        self._registry: Optional[AsyncToolRegistry] = None
        concurrency = self.options.get("tool_concurrency")
        limits: Mapping[str, Any] = concurrency if isinstance(concurrency, Mapping) else {"round": concurrency}
        round_limit, background_limit = limits.get("round"), limits.get("background")
        self._round_gate = Semaphore(round_limit) if round_limit is not None else None
        self._background_pool = Semaphore(background_limit if background_limit is not None else 16)
        self._tool_gates: Dict[str, Semaphore] = {}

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
        request_options.pop("signal", None)  # linked to the run's signal instead
        headers = request_options.pop("headers", None) or request_options.pop("http_headers", None)
        if headers:
            kwargs["http_headers"] = dict(headers)
        kwargs.update(sdk_request_kwargs(request_options))
        responses = getattr(getattr(client, "beta"), "responses")
        if hasattr(responses, "send_async"):
            return await maybe_await(responses.send_async(**kwargs))
        return await asyncio.to_thread(responses.send, **kwargs)

    async def _read_events(self, events: Any) -> Any:
        """Broadcast a stream's events and return its response. Stops at the terminal event
        without waiting for the source to close."""
        self._streamed = True
        call_events: List[Any] = []
        try:
            async for event in events:
                self._push(event)
                kind = get_field(event, "type")
                if isinstance(kind, str) and kind.startswith(
                    ("response.output_item.", "response.function_call_arguments.")
                ):
                    call_events.append(event)
                if kind not in stream_termination_events:
                    continue
                response = get_field(event, "response")
                if kind == "response.failed":
                    error = get_field(response, "error")
                    detail = json_dumps(error) if error is not None else get_field(event, "message", "unknown error")
                    raise RuntimeError(f"Response failed: {detail}")
                assert_streamed_tool_calls_match_response(call_events, response)
                return response
        finally:
            closer = getattr(events, "aclose", None) or getattr(events, "close", None)
            if callable(closer):
                try:
                    await maybe_await(closer())
                except Exception as error:  # noqa: BLE001 - cleanup must not replace the outcome
                    warnings.warn(f"Error closing the response stream: {error}", stacklevel=2)
        raise RuntimeError("Stream ended without response.completed")

    async def _coerce_response(self, value: Any) -> Any:
        if getattr(value, "ok", None) is False:
            raise getattr(value, "error", RuntimeError("Responses API request failed"))
        if is_async_iterable(value):
            return await self._read_events(value)
        for attr in ("value", "response", "result"):
            inner = getattr(value, attr, None)
            if inner is not None:
                value = inner
                break
        if isinstance(value, Mapping) and "value" in value and len(value) <= 2:
            value = value["value"]
        if isinstance(value, list) and value and all(isinstance(item, Mapping) and "type" in item for item in value):

            async def replay(items: List[Any]) -> AsyncIterator[Any]:
                for item in items:
                    yield item

            return await self._read_events(replay(value))
        if get_field(value, "id") is None and get_field(value, "output") is None:
            raise RuntimeError("Unexpected response type from API")
        return value

    async def _race_abort(self, work: Awaitable[Any]) -> Any:
        """Await `work`, or cancel it and raise the abort reason when the run is aborted."""
        task = asyncio.ensure_future(work)
        abort = asyncio.ensure_future(self._signal.wait())
        try:
            if not self._signal.aborted:
                await asyncio.wait({task, abort}, return_when=asyncio.FIRST_COMPLETED)
            if task.done():
                return task.result()
            raise abort_exception(self._signal)
        finally:
            abort.cancel()
            if not task.done():
                task.cancel()
                await asyncio.wait({task})
            if not task.cancelled():
                task.exception()

    async def _dispatch(self, request: Mapping[str, Any], turn_type: str, turn_number: int) -> Any:
        """Send one request, read its whole response, and account for it."""
        started = time.monotonic()

        async def exchange() -> Any:
            self._streamed = False
            value = await self._send(request)
            self._push({"type": "turn.start", "turnNumber": turn_number, "turn_number": turn_number})
            response = await self._coerce_response(value)
            end = {"type": "turn.end", "turnNumber": turn_number, "turn_number": turn_number}
            if not self._streamed:
                self._unstreamed.append((end, response))
            self._push(end)
            return response

        response = await self._race_abort(exchange())
        await self._emit_post_model_call(response, started, turn_type, turn_number)
        return response

    def _push(self, event: Any) -> None:
        if isinstance(event, dict) and str(event.get("type", "")).startswith(("turn.", "tool.")):
            event.setdefault("timestamp", _now_ms())
        self._broadcaster.push(event)

    # -- requests and tool choice ------------------------------------------

    async def _resolve_request(self, turn_context: Mapping[str, Any]) -> Dict[str, Any]:
        resolved = await resolve_async_functions(self.options["request"], turn_context)
        if "toolChoice" in resolved:
            camel_choice = resolved.pop("toolChoice")
            resolved.setdefault("tool_choice", camel_choice)
        return self._configure_tool_choice(resolved)

    async def _resolve_request_for_turn(self, turn_context: Mapping[str, Any]) -> None:
        """Re-resolve function-valued fields for this turn, keeping the accumulated input."""
        if not has_async_functions(self.options["request"]):
            return
        resolved = await self._resolve_request(turn_context)
        if self._resolved_request is not None and "input" in self._resolved_request:
            resolved["input"] = self._resolved_request["input"]
        self._resolved_request = {**resolved, "stream": True}

    def _configure_tool_choice(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Record a freshly resolved caller choice. An unforced turn re-arms a spent one."""
        self._configured_choice = request.get("tool_choice")
        key = self._configured_choice_key = _forced_tool_choice_key(self._configured_choice)
        if key == self._consumed_choice_key:
            self._prepared_choice_commit = None
        else:
            self._prepared_choice_commit = ("clear", None) if key is None else ("consume", key)
        return self._apply_tool_choice(request)

    def _apply_tool_choice(self, request: Dict[str, Any]) -> Dict[str, Any]:
        choice = self._configured_choice
        if self._configured_choice_key is not None and self._configured_choice_key == self._consumed_choice_key:
            choice = _relax_forced_tool_choice(choice)
        self._effective_choice = choice
        updated = {key: value for key, value in request.items() if key != "tool_choice"}
        if choice is not None:
            updated["tool_choice"] = choice
        return updated

    def _begin_tool_choice_dispatch(self, actual: Any) -> None:
        """Bind the pending transition to the wire request. An engine override (a pinned
        advisor) differs from the caller's choice and so cannot spend it."""
        self._caller_choice_dispatched = canonicalize_key_material(actual) == canonicalize_key_material(
            self._effective_choice
        )
        self._dispatched_choice_commit = self._prepared_choice_commit if self._caller_choice_dispatched else None

    def _commit_tool_choice_dispatch(self, has_tool_calls: bool) -> None:
        dispatched, commit = self._caller_choice_dispatched, self._dispatched_choice_commit
        self._caller_choice_dispatched, self._dispatched_choice_commit = False, None
        if not dispatched:
            return
        self._prepared_choice_commit = None
        if commit is not None and (commit[0] == "clear" or has_tool_calls):
            self._consumed_choice_key = commit[1]

    def _reset_tool_choice(self) -> None:
        """Terminal exit: a later conversational turn may force its first call again."""
        self._consumed_choice_key = self._configured_choice_key = None
        self._configured_choice = self._effective_choice = None
        self._prepared_choice_commit = self._dispatched_choice_commit = None
        self._caller_choice_dispatched = False

    def _request_with(self, response: Any, *extra: Any) -> Dict[str, Any]:
        """The current request with a response's output and `extra` items appended to its input."""
        if self._resolved_request is None:
            raise RuntimeError("Request not initialized")
        return {
            **self._resolved_request,
            "input": [
                *normalize_input_to_array(self._resolved_request.get("input")),
                *output_to_input_items(get_field(response, "output") or []),
                *extra,
            ],
            "stream": True,
        }

    async def _followup(self, response: Any, outputs: Sequence[Any], turn_number: int) -> Any:
        self._resolved_request = self._apply_tool_choice(self._request_with(response, *outputs))
        # One-turn overrides: `_resolved_request` keeps the configured values, so the next turn reverts.
        request = {**self._resolved_request, **self._take_escalation_overrides()}
        request = {key: value for key, value in request.items() if key != "models" or value is not None}
        self._begin_tool_choice_dispatch(request.get("tool_choice"))
        followup = await self._dispatch(request, "tool_round", turn_number)
        self._commit_tool_choice_dispatch(response_has_tool_calls(followup))
        return followup

    async def _final_turn(self, response: Any, outputs: Sequence[Any], turn_number: int) -> Any:
        """One no-tools turn after `stop_when` halted the loop mid-call."""
        directive = self.options.get("allow_final_response")
        if directive is True or directive is None:
            directive = DEFAULT_FINAL_RESPONSE_DIRECTIVE
        extra = [{"role": "user", "content": directive}] if isinstance(directive, str) and directive else []
        self._resolved_request = self._forbid_tools(self._request_with(response, *outputs, *extra))
        return await self._dispatch(self._resolved_request, "final", turn_number)

    async def _retry_turn(self, turn_number: int) -> Any:
        """Re-send the current request once, coercing text instead of a call that would
        never be executed."""
        if self._resolved_request is None:
            raise RuntimeError("Request not initialized")
        return await self._dispatch(self._forbid_tools(self._resolved_request), "retry", turn_number)

    @staticmethod
    def _forbid_tools(request: Dict[str, Any]) -> Dict[str, Any]:
        # `tools` stays: removing it would invalidate the prompt-cache prefix.
        return {**request, "tool_choice": "none"} if request.get("tools") is not None else request

    # -- state -----------------------------------------------------------

    async def _save_state(self, **updates: Any) -> None:
        if self._accessor is None or self._state is None:
            return
        updates["consumed_forced_tool_choice_key"] = self._consumed_choice_key
        if self._doom_monitor is not None:
            # Streaks, a stop verdict, and undelivered guidance must survive a pause.
            doom: Dict[str, Any] = dict(self._doom_monitor.get_state())
            if self._doom_stop is not None:
                verdict = dataclasses.asdict(self._doom_stop)
                doom["stop_verdict"] = {key: value for key, value in verdict.items() if value is not None}
            if self._pending_steer:
                doom["pending_steer"] = list(self._pending_steer)
            updates["doom_loop"] = doom
        pending = updates.get("pending_async_tools", self._state.pending_async_tools)
        if self._registry is not None and pending:
            # Progress that survives a restart, for checks made from another process.
            updates["pending_async_tools"] = [self._with_last_log(entry) for entry in pending]
        self._state = update_state(self._state, updates)
        try:
            await maybe_await(self._accessor.save(self._state))
        except Exception as error:
            raise RuntimeError(f"Failed to persist conversation state: {error}") from error

    def _with_last_log(self, entry: PendingAsyncTool) -> PendingAsyncTool:
        live = self._registry.find_by_call_id(entry.call_id) if self._registry is not None else None
        if live is None or live.last_log is None:
            return entry
        return dataclasses.replace(
            entry, last_log={"at": live.last_log.at, "text": render_last_log(live.last_log.data)}
        )

    async def _append_to_state(self, items: Sequence[Any]) -> None:
        if self._state is not None and items:
            await self._save_state(messages=append_to_messages(self._state.messages, list(items)))

    async def _save_response(self, response: Any) -> None:
        if self._state is None:
            return
        # Fresh user items land together with the assistant output, so a failed request
        # leaves neither behind.
        fresh, self._fresh_items = self._fresh_items, []
        output = output_to_input_items(get_field(response, "output") or [])
        updates: Dict[str, Any] = {
            "messages": append_to_messages(self._state.messages, [*fresh, *output]),
            "previous_response_id": get_field(response, "id"),
        }
        if self._resuming_from_client_tools:
            # Manual calls stay durable until a resume request actually produced a response.
            self._resuming_from_client_tools = False
            updates.update(pending_tool_calls=None, status="in_progress")
        if self._resuming_from_async_tools:
            self._resuming_from_async_tools = False
            updates["status"] = "in_progress"
        await self._save_state(**updates)

    async def _mark_complete(self) -> None:
        self._reset_tool_choice()
        await self._save_state(status="complete")

    async def _pause(self, response: Any, **updates: Any) -> None:
        """Stop without a follow-up request. Queued guidance is saved with the state, not
        injected: a user message between a call and its output is invalid history."""
        self._final_response = response
        await self._save_state(**updates)

    async def _pause_for_async_tools(self, response: Any, tasks: Sequence[PendingAsyncTool]) -> None:
        new_ids = {task.call_id for task in tasks}
        existing = [
            t for t in (self._state.pending_async_tools if self._state else None) or [] if t.call_id not in new_ids
        ]
        await self._pause(response, pending_async_tools=[*existing, *tasks], status="awaiting_async_tools")

    async def _was_interrupted(self, response: Any) -> bool:
        if self._accessor is None:
            return False
        fresh = await maybe_await(self._accessor.load())
        if fresh is None or not fresh.interrupted_by:
            return False
        self._reset_tool_choice()
        await self._save_state(
            status="interrupted",
            partial_response=PartialResponse(text=extract_all_text(response), tool_calls=self._calls_of(response)),
        )
        self._final_response = response
        return True

    async def _inject_user_message(self, text: str) -> None:
        message = {"role": "user", "content": text}
        if self._state is not None:
            self._state = update_state(self._state, {"messages": append_to_messages(self._state.messages, [message])})
            await self._save_state()
        if self._resolved_request is not None:
            current = normalize_input_to_array(self._resolved_request.get("input") or None)
            self._resolved_request = {**self._resolved_request, "input": [*current, message]}

    @staticmethod
    def _validate_final_response(response: Any, allow_empty_output: bool = False) -> None:
        response_id, output = get_field(response, "id"), get_field(response, "output")
        missing = [name for name, absent in (("id", not response_id), ("output", output is None)) if absent]
        if missing:
            raise ValueError(f"Invalid final response: missing required fields: {', '.join(missing)}")
        if allow_empty_output or (isinstance(output, list) and output):
            return
        # The prefix is matched by callers; the detail stops an empty turn from being
        # misread as "validation rejected my tool call".
        if isinstance(output, list):
            detail = (
                f'output array is empty (length 0) for response "{response_id}". The model returned no output items. '
                "This can happen when the provider returns an empty final turn; see the "
                "strict_final_response/allow_final_response options"
            )
        else:
            detail = f'output is not an array (got {type(output).__name__}) for response "{response_id}"'
        raise ValueError(f"Invalid final response: empty or invalid output — {detail}")

    # -- hooks -----------------------------------------------------------

    async def _emit(self, hook_name: str, payload: Dict[str, Any], tool_name: Optional[str] = None) -> Any:
        # The session id is threaded per emit so runs can share one manager.
        assert self._hooks is not None
        return await self._hooks.emit(hook_name, payload, tool_name=tool_name, session_id=self._session_id)

    async def _emit_session_start(self) -> None:
        if not self._hooks:
            return
        self._hooks.set_session_id(self._session_id)
        has_approval = bool(self.options.get("require_approval")) or any(map(tool_has_approval_configured, self._tools))
        config = {"has_tools": bool(self._tools), "has_approval": has_approval, "has_state": self._accessor is not None}
        await self._emit("SessionStart", {"config": config})
        self._session_start_emitted = True

    async def _finish_session(self, reason: str) -> None:
        """Emit SessionEnd once, if SessionStart was, and wait for detached hook work.
        Never raises: teardown must not mask the run's own outcome."""
        if not self._hooks:
            return
        try:
            if self._session_start_emitted and not self._session_end_emitted:
                self._session_end_emitted = True
                payload: Dict[str, Any] = {"reason": reason}
                if self._usage["model_calls"] > 0:
                    payload["total_usage"] = self._usage_totals()
                await self._emit("SessionEnd", payload)
            await self._hooks.drain()
        except Exception as error:  # noqa: BLE001
            warnings.warn(f"[SessionEnd] error during session teardown: {error}", stacklevel=2)

    def _usage_totals(self) -> Dict[str, Any]:
        # A summed cost of 0 from cost-less responses would read as "free".
        return {**self._usage, **({"cost": self._usage_cost} if self._usage_cost is not None else {})}

    async def _emit_post_model_call(self, response: Any, started_at: float, turn_type: str, turn_number: int) -> None:
        usage = _extract_model_call_usage(get_field(response, "usage"))
        self._usage["model_calls"] += 1
        if usage:
            for key in ("input_tokens", "output_tokens", "total_tokens", "cached_tokens", "reasoning_tokens"):
                self._usage[key] += usage[key]
            if usage.get("cost") is not None:
                self._usage_cost = (self._usage_cost or 0) + usage["cost"]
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
        await self._emit("PostModelCall", payload)

    async def _emit_permission_request(self, call: ParsedToolCall) -> Tuple[str, Optional[str]]:
        # Raw-string arguments mean invalid JSON: fall through to the human approval flow.
        if not self._hooks or isinstance(call.arguments, str):
            return "ask_user", None
        tool = self._find_tool(call.name)
        requirement = get_tool_function(tool).get("require_approval") if tool else None
        if callable(requirement) or self.options.get("require_approval"):
            risk_level = "high"
        else:
            risk_level = "medium" if requirement is True else "low"
        emitted = await self._emit(
            "PermissionRequest",
            {"tool_name": call.name, "tool_input": self._hook_input(tool, call), "risk_level": risk_level},
            call.name,
        )
        if not emitted.results:
            return "ask_user", None
        last = emitted.results[-1]
        return last.get("decision", "ask_user"), last.get("reason")

    @staticmethod
    def _hook_input(tool: Optional[Tool], call: ParsedToolCall) -> Dict[str, Any]:
        """Arguments as `execute` receives them, so hooks judge the same values."""
        if tool is not None:
            return _tool_input_for_hooks(tool, call.arguments)
        return dict(call.arguments) if isinstance(call.arguments, Mapping) else {}

    async def _run_user_prompt_submit(self, input_value: Any) -> Any:
        """Let handlers reject or rewrite the latest user text, whatever the input's shape."""
        if not self._hooks or input_value is None:
            return input_value
        items = input_value if isinstance(input_value, list) else [input_value]
        index = 0
        prompt: Optional[str]
        if isinstance(input_value, str):
            prompt = input_value
        else:
            index = _find_latest_user_prompt_index(items)
            prompt = _extract_user_message_prompt(items[index]) if index != -1 else None
        if prompt is None:
            return input_value
        emitted = await self._emit("UserPromptSubmit", {"prompt": prompt})
        if emitted.blocked:
            reject = next((r.get("reject") for r in emitted.results if r.get("reject")), None)
            raise ValueError(reject if isinstance(reject, str) else "Prompt rejected by hook")
        if not emitted.mutated:
            return input_value
        mutated = emitted.final_payload.get("prompt", prompt)
        if isinstance(input_value, str):
            return mutated
        replaced = list(items)
        replaced[index] = _replace_user_message_prompt(items[index], mutated)
        return replaced if isinstance(input_value, list) else replaced[0]

    async def _run_stop_hook(self, force_resume_count: int) -> bool:
        """Emit Stop. True when a handler forces the loop to continue."""
        if not self._hooks:
            return False
        emitted = await self._emit("Stop", {"reason": "max_turns"})
        prompts = [r.get("append_prompt") for r in emitted.results]
        text = "\n".join(prompt for prompt in prompts if isinstance(prompt, str) and prompt)
        if text:
            await self._inject_user_message(text)
        if not any(r.get("force_resume") is True for r in emitted.results):
            return False
        if force_resume_count >= _MAX_FORCE_RESUME_OVERRIDES:
            warnings.warn(
                f"[Stop hook] force_resume honored {_MAX_FORCE_RESUME_OVERRIDES} times without new "
                "progress; stopping to prevent an infinite loop.",
                stacklevel=2,
            )
            return False
        return True

    # -- doom loop -----------------------------------------------------------

    async def _begin_doom_round(self, batch: Sequence[ParsedToolCall]) -> None:
        """Start a round and declare the calls it will check.

        Every declared call must later be recorded: one that never is becomes a phantom
        member of the round's identity and resets the tool's streak. Calls to unknown or
        manual tools are never recorded, so they are not declared.
        """
        monitor = self._doom_monitor
        if monitor is None:
            return
        self._doom_round += 1
        self._doom_decisions.clear()
        self._doom_keys.clear()
        declared: List[Mapping[str, Any]] = []
        for call in batch:
            tool = self._find_tool(call.name)
            if tool is None or not is_auto_resolvable_tool(tool):
                continue
            if isinstance(call.arguments, str):
                declared.append({"tool_name": call.name, "key_material": call.arguments})
                continue
            resolution = self._resolve_loop_key(tool, call)
            if resolution is None:
                continue
            self._doom_keys[call.id] = resolution
            if resolution.kind != "exempt":
                declared.append({"tool_name": call.name, "key_material": resolution.key_material})
        await monitor.declare_round(self._doom_round, declared)

    @staticmethod
    def _resolve_loop_key(tool: Tool, call: ParsedToolCall) -> Optional[LoopKeyResolution]:
        arguments = call.arguments if call.arguments is not None else {}
        try:
            return resolve_loop_key_material(get_tool_function(tool).get("loop_key"), arguments)
        except Exception as error:  # noqa: BLE001 - detection must never fail a run
            warnings.warn(
                f'[DoomLoop] could not resolve loop identity for "{call.name}"; '
                f"skipping detection for this call: {error}",
                stacklevel=2,
            )
            return None

    async def _doom_block_reason(self, tool: Tool, call: ParsedToolCall) -> Optional[str]:
        """Check one call before it runs. Returns the reason when it must be refused."""
        if self._doom_monitor is None:
            return None
        if isinstance(call.arguments, str):
            key_material, fallback = call.arguments, None
        else:
            resolution = self._doom_keys.get(call.id) or self._resolve_loop_key(tool, call)
            if resolution is None or resolution.kind == "exempt":
                return None
            if resolution.kind == "fallback":
                warnings.warn(f'[DoomLoop] tool "{call.name}": {resolution.warning}', stacklevel=2)
            arguments = call.arguments if call.arguments is not None else {}
            key_material = resolution.key_material
            fallback = None if key_material is arguments else arguments
        action, message = await self._evaluate_doom(
            call.name, key_material, fallback, allow_block=True, detector="tool-fingerprint", call=call
        )
        if action not in ("block", "stop"):
            return None
        return message or (
            f'Doom loop suspected: tool "{call.name}" is repeating identical calls. '
            "Repeating the call will not change the result. Take a different approach."
        )

    async def _evaluate_doom(
        self,
        tool_name: str,
        key_material: Any,
        fallback: Any,
        *,
        allow_block: bool,
        detector: Any,
        call: Optional[ParsedToolCall] = None,
    ) -> Tuple[str, Optional[str]]:
        """Record one call and act on the verdict. Unhashable key material falls back to the
        full arguments, then to no detection: a run is only ever altered by a ladder action."""
        assert self._doom_monitor is not None
        record: Optional[DoomLoopCallRecord] = None
        for material in (key_material, fallback):
            if material is None:
                continue
            try:
                record = await self._doom_monitor.record_tool_call(
                    tool_name, material, self._doom_round, allow_block=allow_block, detector=detector
                )
                break
            except Exception as error:  # noqa: BLE001
                warnings.warn(f'[DoomLoop] could not fingerprint call to "{tool_name}": {error}', stacklevel=2)
        if record is None:
            return "proceed", None
        key = (tool_name, record.fingerprint)
        if record.duplicate_in_round:
            return self._doom_decisions.get(key, ("proceed", None))
        decision: Tuple[str, Optional[str]] = ("proceed", None)
        if record.verdict is not None:
            decision = (await self._apply_doom_verdict(record.verdict, call), record.verdict.message)
        self._doom_decisions[key] = decision
        return decision

    async def _apply_doom_verdict(self, verdict: DoomLoopVerdict, call: Optional[ParsedToolCall] = None) -> str:
        """Emit DoomLoopDetected, resolve the final action, and apply its side effects."""
        action: str = verdict.action
        if self._hooks:
            payload: Dict[str, Any] = {
                "detector": verdict.detector,
                "action": verdict.action,
                "streak": verdict.streak,
                "fingerprint": verdict.fingerprint,
                "message": verdict.message,
            }
            if verdict.tool_name is not None:
                payload["tool_name"] = verdict.tool_name
            if call is not None and isinstance(call.arguments, Mapping):
                payload["tool_input"] = dict(call.arguments)
            emitted = await self._emit("DoomLoopDetected", payload, verdict.tool_name)
            for result in emitted.results:
                action = result.get("override_action") or action
        if action == "block" and verdict.detector != "tool-fingerprint":
            action = "observe"  # the text is already emitted, or the server tool already ran
        if action == "escalate" and not (self._doom_monitor and self._doom_monitor.can_escalate()):
            action = "observe"  # an override without config or budget never gets stronger

        if action == "steer":
            self.queue_user_message(verdict.message)
        elif action == "escalate" and self._pending_escalation is None:
            # Only the first verdict in a window escalates, so the budget is spent once.
            self._pending_escalation = verdict
            self.queue_user_message(
                f"{verdict.message} An escalated turn follows: use the additional guidance to change course."
            )
        elif action == "stop":
            self._doom_stop = verdict
        return action

    def _take_escalation_overrides(self) -> Dict[str, Any]:
        """Turn a pending escalation into overrides for the next request only. The budget is
        spent here, so a verdict that was never applied costs nothing."""
        verdict, self._pending_escalation = self._pending_escalation, None
        config, monitor = self._escalation, self._doom_monitor
        if verdict is None or config is None or monitor is None or not monitor.can_escalate():
            return {}
        monitor.consume_escalation()
        overrides: Dict[str, Any] = {}
        if config.model is not None:
            # A fallback list must not shadow the single-model override.
            overrides.update(model=config.model, models=None)
        if config.advisor is not None and config.advisor is not False:
            parameters = {
                "forward_transcript": True,
                "instructions": (
                    "You are an escalation advisor. The executing model appears stuck in a loop: "
                    f"{verdict.message} Diagnose why its approach is failing and give concrete, "
                    "specific instructions for a DIFFERENT approach. Do not restate the problem."
                ),
                **({to_snake(k): v for k, v in config.advisor.items()} if isinstance(config.advisor, Mapping) else {}),
            }
            existing = (self._resolved_request or {}).get("tools") or []
            overrides["tools"] = [*existing, {"type": "openrouter:advisor", "parameters": parameters}]
            overrides["tool_choice"] = {
                "type": "allowed_tools",
                "mode": "required",
                "tools": [{"type": "openrouter:advisor"}],
            }
        return overrides

    async def _check_doom_response(self, response: Any) -> None:
        """Check a response's text, then its server-tool calls. Both already happened, so
        neither can be blocked."""
        if self._doom_monitor is None:
            return
        try:
            verdict = await self._doom_monitor.record_assistant_text(extract_text_from_response(response))
        except Exception as error:  # noqa: BLE001
            warnings.warn(f"[DoomLoop] text checkpoint failed; skipping for this response: {error}", stacklevel=2)
            verdict = None
        if verdict is not None:
            await self._apply_doom_verdict(verdict)
        for item in normalize_input_to_array(get_field(response, "output")):
            identity = _server_tool_identity(item) if _is_server_tool_item(item) else None
            if identity is not None:
                await self._evaluate_doom(
                    f"server:{get_field(item, 'type')}",
                    identity,
                    None,
                    allow_block=False,
                    detector="server-tool-fingerprint",
                )

    async def _flush_steer(self) -> None:
        if self._pending_steer:
            messages, self._pending_steer = self._pending_steer, []
            await self._inject_user_message("\n".join(messages))

    async def _seal_doom_stop(self, response: Any, resolved_ids: Set[str]) -> None:
        """Give every unanswered call a halt error, so the saved history never carries a
        dangling `function_call` that providers reject on resume."""
        message = "Run halted by doom-loop detection."
        if self._doom_stop is not None:
            message = f"Run halted by doom-loop detection: {self._doom_stop.message}"
        calls = self._calls_of(response)
        await self._append_to_state([self._error_output(c.id, message) for c in calls if c.id not in resolved_ids])

    # -- approval gate -----------------------------------------------------

    def _parsed(self, response: Any) -> Tuple[int, List[ParsedToolCall]]:
        for index, (seen, calls) in enumerate(self._parsed_responses):
            if seen is response:
                return index, calls
        self._parsed_responses.append((response, extract_tool_calls_from_response(response)))
        return len(self._parsed_responses) - 1, self._parsed_responses[-1][1]

    def _calls_of(self, response: Any) -> List[ParsedToolCall]:
        return self._parsed(response)[1]

    def _find_tool(self, name: str) -> Optional[Tool]:
        return find_tool_by_name(self._tools, name)

    def _is_executable(self, call: ParsedToolCall) -> bool:
        if call.name == TASK_TOOL_NAME and self._task_tool_active():
            return True
        tool = self._find_tool(call.name)
        return tool is not None and is_auto_resolvable_tool(tool)

    def _source_of(self, name: str) -> str:
        tool = self._find_tool(name)
        return "mcp" if tool is not None and is_mcp_tool(tool) else "client"

    @staticmethod
    def _error_output(call_id: str, reason: str) -> Dict[str, Any]:
        return ModelResult._output(call_id, json_dumps({"error": reason}))

    @staticmethod
    def _output(call_id: str, output: Any) -> Dict[str, Any]:
        return {"type": "function_call_output", "id": f"output_{call_id}", "callId": call_id, "output": output}

    def _assert_unique_call_ids(self, calls: Sequence[ParsedToolCall]) -> None:
        """Refuse a batch the loop would execute when two calls share a `call_id`.

        Stricter than upstream, deliberately: approvals, rejections and tool outputs are
        all matched to calls by that id, so a repeated id would let one decision apply to
        a different call. The batch runs nothing. Batches with no executable calls are
        left to the caller, who owns correlation for manual tools.
        """
        if not any(self._is_executable(call) for call in calls):
            return
        seen: Set[str] = set()
        for call in calls:
            if call.id in seen:
                raise ValueError(
                    f'Response contains more than one function_call with call_id "{call.id}"; '
                    "refusing to execute the batch because tool outputs are matched to calls by call_id."
                )
            seen.add(call.id)

    async def _emit_failure(self, call: ParsedToolCall, error: Any) -> None:
        if self._hooks:
            payload = {
                "tool_name": call.name,
                "tool_input": self._hook_input(self._find_tool(call.name), call),
                "error": str(error),
            }
            await self._emit("PostToolUseFailure", payload, call.name)

    async def _pre_tool_use(self, tool: Tool, call: ParsedToolCall) -> _Prepared:
        """Emit PreToolUse with schema-parsed arguments. A mutation is re-parsed before each
        later handler, so every guard judges the values `execute` would receive."""
        assert self._hooks is not None
        raw_input: Any = None

        def reparse(payload: Dict[str, Any]) -> Dict[str, Any]:
            nonlocal raw_input
            raw_input = payload.get("tool_input")
            return {**payload, "tool_input": _tool_input_for_hooks(tool, raw_input)}

        emitted = await self._hooks.emit(
            "PreToolUse",
            {"tool_name": call.name, "tool_input": self._hook_input(tool, call)},
            tool_name=call.name,
            session_id=self._session_id,
            normalize_payload=reparse,
        )
        if emitted.blocked:
            block = next((r.get("block") for r in emitted.results if r.get("block")), None)
            return _Prepared(call, blocked_reason=block if isinstance(block, str) else "Blocked by PreToolUse hook")
        if emitted.mutated:
            # Kept as the hook wrote it: the predicate and `execute` each parse it once.
            return _Prepared(dataclasses.replace(call, arguments=raw_input), mutated=True)
        return _Prepared(call)

    async def _prepare_call(self, call: ParsedToolCall, context: Mapping[str, Any], gate: Tuple[str, int]) -> bool:
        """Run PreToolUse on a call that passed the first gate, and gate it again if a hook
        changed its input. Returns False when it now needs a human decision."""
        tool = self._find_tool(call.name)
        if not self._hooks or tool is None or isinstance(call.arguments, str):
            return True
        prepared = self._prepared[call.id] = await self._pre_tool_use(tool, call)
        if prepared.blocked_reason is not None or not prepared.mutated:
            return True
        effective = prepared.call
        try:
            validate_schema(get_tool_function(tool).get("input_schema"), effective.arguments)
        except Exception:
            await self._block_prepared(prepared, f'PreToolUse produced invalid input for "{call.name}"')
            return True

        key = ("mutated", *gate)
        if key in self._gates_done:
            return True
        self._gates_done.add(key)
        # Only sources whose answer can depend on the input are asked again.
        check = self.options.get("require_approval")
        if check is None and not callable(get_tool_function(tool).get("require_approval")):
            return True
        if not await tool_requires_approval(effective, self._tools, context, check):
            return True
        decision, reason = await self._emit_permission_request(effective)
        if decision == "deny":
            await self._block_prepared(prepared, reason or "Denied by PermissionRequest hook")
        return decision in ("allow", "deny")

    async def _block_prepared(self, prepared: _Prepared, reason: str) -> None:
        self._prepared[prepared.call.id] = dataclasses.replace(prepared, blocked_reason=reason)
        await self._emit_failure(prepared.call, reason)

    async def _pause_for_approval(self, turn: int, response: Any, skip_auto_execution: bool = False) -> bool:
        """Gate a response's calls. True when the run paused for a human decision.

        Order per call: doom-loop check, approval predicate, PermissionRequest,
        PreToolUse, then a second gate for hook-mutated input. Each call passes each gate
        once per run, however often its response is visited.
        """
        if not self._tools:
            return False
        index, calls = self._parsed(response)
        response_key = f"response:{index}"
        context = {"number_of_turns": turn}

        unseen = [(i, call) for i, call in enumerate(calls) if ("initial", response_key, i) not in self._gates_done]
        await self._begin_doom_round([call for _, call in unseen])
        gates = {call.id: (response_key, index) for index, call in unseen}
        candidates: List[ParsedToolCall] = []
        blocked: List[ParsedToolCall] = []
        for index, call in unseen:
            self._gates_done.add(("initial", response_key, index))
            tool = self._find_tool(call.name)
            reason = None
            if tool is not None and is_auto_resolvable_tool(tool):
                reason = await self._doom_block_reason(tool, call)
            if reason is not None:
                self._prepared[call.id] = _Prepared(call, blocked_reason=reason)
                blocked.append(call)
            else:
                candidates.append(call)
        if not unseen:
            return False

        partition = await partition_tool_calls(candidates, self._tools, context, self.options.get("require_approval"))
        pending: List[ParsedToolCall] = []
        denied: Dict[str, str] = {}
        cleared = list(partition["auto_execute"])
        for call in partition["requires_approval"]:
            decision, why = await self._emit_permission_request(call)
            if decision == "deny":
                denied[call.id] = why or "Denied by PermissionRequest hook"
            elif decision == "allow":
                cleared.append(call)
            else:
                pending.append(call)
        for call in cleared:
            if self._is_executable(call) and not await self._prepare_call(call, context, gates[call.id]):
                pending.append(self._prepared[call.id].call)

        if not pending:
            self._hook_denied.update(denied)
            return False
        if self._accessor is None:
            names = ", ".join(call.name for call in pending)
            raise ValueError(
                f"Tool(s) require approval but no state accessor is configured: {names}. "
                'Provide one via "state" to enable approval workflows.'
            )

        # The round will not run, so execute the cleared calls now and save their results:
        # the resume sends them without executing them again.
        pending_ids = {call.id for call in pending}
        runnable = [call for call in [*cleared, *blocked] if call.id not in pending_ids]
        if skip_auto_execution:
            unsent = [
                create_rejected_result(c.id, c.name, "Tool execution skipped: stop condition met") for c in runnable
            ]
        else:
            unsent = await self._execute_for_unsent(runnable, context)
        unsent.extend(create_rejected_result(c.id, c.name, denied[c.id]) for c in calls if c.id in denied)
        saved = [
            dataclasses.replace(call, pre_tool_use_applied=True) if call.id in self._prepared else call
            for call in pending
        ]
        await self._pause(
            response, pending_tool_calls=saved, unsent_tool_results=unsent or None, status="awaiting_approval"
        )
        self._prepared.clear()
        self._hook_denied.clear()
        return True

    async def _execute_for_unsent(
        self, calls: Sequence[ParsedToolCall], context: Mapping[str, Any]
    ) -> List[UnsentToolResult]:
        """Execute calls in parallel, keeping results for a later request."""
        runnable = [call for call in calls if self._is_executable(call) and self._find_tool(call.name) is not None]
        settled = await asyncio.gather(
            *(self._execute_unsent(call, context) for call in runnable), return_exceptions=True
        )
        results: List[UnsentToolResult] = []
        for call, value in zip(runnable, settled, strict=True):
            if isinstance(value, BaseException):
                results.append(create_rejected_result(call.id, call.name, str(value)))
            elif value is not None:
                results.append(value)
        return results

    async def _execute_unsent(
        self, call: ParsedToolCall, context: Mapping[str, Any], run_pre_tool_use: bool = True
    ) -> Optional[UnsentToolResult]:
        """Execute one call outside a round. None when a HITL tool paused."""
        tool = self._find_tool(call.name)
        assert tool is not None
        signal, timeout_ms = self._tool_signal(tool, call.id)
        binding = _RunBinding()
        try:
            work = self._run_tool(tool, call, context, signal, binding, run_pre_tool_use=run_pre_tool_use)
            outcome = await self._race_deadline(work, call.name, timeout_ms, signal)
            if outcome is _TIMED_OUT:
                return self._reject_unsent(call, f'Tool "{call.name}" timed out after {timeout_ms}ms')
            kind, effective, value = outcome
            if kind == "parse_error":
                return self._reject_unsent(call, value)
            if kind == "hook_blocked":
                return create_rejected_result(call.id, call.name, value)
            if value is None:
                return None
            if is_async_tool_invocation(value):
                return await self._settle_invocation_as_unsent(tool, effective, value, signal, timeout_ms, binding)
            if value.get("error") is not None:
                return create_rejected_result(call.id, call.name, str(value["error"]))
            _, output = await self._model_output_value(effective, tool, value.get("result"))
            return create_unsent_result(call.id, call.name, output)
        finally:
            self._tool_signals.pop(call.id, None)

    def _reject_unsent(self, call: ParsedToolCall, message: str) -> UnsentToolResult:
        self._broadcast_result(call.id, call.name, {"error": message})
        return create_rejected_result(call.id, call.name, message)

    async def _settle_invocation_as_unsent(
        self,
        tool: Tool,
        call: ParsedToolCall,
        invocation: AsyncToolInvocation,
        signal: CancelSignal,
        timeout_ms: Optional[float],
        binding: _RunBinding,
    ) -> UnsentToolResult:
        """Background work degrades to a plain await: there is no round to unblock. A
        deferred task was started, so it is tracked and its placeholder is the result."""
        if invocation.async_mode == "background":
            assert invocation.run is not None
            try:
                value = await self._race_deadline(invocation.run(), call.name, timeout_ms, signal)
            except Exception as error:  # noqa: BLE001 - a tool failure is a result
                return create_rejected_result(call.id, call.name, str(error))
            if value is _TIMED_OUT:
                return self._reject_unsent(call, f'Tool "{call.name}" timed out after {timeout_ms}ms')
            _, output = await self._model_output_value(call, tool, value)
            return create_unsent_result(call.id, call.name, output)

        live, task = await self._register_deferred(call, tool, invocation)
        binding.bind(live)
        if self._state is not None:
            others = [t for t in self._state.pending_async_tools or [] if t.call_id != call.id]
            self._state = update_state(self._state, {"pending_async_tools": [*others, task]})
        return create_unsent_result(call.id, call.name, self._placeholder(invocation, invocation.task_id))

    # -- tool execution ----------------------------------------------------

    def _tool_gate(self, tool: Tool) -> Optional[Semaphore]:
        fn = get_tool_function(tool)
        limit = fn.get("max_concurrency")
        if limit is None:
            return None
        return self._tool_gates.setdefault(fn["name"], Semaphore(limit))

    def _tool_signal(self, tool: Tool, call_id: str) -> Tuple[CancelSignal, Optional[float]]:
        """A call's own signal, also fired by run aborts, and its deadline."""
        signal = CancelSignal()
        if self._signal.aborted:
            signal.abort(self._signal.reason)
        self._tool_signals[call_id] = signal
        return signal, get_tool_function(tool).get("timeout_ms", self.options.get("tool_timeout_ms"))

    def _abort_tool_work(self, reason: Any) -> None:
        for signal in list(self._tool_signals.values()):
            signal.abort(reason)
        self._tool_signals.clear()
        if self._registry is not None:
            self._registry.abort_all(str(reason))

    def _keep_running(self, work: "asyncio.Future[Any]") -> None:
        """Hold a body nobody awaits any more, and consume its outcome."""
        self._detached.add(work)

        def done(future: "asyncio.Future[Any]") -> None:
            self._detached.discard(future)
            if not future.cancelled():
                future.exception()
            self._release_signal()

        work.add_done_callback(done)

    async def _race_deadline(
        self, work: Awaitable[Any], tool_name: str, timeout_ms: Optional[float], signal: CancelSignal
    ) -> Any:
        """Await `work` for at most `timeout_ms`. The deadline bounds the wait, not the body:
        on timeout its signal fires and a body that ignores it runs on, detached."""
        if timeout_ms is None or timeout_ms <= 0:
            return await work
        task = asyncio.ensure_future(work)
        try:
            await asyncio.wait({task}, timeout=timeout_ms / 1000)
        except asyncio.CancelledError:
            task.cancel()
            raise
        if task.done():
            return task.result()
        self._keep_running(task)
        signal.abort(ToolTimeoutError(f'Tool "{tool_name}" timed out after {timeout_ms}ms'))
        return _TIMED_OUT

    async def _run_tool(
        self,
        tool: Tool,
        call: ParsedToolCall,
        context: Mapping[str, Any],
        signal: CancelSignal,
        binding: _RunBinding,
        *,
        run_pre_tool_use: bool = True,
        on_preliminary: Optional[Callable[[str, Any], Any]] = None,
    ) -> Tuple[str, ParsedToolCall, Any]:
        """Execute one call with its lifecycle hooks: `(kind, effective_call, value)`.

        - `"parse_error"`: the arguments were not valid JSON. No hook fires; `value` is the message.
        - `"hook_blocked"`: PreToolUse or the doom-loop check refused; `value` is the reason.
        - `"execution"`: `value` is a result dict, an `AsyncToolInvocation`, or None (HITL pause).
        """
        prepared = self._prepared.pop(call.id, None)
        if isinstance(call.arguments, str):
            message = (
                f'Failed to parse tool call arguments for "{call.name}": The model provided invalid JSON. '
                f'Raw arguments received: "{call.arguments}". '
                "Please provide valid JSON arguments for this tool call."
            )
            return "parse_error", call, message
        if prepared is None and self._hooks and run_pre_tool_use:
            # Reached only when the approval gate did not already run PreToolUse.
            prepared = await self._pre_tool_use(tool, call)
        if prepared is not None:
            if prepared.blocked_reason is not None:
                return "hook_blocked", call, prepared.blocked_reason
            call = prepared.call

        started = time.monotonic()
        result = await execute_tool(
            tool,
            call,
            context,
            on_preliminary,
            self._context_store,
            self.options.get("shared_context_schema"),
            ToolExecutionExtras(
                signal=signal,
                call_id=call.id,
                conversation_id=self._state.id if self._state is not None else None,
                client=self.options["client"],
                run_extras=binding.extras(tool),
            ),
        )
        # Paused and asynchronous calls have no output yet; their hooks fire once they do.
        if self._hooks and result is not None and not is_async_tool_invocation(result):
            if result.get("error") is not None:
                await self._emit_failure(call, result["error"])
            else:
                payload = {
                    "tool_name": call.name,
                    "tool_input": self._hook_input(tool, call),
                    "tool_output": result.get("result"),
                    "duration_ms": (time.monotonic() - started) * 1000,
                }
                await self._emit("PostToolUse", payload, call.name)
        return "execution", call, result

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

    async def _success_output(self, call: ParsedToolCall, tool: Tool, value: Any) -> Dict[str, Any]:
        is_content, output = await self._model_output_value(call, tool, value)
        return self._output(call.id, output if is_content else json_dumps(output))

    def _tool_event(self, kind: str, call_id: str, **fields: Any) -> None:
        self._push({"type": kind, "toolCallId": call_id, "tool_call_id": call_id, **fields})

    def _broadcast_result(self, call_id: str, name: str, result: Any) -> None:
        self._tool_event(
            "tool.result", call_id, toolName=name, tool_name=name, source=self._source_of(name), result=result
        )

    def _fail_call(self, call: ParsedToolCall, message: str) -> Dict[str, Any]:
        self._broadcast_result(call.id, call.name, {"error": message})
        return self._error_output(call.id, message)

    async def _execute_round_call(
        self, call: ParsedToolCall, context: Mapping[str, Any], round_: _Round
    ) -> Optional[Callable[[], Awaitable[Optional[Dict[str, Any]]]]]:
        """Execute one call of a round. Returns a function that reports the outcome.

        Execution is parallel but reporting is not: the round calls these in call order, so
        events and outputs are stable. None for calls this round does not resolve.
        """
        denial = self._hook_denied.pop(call.id, None)
        if denial is not None and self._is_executable(call):
            return self._constant(self._error_output(call.id, denial))
        if call.name == TASK_TOOL_NAME and self._task_tool_active():
            # Engine bookkeeping, not user work: no gates, deadline, or tool hooks.
            answer = await self._answer_task_call(call)
            return self._constant(answer)
        tool = self._find_tool(call.name)
        if tool is None or not is_auto_resolvable_tool(tool):
            return None

        def on_preliminary(call_id: str, value: Any) -> None:
            self._tool_event("tool.preliminary_result", call_id, toolName=call.name, tool_name=call.name, result=value)

        signal, timeout_ms = self._tool_signal(tool, call.id)
        binding = _RunBinding()
        # Background bodies take their tool's gate for their real duration, later. Taking it
        # here as well would let them block a later round's dispatch.
        background = is_unified_tool(tool) and get_tool_function(tool).get("lifecycle") == "background"
        release: Optional[Callable[[], None]] = None
        try:
            release = await acquire_all([self._round_gate, None if background else self._tool_gate(tool)])
            work = self._run_tool(tool, call, context, signal, binding, on_preliminary=on_preliminary)
            outcome = await self._race_deadline(work, call.name, timeout_ms, signal)
        finally:
            if release is not None:
                release()
            self._tool_signals.pop(call.id, None)

        if outcome is _TIMED_OUT:
            message = f'Tool "{call.name}" timed out after {timeout_ms}ms'
            output = self._output(call.id, json_dumps({"error": message, "code": ToolTimeoutError.code}))

            async def report_timeout() -> Dict[str, Any]:
                self._broadcast_result(call.id, call.name, {"error": message})
                return output

            return report_timeout

        kind, effective, value = outcome
        if kind == "hook_blocked":
            return self._constant(self._error_output(call.id, value))
        if is_async_tool_invocation(value):
            # Started now, not when reported, so grace windows of one round overlap.
            escaped = asyncio.ensure_future(
                self._handle_invocation(tool, effective, value, signal, timeout_ms, binding)
            )

            async def report_async() -> Dict[str, Any]:
                output, deferred = await escaped
                round_.executed.append(effective)
                if deferred is not None:
                    round_.deferred.append(deferred)
                return output

            return report_async

        async def report() -> Optional[Dict[str, Any]]:
            if kind == "parse_error":
                return self._fail_call(call, value)
            if value is None:
                round_.paused.append(call)
                return None
            if value.get("error") is not None:
                return self._fail_call(call, str(value["error"]))
            round_.executed.append(effective)
            self._broadcast_result(call.id, call.name, value.get("result"))
            return await self._success_output(effective, tool, value.get("result"))

        return report

    @staticmethod
    def _constant(output: Dict[str, Any]) -> Callable[[], Awaitable[Optional[Dict[str, Any]]]]:
        async def report() -> Dict[str, Any]:
            return output

        return report

    async def _execute_round(self, calls: Sequence[ParsedToolCall], context: Mapping[str, Any]) -> _Round:
        """Execute a round's calls in parallel; report outputs in call order."""
        round_ = _Round()
        settled = await asyncio.gather(
            *(self._execute_round_call(call, context, round_) for call in calls), return_exceptions=True
        )
        for call, report in zip(calls, settled, strict=True):
            if isinstance(report, BaseException):
                output: Optional[Dict[str, Any]] = self._fail_call(call, str(report))
            else:
                output = await report() if report is not None else None
            if output is not None:
                round_.outputs.append(output)
                self._push({"type": "tool.call_output", "output": output})
        return round_

    # -- async tools ---------------------------------------------------------

    def _async_option(self, name: str, default: Any) -> Any:
        value = (self.options.get("async_tools") or {}).get(name)
        return default if value is None else value

    def _ensure_registry(self) -> AsyncToolRegistry:
        if self._registry is None:
            self._registry = AsyncToolRegistry()
        return self._registry

    def _placeholder(self, invocation: AsyncToolInvocation, task_id: str) -> Dict[str, Any]:
        """The pending output that pairs an escaped call at once; providers reject unpaired
        calls. Its note tells the model how to follow the task."""
        checkins = self._async_option("checkins", True) is not False
        payload: Dict[str, Any] = {"status": "pending", "taskId": task_id}
        if invocation.poll_after_ms is not None:
            payload["pollAfterMs"] = invocation.poll_after_ms
        if checkins:
            payload["check"] = True
            directive = (
                "The result will be delivered to you automatically when ready. To check progress, steer, or cancel, "
                f'call the task tool with {{ "taskId": "{task_id}" }}. Keep working on other steps meanwhile.'
            )
        else:
            directive = (
                "The result will be delivered to you automatically when ready — "
                "do not call this tool again to check on it."
            )
        ack = invocation.ack
        if isinstance(ack, Mapping):
            payload.update(ack)
        payload["note"] = f"{ack if isinstance(ack, str) else 'Started.'} {directive}"
        return payload

    async def _register_deferred(
        self, call: ParsedToolCall, tool: Tool, invocation: AsyncToolInvocation
    ) -> Tuple[ToolTask, PendingAsyncTool]:
        fingerprint = await compute_tool_fingerprint(tool)
        live = self._ensure_registry().track_deferred(
            call_id=call.id,
            task_id=invocation.task_id,
            name=call.name,
            tool_fingerprint=fingerprint,
            expires_at=invocation.expires_at,
            poll_after_ms=invocation.poll_after_ms,
        )
        return live, PendingAsyncTool(
            call_id=call.id,
            task_id=invocation.task_id,
            name=call.name,
            mode="defer",
            status="working",
            started_at=live.started_at,
            expires_at=invocation.expires_at,
            poll_after_ms=invocation.poll_after_ms,
            tool_fingerprint=fingerprint,
        )

    def _broadcast_started(self, call: ParsedToolCall, mode: str, task_id: str, ack: Any) -> None:
        fields = {"toolName": call.name, "tool_name": call.name, "taskId": task_id, "task_id": task_id, "mode": mode}
        self._tool_event("tool.async_started", call.id, **fields, **({"ack": ack} if ack is not None else {}))

    def _broadcast_settled(self, task: SettledToolTask, delivery: str) -> None:
        fields: Dict[str, Any] = {"taskId": task.task_id, "task_id": task.task_id, "status": task.status}
        if task.status == "completed":
            fields["result"] = task.result
        if task.error is not None:
            fields["error"] = task.error
        self._tool_event("tool.async_settled", task.call_id, **fields, delivery=delivery)

    def _duplicate_task_error(self, call: ParsedToolCall, task_id: str) -> Optional[str]:
        """Results are matched by task id, so a reused one would leave a call unresolvable."""
        saved = (self._state.pending_async_tools if self._state is not None else None) or []
        live = self._registry.get_task(task_id) if self._registry is not None else None
        duplicate = live or next((t for t in saved if t.task_id == task_id), None)
        if duplicate is None or duplicate.call_id == call.id:
            return None
        return (
            f'Tool "{call.name}": ctx["defer"]() task_id "{task_id}" is already in use by another pending task in this '
            f"conversation (call {duplicate.call_id}). Task ids must be unique per conversation — include a per-call "
            "component (e.g. the ticket id plus your call_id)."
        )

    async def _handle_invocation(
        self,
        tool: Tool,
        call: ParsedToolCall,
        invocation: AsyncToolInvocation,
        signal: CancelSignal,
        timeout_ms: Optional[float],
        binding: _RunBinding,
    ) -> Tuple[Dict[str, Any], Optional[PendingAsyncTool]]:
        """Turn an escaped call into an output: its result when background work beats the
        grace window, otherwise a placeholder. Also returns a deferred task to pause on."""
        registry = self._ensure_registry()
        if invocation.async_mode == "defer":
            error = self._duplicate_task_error(call, invocation.task_id)
            if error is not None:
                return self._fail_call(call, error), None
            live, task = await self._register_deferred(call, tool, invocation)
            binding.bind(live)
            self._broadcast_started(call, "defer", invocation.task_id, invocation.ack)
            return self._output(call.id, json_dumps(self._placeholder(invocation, invocation.task_id))), task

        assert invocation.run is not None
        live = ToolTask(
            task_id=registry.generate_task_id(),
            call_id=call.id,
            tool_name=call.name,
            tool_fingerprint=await compute_tool_fingerprint(tool),
            mode="agent" if is_agent_tool(tool) else "background",
            controller=signal,
            limits=get_tool_function(tool).get("log_limits"),
            input=self._hook_input(None, call),
        )
        binding.bind(live)
        # Reachable for steering and cancellation from the start, even with a long grace window.
        registry.register(live)
        work = asyncio.ensure_future(self._run_background(tool, invocation.run, signal))
        self._keep_running(work)

        if invocation.grace_ms > 0:
            settled = await self._race_grace(work, call.name, invocation.grace_ms, timeout_ms, signal)
            if settled is not _GRACE_ELAPSED:
                registry.untrack(call.id)
                ok, value = settled
                if not ok:
                    return self._fail_call(call, str(value)), None
                self._broadcast_result(call.id, call.name, value)
                return await self._success_output(call, tool, value), None

        registry.track_background(live, work, timeout_ms=timeout_ms)
        self._broadcast_started(call, live.mode, live.task_id, invocation.ack)
        return self._output(call.id, json_dumps(self._placeholder(invocation, live.task_id))), None

    async def _race_grace(
        self,
        work: "asyncio.Future[Any]",
        tool_name: str,
        grace_ms: float,
        timeout_ms: Optional[float],
        signal: CancelSignal,
    ) -> Any:
        """`(ok, value_or_error)` when the work settles or times out within the grace window."""
        expires_first = timeout_ms is not None and 0 < timeout_ms < grace_ms
        await asyncio.wait({work}, timeout=(timeout_ms if expires_first and timeout_ms else grace_ms) / 1000)
        if work.done():
            if work.cancelled():
                return False, "Task cancelled"
            error = work.exception()
            return (False, error) if error is not None else (True, work.result())
        if not expires_first:
            return _GRACE_ELAPSED
        timeout = ToolTimeoutError(f'Tool "{tool_name}" timed out after {timeout_ms}ms')
        signal.abort(timeout)
        return False, timeout

    async def _run_background(self, tool: Tool, run: Callable[[], Awaitable[Any]], signal: CancelSignal) -> Any:
        """Run a background body under its tool's gate, then the shared pool. In that order: a
        saturated tool must queue on its own gate, not hold slots other tools need."""
        release = await acquire_all([self._tool_gate(tool), self._background_pool])
        try:
            signal.raise_if_aborted()
            return await run()
        finally:
            release()

    async def _record_settlements(self, settled: Sequence[SettledToolTask], delivered: bool = True) -> None:
        """Note outcomes on state. Entries keep a terminal status rather than being
        removed, so a late external resolution is recognized as a duplicate."""
        if self._state is None:
            return
        terminal = {t.call_id: t.status if t.status in ("completed", "cancelled") else "failed" for t in settled}
        updates: Dict[str, Any] = {}
        if delivered:
            updates["settled_async_call_ids"] = [*(self._state.settled_async_call_ids or []), *terminal]
        if self._state.pending_async_tools is not None:
            updates["pending_async_tools"] = [
                dataclasses.replace(entry, status=terminal.get(entry.call_id, entry.status))
                for entry in self._state.pending_async_tools
            ]
        self._state = update_state(self._state, updates)

    @staticmethod
    def _settled_message(settled: Sequence[SettledToolTask]) -> str:
        lines = [TASK_RESULT_BOUNDARY]
        for task in settled:
            envelope: Dict[str, Any] = {
                "type": "tool_task_result",
                "tool": task.name,
                "taskId": task.task_id,
                "callId": task.call_id,
                "status": task.status,
            }
            if task.status == "completed":
                envelope["result"] = task.result
            if task.error is not None:
                envelope["error"] = task.error
            lines.append(json_dumps(envelope))
        return "\n".join(lines)

    async def _deliver_settled(self) -> bool:
        """Inject results that settled since the last delivery as a user message. Called only
        after a fully paired round, where a user message is valid history."""
        settled = self._registry.take_settled() if self._registry is not None else []
        if not settled:
            return False
        for task in settled:
            self._broadcast_settled(task, "injected")
            if task.status == "completed":
                self._broadcast_result(task.call_id, task.name, task.result)
            await self._emit_settled_hooks(task)
        await self._record_settlements(settled)
        await self._inject_user_message(self._settled_message(settled))
        if self._doom_monitor is not None:
            # A delivery is progress: "still waiting" between deliveries is not a loop.
            self._doom_monitor.reset_text_streak()
        return True

    async def _emit_settled_hooks(self, task: SettledToolTask) -> None:
        if not self._hooks:
            return
        payload: Dict[str, Any] = {"tool_name": task.name, "tool_input": task.input or {}}
        try:
            if task.status == "completed":
                payload.update(tool_output=task.result, duration_ms=task.duration_ms)
                await self._emit("PostToolUse", payload, task.name)
            else:
                payload["error"] = task.error or f"Task {task.task_id} {task.status}"
                await self._emit("PostToolUseFailure", payload, task.name)
        except Exception as error:  # noqa: BLE001 - observation must not break delivery
            warnings.warn(f"[AsyncTools] PostToolUse hook threw during async settlement: {error}", stacklevel=2)

    async def _drop_settled(self) -> None:
        """Settle leftovers with no model turn left. The saved history still gets their
        outcome, so the placeholder's promise holds on the next `call_model` with this state."""
        settled = self._registry.take_settled() if self._registry is not None else []
        for task in settled:
            self._broadcast_settled(task, "dropped")
        if not settled or self._accessor is None or self._state is None:
            return
        await self._record_settlements(settled, delivered=False)
        await self._append_to_state([{"role": "user", "content": self._settled_message(settled)}])

    async def _finish_async_tasks(self, response: Any) -> Any:
        """Drain, detach, or cancel background tasks as the run ends."""
        registry = self._registry
        if registry is None or not (registry.has_in_flight() or registry.has_unharvested_settled()):
            return response
        mode = self._async_option("on_run_end", "drain")
        if mode == "cancel":
            registry.abort_all("Run ended (on_run_end: cancel)")
            await self._drop_settled()
            return response
        if mode == "detach":
            orphaned = registry.mark_working_as_orphaned()
            await self._drop_settled()
            if orphaned and self._accessor is not None and self._state is not None:
                ids = {task.call_id for task in orphaned}
                kept = [t for t in self._state.pending_async_tools or [] if t.call_id not in ids]
                await self._save_state(pending_async_tools=[*kept, *orphaned])
            return response

        # One deadline spans the whole phase; `max_drain_turns` bounds the extra turns.
        deadline = time.monotonic() + self._async_option("drain_timeout_ms", 30_000) / 1000
        for drain_turn in range(self._async_option("max_drain_turns", 2)):
            if not registry.has_unharvested_settled() and registry.has_in_flight():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                await self._race_abort(registry.drain(remaining * 1000))
            # The results must follow the assistant's last message.
            self._resolved_request = self._request_with(response)
            await self._flush_steer()
            if not await self._deliver_settled():
                break
            response = await self._retry_turn(len(self._rounds) + 1 + drain_turn)
            await self._save_response(response)
            if not (registry.has_in_flight() or registry.has_unharvested_settled()):
                break
        if registry.has_in_flight():
            registry.abort_all("Async tool drain budget exhausted at run end")
            await self._drop_settled()
        return response

    # -- the `task` tool ------------------------------------------------------

    def _task_tool_active(self) -> bool:
        return (
            self._async_option("checkins", True) is not False
            and any(is_long_running_tool(tool) for tool in self._tools)
            and not has_task_tool_name_collision(self._tools)
        )

    async def _answer_task_call(self, call: ParsedToolCall) -> Dict[str, Any]:
        """Answer the model's check, steer, result, or cancel request about a task."""
        try:
            arguments = call.arguments if call.arguments is not None else {}
            result = await self._task_action(validate_schema(TaskToolInput, arguments))
        except Exception as error:  # noqa: BLE001 - reported to the model
            return self._fail_call(call, str(error))
        self._broadcast_result(call.id, call.name, result)
        return await self._success_output(call, build_task_tool_stub(), result)

    async def _task_action(self, request: TaskToolInput) -> Any:
        task_id = request.task_id
        live = self._registry.get_task(task_id) if self._registry is not None else None
        saved = (self._state.pending_async_tools if self._state is not None else None) or []
        persisted = next((entry for entry in saved if entry.task_id == task_id), None)
        if live is None and persisted is None:
            return {
                "error": "unknown_task",
                "taskId": task_id,
                "hint": (
                    "No task with this id exists in this conversation. It may belong to another conversation, "
                    "or its record was dropped."
                ),
            }
        if request.action == "cancel":
            if live is not None and self.cancel_task(task_id, request.reason):
                return {"taskId": task_id, "status": "cancelled"}
            hint = (
                "The task has already settled."
                if live is not None
                else "This task is owned by an external system — cancel it there (or via the tool’s .cancel() method)."
            )
            return {"taskId": task_id, "error": "not_cancellable", "hint": hint}
        if request.action == "steer":
            if not request.message:
                raise ValueError("action 'steer' requires a non-empty `message`")
            if live is None or live.mode == "defer":
                hint = "This task runs in an external system — steer it there."
                return {"taskId": task_id, "error": "not_steerable", "hint": hint}
            live.send(request.message)
            return {"taskId": task_id, "steered": True}
        if request.action == "result" and live is not None and live.status != "working":
            settled: Dict[str, Any] = {"taskId": task_id, "status": live.status}
            if live.status == "completed":
                settled["result"] = live.result
            elif live.error is not None:
                settled["error"] = live.error
            return settled
        return await self._check_task(request, live, persisted)

    async def _check_task(
        self, request: TaskToolInput, live: Optional[ToolTask], persisted: Optional[PendingAsyncTool]
    ) -> Any:
        """The owning tool's `check["execute"]`, or the default views."""
        owner = self._find_tool(live.tool_name if live is not None else persisted.name if persisted else "")
        config = get_tool_function(owner).get("check") if owner is not None else None
        schema, execute = resolve_check_config(config)
        max_chars = self._async_option("max_transcript_chars", 20_000)
        params: Any = request.params or {}
        if schema is not None and request.params is not None:
            params = validate_schema(schema, request.params)

        context: Dict[str, Any] = {"number_of_turns": len(self._rounds) + 1}
        if live is not None:
            context.update(
                tool_call_status=live.status,
                accumulated_yielded_events=live.accumulated_yielded_events,
                task=_TaskHandle(live, self._ensure_registry(), max_chars),
            )
            if execute is not None:
                return await maybe_await(execute(params, context))
            return default_check_result(
                view=request.view, tail=request.tail, turn_context=context, max_transcript_chars=max_chars
            )

        # The task runs in another process: only its saved status is known, and there is no
        # handle. A custom check that then returns nothing falls back to that status.
        assert persisted is not None
        context.update(
            tool_call_status=persisted.status,
            accumulated_yielded_events=[persisted.last_log["text"]] if persisted.last_log else [],
        )
        custom = await maybe_await(execute(params, context)) if execute is not None else None
        return custom if custom is not None else persisted_task_check_result(view=request.view, pending=persisted)

    # -- starting and resuming -------------------------------------------------

    async def _resolve_context(self) -> None:
        if self.options.get("context") is not None:
            resolved = await resolve_context(self.options["context"], {"number_of_turns": 0})
            self._context_store = ToolContextStore(resolved)

    def _resolve_initial_request(self) -> "asyncio.Task[Dict[str, Any]]":
        """Resolve the turn-0 request exactly once: a paused resume inspects the input first,
        and caller functions must not run twice."""

        async def resolve() -> Dict[str, Any]:
            await self._resolve_context()
            return await self._resolve_request({"number_of_turns": 0})

        if self._initial_request is None:
            self._initial_request = asyncio.ensure_future(resolve())
        return self._initial_request

    async def _stays_paused(self, state: ConversationState) -> bool:
        """Whether a run paused for a human stays paused when no decision was passed.

        Only a recorded decision releases an approval gate. A HITL pause is also released
        by a `function_call_output` for a pending call in `input`.
        """
        pending_ids = {call.id for call in state.pending_tool_calls or []}
        if not pending_ids:
            return False
        if state.status != "awaiting_hitl":
            return True
        items = normalize_input_to_array((await self._resolve_initial_request()).get("input"))
        return not any(
            get_field(item, "type") == "function_call_output" and _call_id_of(item) in pending_ids for item in items
        )

    async def _restore(self, state: ConversationState) -> bool:
        """Adopt loaded state. True when a paused run was resumed or stays paused, so no
        initial request follows."""
        self._state = state
        self._session_id = state.id
        self._consumed_choice_key = state.consumed_forced_tool_choice_key
        deciding = bool(self._approved or self._rejected)
        if self._doom_monitor is not None and state.doom_loop is not None:
            self._doom_monitor.restore(state.doom_loop)
            steer = state.doom_loop.get("pending_steer")
            for message in steer if isinstance(steer, list) else []:
                if isinstance(message, str):
                    self.queue_user_message(message)
            verdict = state.doom_loop.get("stop_verdict")
            # A decision does not clear a stop; a fresh conversational turn does.
            if deciding and isinstance(verdict, Mapping):
                names = {field.name for field in dataclasses.fields(DoomLoopVerdict)}
                self._doom_stop = DoomLoopVerdict(**{key: verdict[key] for key in names if key in verdict})

        if state.status in ("awaiting_approval", "awaiting_hitl"):
            if deciding:
                self._resuming_paused_run = True
                if self._hooks:
                    self._hooks.set_session_id(self._session_id)
                await self._resolve_context()
                await self._apply_decisions(state)
                return True
            if await self._stays_paused(state):
                self._resuming_paused_run = True
                return True
        if state.interrupted_by:
            await self._save_state(status="in_progress", interrupted_by=None)
        # Client-tool and async-tool pauses keep their status until a request succeeds.
        self._resuming_from_client_tools = state.status == "awaiting_client_tools"
        self._resuming_from_async_tools = state.status == "awaiting_async_tools"
        return False

    async def _initialize(self) -> None:
        """Load state and make the first request (or resume a paused run)."""
        if self._accessor is not None:
            loaded = await maybe_await(self._accessor.load())
            if loaded is not None:
                if await self._restore(loaded):
                    return
            else:
                self._state = create_initial_state()
            if not (self._resuming_from_client_tools or self._resuming_from_async_tools):
                await self._save_state(status="in_progress")
        self._session_id = self._state.id if self._state is not None else generate_conversation_id()

        request = await self._resolve_initial_request()
        await self._emit_session_start()
        base_input = await self._run_user_prompt_submit(request.get("input"))

        # Hooks for caller-supplied outputs fire once: saved history only names the calls.
        history = normalize_input_to_array(self._state.messages) if self._state is not None else []
        fresh = normalize_input_to_array(base_input)
        if self._tools and fresh:
            named_calls = [item for item in history if get_field(item, "type") == "function_call"]
            hooked = await apply_on_response_received_hooks(
                [*named_calls, *fresh],
                self._tools,
                {"number_of_turns": 0},
                self._context_store,
                self.options.get("shared_context_schema"),
            )
            fresh = list(hooked[len(named_calls) :])
        if self._state is not None or fresh:
            request = {**request, "input": [*history, *fresh]}
        self._resolved_request = {**request, "stream": True}

        self._begin_tool_choice_dispatch(self._resolved_request.get("tool_choice"))
        # "resume" is reserved for requests that follow an approval or HITL decision.
        self._initial_response = await self._dispatch(self._resolved_request, "initial", 0)
        self._fresh_items = list(fresh)

    async def _apply_decisions(self, state: ConversationState) -> None:
        """Execute approved calls, reject rejected ones, and continue when none are left."""
        pending = list(state.pending_tool_calls or [])
        unsent = list(state.unsent_tool_results or [])
        seen = {result.call_id for result in unsent}
        for call in pending:
            if call.id in seen:
                raise ValueError(
                    f'Saved state has more than one tool call with call_id "{call.id}"; '
                    "refusing to resume because approvals are matched to calls by call_id."
                )
            seen.add(call.id)
        by_id = {call.id: call for call in pending}
        context = {"number_of_turns": len(self._rounds) + 1}
        gated_again: Set[str] = set()
        paused: Set[str] = set()

        for call_id in self._approved:
            if call_id not in by_id:
                continue
            call = by_id[call_id]
            if not self._is_executable(call) or self._find_tool(call.name) is None:
                unsent.append(create_rejected_result(call_id, call.name, "Tool not found or not executable"))
                continue
            if call.pre_tool_use_applied is not True:
                gate = (f"persisted:{state.previous_response_id}:{call_id}", 0)
                if not await self._prepare_call(call, context, gate):
                    by_id[call_id] = dataclasses.replace(self._prepared[call_id].call, pre_tool_use_applied=True)
                    gated_again.add(call_id)
                    continue
            result = await self._execute_unsent(call, context, run_pre_tool_use=False)
            if result is None:
                paused.add(call_id)
            else:
                unsent.append(result)

        for call_id in self._rejected:
            if call_id not in by_id:
                continue
            call = by_id[call_id]
            if call.pre_tool_use_applied is True:
                await self._emit_failure(call, "Rejected by user")
            unsent.append(create_rejected_result(call_id, call.name, "Rejected by user"))

        decided = {*self._approved, *self._rejected} - gated_again - paused
        remaining = [by_id[call.id] for call in pending if call.id not in decided]
        if any(call.id not in paused for call in remaining):
            status = "awaiting_approval"
        elif paused:
            status = "awaiting_hitl"
        else:
            status = "in_progress"
            if self._doom_stop is not None:
                self._reset_tool_choice()
        await self._save_state(status=status, pending_tool_calls=remaining or None, unsent_tool_results=unsent or None)
        self._prepared.clear()
        self._hook_denied.clear()
        # A doom-loop stop halts without a request; the outputs stay saved as unsent.
        if status == "in_progress" and self._doom_stop is None and unsent:
            await self._send_unsent(unsent)

    async def _send_unsent(self, unsent: Sequence[UnsentToolResult]) -> None:
        assert self._state is not None
        messages = append_to_messages(self._state.messages, unsent_results_to_api_format(unsent))
        await self._save_state(messages=messages, unsent_tool_results=None)
        turn_number = len(self._rounds) + 1
        request = await self._resolve_request({"number_of_turns": turn_number})
        self._resolved_request = {**request, "input": messages, "stream": True}
        self._begin_tool_choice_dispatch(self._resolved_request.get("tool_choice"))
        self._initial_response = await self._dispatch(self._resolved_request, "resume", turn_number)

    # -- the main loop -----------------------------------------------------

    async def _should_stop(self) -> bool:
        stop_when = self.options.get("stop_when")
        if stop_when is None:
            return False
        conditions = list(stop_when) if isinstance(stop_when, (list, tuple)) else [stop_when]
        return await is_stop_condition_met(conditions, [step for _, step in self._rounds])

    def _record_round(self, response: Any, calls: List[ParsedToolCall], outputs: Sequence[Dict[str, Any]]) -> None:
        names = {call.id: call.name for call in calls}
        results = [
            {
                "tool_call_id": output["callId"],
                "tool_name": names.get(output["callId"], ""),
                "source": self._source_of(names.get(output["callId"], "")),
                "result": json_loads_maybe(output["output"]),
            }
            for output in outputs
        ]
        step = StepResult(
            step_type="continue",
            text=extract_text_from_response(response),
            tool_calls=calls,
            tool_results=results,
            server_tool_results=[
                i for i in normalize_input_to_array(get_field(response, "output")) if _is_server_tool_item(i)
            ],
            response=response,
            usage=get_field(response, "usage"),
        )
        self._rounds.append((response, step))

    async def _run_round(self, response: Any, turn_number: int) -> Tuple[Optional[_Round], Dict[str, Any]]:
        """Execute a response's calls and save their outputs. The round is None when it paused."""
        context: Dict[str, Any] = {"number_of_turns": turn_number}
        if self.options.get("on_turn_start"):
            await maybe_await(self.options["on_turn_start"](dict(context)))
        await self._resolve_request_for_turn(context)
        calls = self._calls_of(response)
        round_ = await self._execute_round(calls, {**context, "turn_request": self._resolved_request})
        self._record_round(response, calls, round_.outputs)
        await self._append_to_state(round_.outputs)
        if round_.paused:
            await self._pause(response, pending_tool_calls=round_.paused, status="awaiting_hitl")
            return None, context
        if round_.deferred:
            # Placeholders pair every call; the pause lets the next turn see real results.
            await self._pause_for_async_tools(response, round_.deferred)
            return None, context
        return round_, context

    async def _apply_next_turn_params(self, executed: Sequence[ParsedToolCall]) -> None:
        if not executed or self._resolved_request is None:
            return
        params = await execute_next_turn_params_functions(executed, self._tools, self._resolved_request)
        if not params:
            return
        self._resolved_request = apply_next_turn_params_to_request(self._resolved_request, params)
        if "tool_choice" in params:
            # The new caller-level policy, not a one-turn override.
            self._resolved_request = self._configure_tool_choice(self._resolved_request)

    async def _pause_for_client_tools(self, response: Any, calls: List[ParsedToolCall]) -> None:
        """Stop on manual calls. Without a state accessor nothing is saved, and the caller
        reads the unresolved calls off the response."""
        await self._pause(response, pending_tool_calls=calls, status="awaiting_client_tools")

    async def _loop(self) -> str:
        """Drive the run to its end or a pause. Returns the session-end reason."""
        await self._ensure_initialized()
        status = self._state.status if self._state is not None else None
        if self._resuming_paused_run and status in ("awaiting_approval", "awaiting_hitl"):
            return "complete"
        if self._resuming_paused_run and self._doom_stop is not None:
            self._reset_tool_choice()
            await self._save_state()
            return "doom_loop"
        response = self._initial_response
        if response is None:
            return "complete"

        has_calls = response_has_tool_calls(response)
        self._commit_tool_choice_dispatch(has_calls)
        await self._save_response(response)
        await self._check_doom_response(response)
        if not self._tools or not has_calls:
            self._validate_final_response(response)
            self._final_response = response
            await self._mark_complete()
            return "doom_loop" if self._doom_stop is not None else "complete"

        self._assert_unique_call_ids(self._calls_of(response))
        # With no final turn, a met stop condition means none of these calls run. Know that
        # before the approval check, which would otherwise execute the auto-approved ones.
        skip_auto = self.options.get("allow_final_response") is False and await self._should_stop()
        if await self._pause_for_approval(0, response, skip_auto):
            return "complete"
        calls = self._calls_of(response)
        if not any(self._is_executable(call) for call in calls):
            await self._pause_for_client_tools(response, calls)
            return "complete"

        reason = "complete"
        turn_number = 0
        force_resume_count = 0
        while True:
            self._signal.raise_if_aborted()
            if await self._was_interrupted(response):
                return "user"
            if self._doom_stop is not None:
                await self._seal_doom_stop(response, set())
                reason = "doom_loop"
                break
            if await self._should_stop():
                if await self._run_stop_hook(force_resume_count):
                    force_resume_count += 1
                    continue
                reason = "max_turns"
                break
            calls = self._calls_of(response)
            if not calls:
                break
            self._assert_unique_call_ids(calls)
            turn_number += 1
            if await self._pause_for_approval(turn_number, response):
                return "complete"
            if not any(self._is_executable(call) for call in calls):
                await self._pause_for_client_tools(response, calls)
                return "complete"

            round_, context = await self._run_round(response, turn_number)
            if round_ is None:
                return "complete"
            resolved_ids = {output["callId"] for output in round_.outputs}
            unresolved = [call for call in calls if call.id not in resolved_ids]
            if unresolved:
                # Providers reject a follow-up whose calls are not all answered.
                await self._pause_for_client_tools(response, unresolved)
                return "complete"
            if self._doom_stop is not None:
                await self._seal_doom_stop(response, resolved_ids)
                reason = "doom_loop"
                break
            await self._flush_steer()
            await self._deliver_settled()
            await self._apply_next_turn_params(round_.executed)
            response = await self._followup(response, round_.outputs, turn_number)
            force_resume_count = 0
            if self.options.get("on_turn_end"):
                await maybe_await(self.options["on_turn_end"](dict(context), response))
            await self._save_response(response)
            await self._check_doom_response(response)

        calls = self._calls_of(response) if reason == "max_turns" else []
        if self.options.get("allow_final_response") is not False and any(self._is_executable(c) for c in calls):
            turn_number += 1
            self._assert_unique_call_ids(calls)
            if await self._pause_for_approval(turn_number, response):
                return reason
            round_, context = await self._run_round(response, turn_number)
            if round_ is None:
                return reason
            resolved_ids = {output["callId"] for output in round_.outputs}
            if self._doom_stop is not None:
                await self._seal_doom_stop(response, resolved_ids)
                reason = "doom_loop"
            else:
                await self._apply_next_turn_params(round_.executed)
                # Stubs pair manual calls in the request only; saved history must not
                # present them as real results.
                stubs = [
                    self._output(call.id, "Tool execution skipped: step limit reached.")
                    for call in calls
                    if call.id not in resolved_ids
                ]
                response = await self._final_turn(response, [*round_.outputs, *stubs], turn_number)
                if self.options.get("on_turn_end"):
                    await maybe_await(self.options["on_turn_end"](dict(context), response))
                await self._save_response(response)

        response = await self._finish_async_tasks(response)

        # Some models return an empty final turn after a tool call that was the answer.
        # Retry once, then accept it.
        tolerate_empty = bool(self._rounds) and self.options.get("strict_final_response") is not True
        if tolerate_empty and get_field(response, "output") == []:
            response = await self._retry_turn(len(self._rounds) + 1)
            await self._save_response(response)
        self._validate_final_response(response, allow_empty_output=tolerate_empty)
        self._final_response = response
        await self._mark_complete()
        return reason

    async def _run(self) -> None:
        reason = "error"
        try:
            reason = await self._loop()
        except BaseException as error:
            # A failed run must not leave tool bodies working for a dead conversation.
            self._abort_tool_work(error if isinstance(error, Exception) else RunAbortedError("Run cancelled"))
            raise
        finally:
            try:
                await self._finish_session(reason)
            finally:
                self._broadcaster.complete()

    def _ensure_initialized(self) -> "asyncio.Task[None]":
        """Start the first request once. The caller's `signal` is linked for the run's lifetime."""

        async def initialize() -> None:
            sources = (self.options.get("signal"), (self.options.get("options") or {}).get("signal"))
            self._unlinks = [link_signal(source, self._signal) for source in sources if source is not None]
            self._signal.add_listener(lambda: self._abort_tool_work(self._signal.reason))
            await self._initialize()

        if self._init_task is None:
            self._init_task = asyncio.ensure_future(initialize())
        return self._init_task

    def _ensure_run(self) -> "asyncio.Task[None]":
        """Start the whole run once."""
        if self._run_task is None:
            self._run_task = asyncio.ensure_future(self._run())
            self._run_task.add_done_callback(self._on_run_done)
        return self._run_task

    def _on_run_done(self, task: "asyncio.Task[None]") -> None:
        if not task.cancelled():
            # Getters raise it. Reading it here keeps asyncio from also logging it when the
            # last consumer was one that ends quietly or was cancelled.
            task.exception()
        self._release_signal()

    def _release_signal(self) -> None:
        """Stop watching the caller's signal once nothing it could abort is left. Detached
        tasks outlive the run and must still see it."""
        if self._run_task is not None and self._run_task.done() and not self._detached:
            unlinks, self._unlinks = self._unlinks, []
            for unlink in unlinks:
                unlink()

    # -- public surface -----------------------------------------------------

    def _unavailable_error(self) -> Exception:
        """Why there is nothing to return. A resume that left the run paused says so."""
        state = self._state
        if state is None or state.status not in ("awaiting_approval", "awaiting_hitl"):
            return RuntimeError("Response not available")
        ids = [call.id for call in state.pending_tool_calls or []]
        listed = ", ".join(ids[:_MAX_PENDING_IDS_IN_ERROR])
        hidden = len(ids) - _MAX_PENDING_IDS_IN_ERROR
        if hidden > 0:
            listed = f"{listed}, ... ({hidden} more)"
        if state.status == "awaiting_approval":
            what = "awaiting approval"
            how = "Resume with approve_tool_calls and/or reject_tool_calls for the pending calls."
        else:
            what = "awaiting HITL input"
            how = (
                "Resume by passing a function_call_output for a pending call ID in input, or with "
                "approve_tool_calls / reject_tool_calls (approving re-runs on_tool_called)."
            )
        supplied = self.options["request"].get("input")
        dropped = callable(supplied) or bool(supplied)
        return RuntimeError(
            f"Conversation is {what} (status '{state.status}'); no response is available. "
            f"Pending tool call IDs: {listed}. {how} "
            "Use requires_approval() or get_pending_tool_calls() to inspect a paused conversation."
            + (
                " The input supplied with this call was not sent to the model and was not saved to state."
                if dropped
                else ""
            )
        )

    async def _wait_for_run(self) -> None:
        # Shielded: consumers share the run, so cancelling one (a timeout on `get_text()`,
        # say) must not cancel it for the others. `cancel()` is how to stop it.
        await asyncio.shield(self._ensure_run())

    async def get_response(self) -> Any:
        """The final response. Its `usage` covers the last model call only; see `get_usage`."""
        await self._wait_for_run()
        if self._final_response is None:
            raise self._unavailable_error()
        return self._final_response

    async def get_text(self) -> str:
        """The final response's text."""
        return extract_text_from_response(await self.get_response())

    async def _events(self) -> AsyncIterator[Any]:
        """Every event of the run, live. Raises the run's error, if any, once they are read."""
        consumer = self._broadcaster.create_consumer()
        self._ensure_run()
        try:
            async for event in consumer:
                yield event
        finally:
            await consumer.aclose()
        await self._wait_for_run()
        if self._final_response is None:
            raise self._unavailable_error()

    async def get_text_stream(self) -> AsyncIterator[str]:
        """Text deltas from every turn. A response that was not streamed yields its text whole."""
        streamed = False
        async for event in self._events():
            kind = str(get_field(event, "type"))
            streamed = streamed or kind.startswith("response.")
            if kind == "response.output_text.delta":
                yield str(get_field(event, "delta", ""))
        text = "" if streamed else extract_text_from_response(self._final_response)
        if text:
            yield text

    async def get_reasoning_stream(self) -> AsyncIterator[str]:
        """Reasoning deltas from every turn."""
        async for event in self._events():
            if get_field(event, "type") == "response.reasoning_text.delta":
                yield str(get_field(event, "delta", ""))

    async def get_tool_stream(self) -> AsyncIterator[Dict[str, Any]]:
        """Tool activity: argument deltas, preliminary results, results, outputs, and turn boundaries."""
        renamed = {
            "tool.preliminary_result": "preliminary_result",
            "tool.result": "tool_result",
            "tool.call_output": "tool_call_output",
        }
        async for event in self._events():
            kind = get_field(event, "type")
            if kind == "response.function_call_arguments.delta":
                yield {"type": "delta", "content": get_field(event, "delta", "")}
            elif kind in renamed:
                yield {**{k: v for k, v in event.items() if k != "timestamp"}, "type": renamed[kind]}
            elif kind in {"turn.start", "turn.end"}:
                yield dict(event)

    async def _wait_until_initialized(self) -> None:
        try:
            await asyncio.shield(self._ensure_initialized())
        except Exception:
            await self._wait_for_run()  # tears the session down, then raises the same error

    async def _first_response(self) -> Any:
        """The first response, without executing any tool it asks for."""
        await self._wait_until_initialized()
        if self._initial_response is None:
            raise self._unavailable_error()
        return self._initial_response

    async def _first_response_events(self) -> AsyncIterator[Any]:
        """The first response's events, live, without executing tools."""
        consumer = self._broadcaster.create_consumer()

        def on_initialized(task: "asyncio.Task[None]") -> None:
            if task.cancelled() or task.exception() is not None or self._initial_response is None:
                # No further events will come. Running to the end closes the stream.
                self._ensure_run()

        self._ensure_initialized().add_done_callback(on_initialized)
        try:
            async for event in consumer:
                if get_field(event, "type") == "turn.end":
                    break
                yield event
        finally:
            await consumer.aclose()
        await self._first_response()

    async def get_tool_calls_stream(self) -> AsyncIterator[ParsedToolCall]:
        """The first response's tool calls, each once its arguments are final. Does not
        execute them. Calls appear before the response's status is known."""
        seen: Set[str] = set()
        async for call in build_tool_call_stream(self._first_response_events()):
            seen.add(call.id)
            yield call
        for call in self._calls_of(self._initial_response):
            if call.id not in seen:
                yield call

    async def get_tool_calls(self) -> List[ParsedToolCall]:
        """The first response's tool calls. Does not execute them."""
        return list(self._calls_of(await self._first_response()))

    async def get_full_responses_stream(self) -> AsyncIterator[Any]:
        """Every event: API stream events, tool events, and turn boundaries."""
        async for event in self._events():
            yield event

    def _unstreamed_output(self, event: Any) -> List[Any]:
        """The output of a response that arrived whole, given its `turn.end` event."""
        response = next((response for end, response in self._unstreamed if end is event), None)
        return normalize_input_to_array(get_field(response, "output")) if response is not None else []

    async def get_new_messages_stream(self) -> AsyncIterator[Any]:
        """Cumulative snapshots of the first response's messages, then each round's tool
        calls and outputs, unresolved manual calls, and the final message.

        `get_items_stream` covers every item type and turn.
        """
        yielded_call_ids: Set[Any] = set()
        in_first_response = True
        in_progress: Dict[str, Any] = {}
        async for event in self._events():
            kind = str(get_field(event, "type"))
            if kind == "tool.call_output":
                output = get_field(event, "output")
                for item in self._call_items_with(output["callId"]):
                    if _call_id_of(item) not in yielded_call_ids:
                        yielded_call_ids.add(_call_id_of(item))
                        yield item
                yield output
            elif in_first_response and kind == "turn.end":
                in_first_response = False
                for item in self._unstreamed_output(event):
                    if get_field(item, "type") == "message":
                        yield item
            elif in_first_response and kind in items_stream_handlers:
                item = items_stream_handlers[kind](event, in_progress)
                if get_field(item, "type") == "message" and kind != "response.output_item.added":
                    yield item

        # Rounds whose calls produced no output (a paused HITL tool).
        for response, _step in self._rounds:
            for item in normalize_input_to_array(get_field(response, "output")):
                if get_field(item, "type") == "function_call" and _call_id_of(item) not in yielded_call_ids:
                    yielded_call_ids.add(_call_id_of(item))
                    yield item

        final_output = normalize_input_to_array(get_field(self._final_response, "output"))
        for item in final_output:
            if get_field(item, "type") != "function_call" or _call_id_of(item) in yielded_call_ids:
                continue
            tool = self._find_tool(get_field(item, "name"))
            if tool is not None and is_manual_tool(tool):
                yielded_call_ids.add(_call_id_of(item))
                yield item
        if self._rounds:
            message = next((item for item in final_output if get_field(item, "type") == "message"), None)
            if message is not None:
                yield message

    def _call_items_with(self, call_id: str) -> List[Any]:
        """The `function_call` items of the response that made this call."""
        for response, calls in reversed(self._parsed_responses):
            if any(call.id == call_id for call in calls):
                return [item for item in get_field(response, "output") if get_field(item, "type") == "function_call"]
        return []

    async def get_items_stream(self) -> AsyncIterator[Any]:
        """Every output item of every turn, as cumulative snapshots: the same id is yielded
        again as its content grows, and finally complete. Includes tool outputs. Only item
        types the registered tools can produce are yielded."""
        in_scope = self._item_scope()
        in_progress: Dict[str, Any] = {}
        async for event in self._events():
            kind = str(get_field(event, "type"))
            items: List[Any] = []
            if kind == "tool.call_output":
                items = [get_field(event, "output")]
            elif kind == "turn.end":
                in_progress.clear()
                items = self._unstreamed_output(event)
            elif kind in items_stream_handlers:
                items = [items_stream_handlers[kind](event, in_progress)]
            for item in items:
                if item is not None and in_scope(str(get_field(item, "type"))):
                    yield item

    def _item_scope(self) -> Callable[[str], bool]:
        if not self._tools:
            return lambda _kind: True
        allowed = {"message", "reasoning"}
        accept_unknown = False
        for tool in self._tools:
            if is_client_tool(tool):
                allowed |= {"function_call", "function_call_output"}
                continue
            kind = str(get_field(tool.get("config"), "type"))
            known = _SERVER_TOOL_OUTPUT_TYPES.get(kind)
            allowed |= known or {kind}
            accept_unknown = accept_unknown or known is None
        client_types = {"function_call", "function_call_output"}
        return lambda kind: kind in allowed or (accept_unknown and kind not in client_types)

    async def get_context_updates(self) -> AsyncIterator[Dict[str, Any]]:
        """A full context snapshot each time a tool changes it, live."""
        await self._wait_until_initialized()
        run = self._ensure_run()
        store = self._context_store
        if store is None:
            return
        updates = ToolEventBroadcaster("active-consumers")
        consumer = updates.create_consumer()
        unsubscribe = store.subscribe(updates.push)
        run.add_done_callback(lambda _task: updates.complete())
        try:
            async for snapshot in consumer:
                yield snapshot
        finally:
            unsubscribe()
            await consumer.aclose()

    async def get_full_chat_stream(self) -> AsyncIterator[Dict[str, Any]]:
        async for delta in self.get_text_stream():
            yield {"type": "content.delta", "delta": delta}
        yield {"type": "message.complete", "response": await self.get_response()}

    async def requires_approval(self) -> bool:
        """Whether the conversation waits on the caller: a decision, a HITL or manual tool
        output, or an external task. Branch on `(await get_state()).status` for the kind."""
        await self._inspect()
        state = self._state
        return state is not None and (str(state.status).startswith("awaiting_") or bool(state.pending_tool_calls))

    async def _inspect(self) -> None:
        """Settle the run so its state can be read. On a run resumed from a pause this stops
        after the resume request: looking must not execute further tools."""
        if self._run_task is None:
            try:
                await asyncio.shield(self._ensure_initialized())
            except Exception:
                pass  # raised, after teardown, by the run below
            else:
                if self._resuming_paused_run:
                    return
        await self._wait_for_run()

    async def get_pending_tool_calls(self) -> List[ParsedToolCall]:
        await self._inspect()
        return list(self._state.pending_tool_calls or []) if self._state is not None else []

    async def get_state(self) -> ConversationState:
        await self._inspect()
        if self._state is None:
            raise RuntimeError("State not initialized. Make sure a state accessor was provided to call_model.")
        return self._state

    async def get_doom_loop_verdict(self) -> Optional[DoomLoopVerdict]:
        """The verdict that stopped this run, or None."""
        await self._inspect()
        return self._doom_stop

    async def get_usage(self) -> Dict[str, Any]:
        """Token and cost totals over every model call of the run (`SessionUsageTotals`).

        Unlike the other getters it does not raise when the run failed: tokens were spent
        either way, and totals so far are returned. `cost` is present only when the server
        reported one.
        """
        # In its own task, so cancelling the caller neither cancels the run nor looks like it failed.
        inspection = asyncio.ensure_future(self._inspect())
        await asyncio.wait({inspection})
        error = "cancelled" if inspection.cancelled() else inspection.exception()
        if error is not None:
            warnings.warn(f"[get_usage] run failed; reporting totals accrued so far: {error}", stacklevel=2)
        return self._usage_totals()

    def cancel(self) -> "asyncio.Future[None]":
        """Cancel the run: the in-flight request, tool executions (their `ctx["signal"]`
        fires), and background tasks.

        Takes effect at once. Await the result to wait for the teardown.
        """
        reason = RunAbortedError("Cancelled via ModelResult.cancel()")
        self._signal.abort(reason)
        self._abort_tool_work(reason)
        tasks = [task for task in (self._run_task, self._init_task) if task is not None and not task.done()]
        for task in tasks:
            task.cancel()

        async def finish() -> None:
            if tasks:
                await asyncio.wait(tasks)

        return asyncio.ensure_future(finish())

    def get_async_tasks(self) -> List[PendingAsyncTool]:
        """Every background and deferred task this run tracked, settled ones included."""
        return self._registry.snapshot() if self._registry is not None else []

    def cancel_task(self, task_id: str, reason: Optional[str] = None) -> bool:
        """Cancel one working in-process task. The model is told at the next delivery."""
        return self._registry.cancel_task(task_id, reason) if self._registry is not None else False

    def send_to_task(self, task_id: str, message: Any) -> bool:
        """Steer a running in-process task. Raises for deferred tasks: steer those where they run."""
        return self._registry.send_to_task(task_id, message) if self._registry is not None else False

    def queue_user_message(self, text: str) -> None:
        """Add a user message before the next model request, never between a call and its
        output. Not delivered if the run makes no further request."""
        if text not in self._pending_steer:
            self._pending_steer.append(text)
