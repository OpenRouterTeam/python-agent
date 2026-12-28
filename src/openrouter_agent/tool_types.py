from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Set, Union

from typing_extensions import Literal, NotRequired, TypeAlias, TypedDict

SHARED_CONTEXT_KEY = "shared"


class ToolType(str, Enum):
    Function = "function"


class StateAccessor(Protocol):
    async def load(self) -> Optional["ConversationState"]: ...

    async def save(self, state: "ConversationState") -> None: ...


@dataclass(frozen=True)
class ParsedToolCall:
    id: str
    name: str
    arguments: Any
    # Prevent PreToolUse from running twice after an approval resume.
    pre_tool_use_applied: Optional[bool] = None


#: A parsed call saved for approval. `pre_tool_use_applied` marks that PreToolUse
#: already ran and `arguments` holds its effective input.
PendingToolCall = ParsedToolCall


@dataclass(frozen=True)
class PendingAsyncTool:
    """A pending or settled async task tracked on `ConversationState.pending_async_tools`."""

    call_id: str
    #: Caller-supplied for deferred tasks, generated for background/agent tasks.
    task_id: str
    name: str
    mode: str  # "background" | "defer" | "agent"
    status: str  # see `ToolTaskStatus`
    started_at: int
    expires_at: Optional[int] = None
    poll_after_ms: Optional[int] = None
    #: Left running when the run ended with `on_run_end="detach"`; never delivered.
    orphaned: Optional[bool] = None
    #: SHA-256 of the owning tool's name and schemas. A tool with the same name but
    #: a different contract cannot settle this task.
    tool_fingerprint: Optional[str] = None
    #: `{"at": int, "text": str}`: the last log entry, shortened to about 200 chars.
    last_log: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class DeferredHandle:
    """Returned by `ctx["defer"](task_id)`. Returning it from `run` parks the call on
    an external task until the tool's `resolve` / `fail` / `cancel` is called."""

    task_id: str
    poll_after_ms: Optional[int] = None
    expires_at: Optional[int] = None
    ack: Union[str, Dict[str, Any], None] = None


def is_deferred_handle(value: Any) -> bool:
    return isinstance(value, DeferredHandle)


@dataclass(frozen=True)
class UnsentToolResult:
    call_id: str
    name: str
    output: Any
    error: Optional[str] = None


@dataclass(frozen=True)
class PartialResponse:
    text: Optional[str] = None
    tool_calls: Optional[List[ParsedToolCall]] = None


@dataclass(frozen=True)
class ConversationState:
    id: str
    messages: Any
    status: str
    created_at: int
    updated_at: int
    previous_response_id: Optional[str] = None
    pending_tool_calls: Optional[List[ParsedToolCall]] = None
    unsent_tool_results: Optional[List[UnsentToolResult]] = None
    partial_response: Optional[PartialResponse] = None
    interrupted_by: Optional[str] = None
    #: Serialization-contract version for this state blob (see
    #: `serialize_conversation_state` / `deserialize_conversation_state`).
    #: Optional so legacy (pre-version-field) states remain constructible;
    #: absence is treated as version 1 by `deserialize_conversation_state`.
    version: Optional[int] = None
    #: Canonical key of the forced `tool_choice` this run already spent, so an
    #: unchanged choice stays relaxed after a pause.
    consumed_forced_tool_choice_key: Optional[str] = None
    #: Doom-loop detector state (plain JSON). None when detection is off.
    doom_loop: Optional[Dict[str, Any]] = None
    #: Async tasks whose placeholder was sent to the model. Settled entries stay,
    #: with a terminal status, so a replayed resolution is recognized.
    pending_async_tools: Optional[List[PendingAsyncTool]] = None
    #: Calls whose async result was already delivered.
    settled_async_call_ids: Optional[List[str]] = None


@dataclass(frozen=True)
class StepResult:
    step_type: str
    text: str
    tool_calls: List[ParsedToolCall]
    tool_results: List[Any]
    response: Any
    server_tool_results: Optional[List[Any]] = None
    usage: Any = None
    finish_reason: Optional[str] = None
    warnings: Optional[List[Any]] = None
    experimental_provider_metadata: Optional[Mapping[str, Any]] = None


StopCondition = Callable[[Dict[str, Sequence[StepResult]]], Any]
StopWhen = Union[StopCondition, Sequence[StopCondition]]


class ToModelOutputResult(TypedDict, total=False):
    type: Literal["content", "json"]
    value: object


ToModelOutputFunction = Callable[[Dict[str, Any]], Any]
ToolApprovalCheck = Callable[[Any, Mapping[str, Any]], Any]
ToolHasApproval = bool

#: How a `run` tool's execution relates to the tool round.
ToolLifecycle: TypeAlias = Literal["sync", "background", "deferred"]
#: Computes a call's doom-loop identity from its validated arguments. None exempts the call.
ToolLoopKeyFn: TypeAlias = Callable[[Any], Any]
#: A function, a list of field names, or `False` to exempt the tool.
ToolLoopKey: TypeAlias = Union[ToolLoopKeyFn, Sequence[str], Literal[False]]
#: Text or fields merged into an async tool's pending placeholder, or a function of the input.
AsyncToolAck: TypeAlias = Union[str, Dict[str, Any], Callable[[Any], Union[str, Dict[str, Any]]]]
#: `True`, or `{"schema": ..., "execute": fn(params, turn_context)}`. `params` come
#: from the model: declare a schema whenever `execute` has side effects.
ToolCheckConfig: TypeAlias = Union[Literal[True], Mapping[str, Any]]


class ToolFunction(TypedDict, total=False):
    name: str
    description: str
    input_schema: object
    output_schema: object
    event_schema: object
    context_schema: object
    require_approval: Union[bool, ToolApprovalCheck]
    execute: Union[Callable[..., object], Literal[False]]
    on_tool_called: Callable[..., object]
    on_response_received: Callable[..., object]
    to_model_output: ToModelOutputFunction
    next_turn_params: Mapping[str, Callable[..., object]]
    #: JSON Schema sent to the model instead of one generated from `input_schema`.
    wire_input_schema: Mapping[str, Any]
    strict: Optional[bool]
    loop_key: ToolLoopKey
    #: Bounds the round's wait for one execution, not the tool body.
    timeout_ms: float
    max_concurrency: int


class UnifiedToolFunction(ToolFunction, total=False):
    """A `run`-based tool. See `tool`."""

    run: Callable[..., object]
    lifecycle: ToolLifecycle
    ack: AsyncToolAck
    grace_ms: float
    poll_after_ms: int
    check: ToolCheckConfig
    log_limits: Mapping[str, int]
    kind: Literal["agent"]


class McpToolAnnotations(TypedDict, total=False):
    """Hints an MCP server attaches to a tool, with the spec's key names.

    A server can misreport them. An absent hint has the MCP default, which is
    True for `destructiveHint` and `openWorldHint`: compare against the default.
    """

    title: str
    readOnlyHint: bool
    destructiveHint: bool
    idempotentHint: bool
    openWorldHint: bool


class ClientTool(TypedDict, total=False):
    type: Literal["function"]
    function: Dict[str, Any]


ServerToolConfig: TypeAlias = Mapping[str, object]


class ServerTool(TypedDict):
    _brand: Literal["server-tool"]
    config: Dict[str, Any]
    #: Tool-set identity. Defaults to `server:{type}`; absent on hand-built tools.
    id: NotRequired[str]


ServerToolBase: TypeAlias = ServerTool


Tool: TypeAlias = Union[ClientTool, ServerTool]
ManualTool: TypeAlias = ClientTool
HITLTool: TypeAlias = ClientTool
HITLToolFunction: TypeAlias = ToolFunction
ToolWithExecute: TypeAlias = ClientTool
ToolWithGenerator: TypeAlias = ClientTool
UnifiedTool: TypeAlias = ClientTool


class ToolExecutionResult(TypedDict, total=False):
    tool_call_id: str
    tool_name: str
    #: Origin of the tool: "mcp" for tools branded via `mark_mcp` (wrapped
    #: from a remote MCP server, whose result is untyped), "client" for
    #: locally-defined tools. See `is_mcp_tool` / `mark_mcp`.
    source: Literal["client", "mcp"]
    result: object
    error: BaseException


ToolExecutionResultUnion: TypeAlias = ToolExecutionResult


class ToolOutputContentItem(TypedDict, total=False):
    type: str
    text: str
    image_url: str
    file_id: str


class ToolPreliminaryResultEvent(TypedDict, total=False):
    type: Literal["tool.preliminary_result", "preliminary_result"]
    toolCallId: str
    tool_call_id: str
    toolName: str
    tool_name: str
    result: object
    timestamp: int


class ToolResultEvent(TypedDict, total=False):
    type: Literal["tool.result", "tool_result"]
    toolCallId: str
    tool_call_id: str
    toolName: str
    tool_name: str
    #: Origin of the tool result: "mcp" for MCP-branded tools, "client"
    #: otherwise. See `is_mcp_tool` / `mark_mcp`.
    source: Literal["client", "mcp"]
    result: object
    timestamp: int


class ToolCallOutputEvent(TypedDict, total=False):
    type: Literal["tool.call_output", "tool_call_output"]
    output: object
    timestamp: int


class ToolAsyncStartedEvent(TypedDict, total=False):
    """A background or deferred call escaped its round; the model got a placeholder."""

    type: Literal["tool.async_started"]
    toolCallId: str
    tool_call_id: str
    toolName: str
    tool_name: str
    taskId: str
    task_id: str
    mode: str
    ack: object
    timestamp: int


class ToolAsyncSettledEvent(TypedDict, total=False):
    """An async task settled. `delivery` says how the outcome reached the model."""

    type: Literal["tool.async_settled"]
    toolCallId: str
    tool_call_id: str
    taskId: str
    task_id: str
    status: Literal["completed", "failed", "cancelled", "timed_out", "expired"]
    result: object
    error: str
    delivery: Literal["injected", "pending_resume", "dropped"]
    timestamp: int


class TurnStartEvent(TypedDict, total=False):
    type: Literal["turn.start"]
    turnNumber: int
    turn_number: int
    timestamp: int


class TurnEndEvent(TypedDict, total=False):
    type: Literal["turn.end"]
    turnNumber: int
    turn_number: int
    timestamp: int


ToolStreamEvent: TypeAlias = Union[
    ToolPreliminaryResultEvent,
    ToolResultEvent,
    ToolCallOutputEvent,
    ToolAsyncStartedEvent,
    ToolAsyncSettledEvent,
    TurnStartEvent,
    TurnEndEvent,
]
ResponseStreamEvent: TypeAlias = Union[ToolStreamEvent, Mapping[str, object]]
EnhancedResponseStreamEvent = ResponseStreamEvent
ChatStreamEvent: TypeAlias = Mapping[str, object]
TurnContext: TypeAlias = Dict[str, Any]
ContextInput = Union[Mapping[str, Any], Callable[[TurnContext], Any]]
NextTurnParamsContext: TypeAlias = Dict[str, Any]
NextTurnParamsFunctions = Mapping[str, Callable[[Any, NextTurnParamsContext], Any]]
ServerToolType = str
ServerToolResultItem: TypeAlias = Mapping[str, object]
ToolResultItem: TypeAlias = Mapping[str, object]
Warning: TypeAlias = Mapping[str, object]


class DeferOptions(TypedDict, total=False):
    """Keyword arguments of `ctx["defer"](task_id, ...)`."""

    poll_after_ms: int
    expires_at: int
    ack: Union[str, Dict[str, Any]]


class ServerToolOptions(TypedDict, total=False):
    """Options of `server_tool`."""

    id: str


class ToolTaskHandle(Protocol):
    """A running task, as `check["execute"]` sees it in `turn_context["task"]`."""

    @property
    def task_id(self) -> str: ...
    @property
    def tool_name(self) -> str: ...
    @property
    def mode(self) -> str: ...
    def status(self) -> str: ...
    def status_view(self) -> Dict[str, Any]: ...
    def tail_logs(self, n: int) -> List[Any]: ...
    def transcript(self, max_chars: Optional[int] = None) -> str: ...
    def send(self, message: Any) -> None: ...
    def cancel(self, reason: Optional[str] = None) -> bool: ...


#: The `ctx` dict passed to `run`. See `build_tool_run_context` for its keys.
ToolRunContext: TypeAlias = Dict[str, Any]
#: Upstream narrows these by tool name at compile time; Python keeps the wide shapes.
InferToolName: TypeAlias = str
BuiltinTaskToolEvent: TypeAlias = ToolResultEvent
CorrelatedResponseStreamEvent: TypeAlias = ResponseStreamEvent
CorrelatedToolEventUnion: TypeAlias = Union[ToolPreliminaryResultEvent, ToolResultEvent]
CorrelatedToolPreliminaryResultEvent: TypeAlias = ToolPreliminaryResultEvent
CorrelatedToolResultEvent: TypeAlias = ToolResultEvent
CorrelatedToolStreamEvent: TypeAlias = ToolStreamEvent
CorrelatedToolStreamPreliminaryUnion: TypeAlias = ToolPreliminaryResultEvent


class Hook(Protocol):
    def sdk_init(self, configuration: object) -> object: ...


OpenRouterOptions: TypeAlias = Dict[str, Any]
SDKOptions: TypeAlias = Dict[str, Any]


class CallModelInput(TypedDict, total=False):
    model: str
    input: object
    tools: Sequence[Tool]
    stop_when: StopWhen
    state: StateAccessorLike
    require_approval: ToolApprovalCheck
    approve_tool_calls: Sequence[str]
    reject_tool_calls: Sequence[str]
    context: ContextInput
    shared_context_schema: object
    allow_final_response: Union[bool, str]
    active_tools: Sequence[str]
    stream_replay: Literal["full", "active-consumers"]
    doom_loop: object
    signal: object
    tool_timeout_ms: float
    tool_concurrency: Union[int, Mapping[str, int]]
    async_tools: Mapping[str, object]


CallModelInputWithState = CallModelInput


class ResolvedCallModelInput(TypedDict, total=False):
    model: str
    input: object
    tools: Sequence[Mapping[str, object]]
    stream: bool


GetResponseOptions: TypeAlias = Dict[str, Any]
StreamableOutputItem: TypeAlias = Mapping[str, object]
StateAccessorLike = StateAccessor
HasApprovalTools = bool
InferToolEvent: TypeAlias = object
InferToolEventsUnion: TypeAlias = object
InferToolInput: TypeAlias = object
InferToolOutput: TypeAlias = object
InferToolOutputsUnion: TypeAlias = object
TypedToolCall = ParsedToolCall
TypedToolCallUnion = ParsedToolCall
ConversationStatus = str
ToModelOutputFunctionType = ToModelOutputFunction


def is_server_tool(tool: Mapping[str, Any]) -> bool:
    return tool.get("_brand") == "server-tool"


def is_client_tool(tool: Mapping[str, Any]) -> bool:
    return not is_server_tool(tool)


#: A client tool additionally branded as originating from an MCP server (see
#: `mark_mcp`). Purely a structural marker: it does not change execution or
#: wire serialization, only how `is_mcp_tool` and the `source` field on tool
#: results discriminate it from a precisely-typed client tool.
McpBranded = Mapping[str, Any]


def is_mcp_tool(tool: Mapping[str, Any]) -> bool:
    """Type guard: true if the tool carries the additive MCP brand (see
    `mark_mcp`)."""
    return bool(isinstance(tool, Mapping) and tool.get("_mcp") is True)


def get_tool_function(tool: Mapping[str, Any]) -> Dict[str, Any]:
    value = tool.get("function", {})
    return value if isinstance(value, dict) else {}


def find_duplicate_client_tool_name(tools: Sequence[Mapping[str, Any]]) -> Optional[str]:
    """Return the first client tool name that appears more than once, or `None`.
    Server tools have no client name and are skipped."""
    seen: Set[str] = set()
    for candidate in tools:
        if is_server_tool(candidate):
            continue
        name = get_tool_function(candidate).get("name")
        if not isinstance(name, str):
            continue
        if name in seen:
            return name
        seen.add(name)
    return None


def assert_unique_client_tool_names(tools: Optional[Sequence[Mapping[str, Any]]]) -> None:
    """Raise when two client tools share a name. Calls are dispatched by name, so a
    duplicate would let whichever tool is listed first receive arguments the model
    (or an approver) meant for the other."""
    if not tools:
        return
    name = find_duplicate_client_tool_name(tools)
    if name is not None:
        raise ValueError(
            f'Duplicate tool name "{name}": every tool passed to call_model must have a unique name. '
            "Rename one, or prefix the names of MCP tools when combining them with local tools."
        )


def is_unified_tool(tool: Mapping[str, Any]) -> bool:
    """Whether the tool is `run`-based."""
    return is_client_tool(tool) and callable(get_tool_function(tool).get("run"))


def is_long_running_tool(tool: Mapping[str, Any]) -> bool:
    """Whether the tool can outlive its round (a background or deferred lifecycle)."""
    return is_unified_tool(tool) and get_tool_function(tool).get("lifecycle", "sync") != "sync"


def is_agent_tool(tool: Mapping[str, Any]) -> bool:
    """Whether the tool was built with `tool.agent()`."""
    return is_unified_tool(tool) and get_tool_function(tool).get("kind") == "agent"


def has_execute_function(tool: Mapping[str, Any]) -> bool:
    """Whether the tool has a legacy `execute` function. `run` tools have their own dispatch."""
    fn = get_tool_function(tool)
    return is_client_tool(tool) and not is_unified_tool(tool) and callable(fn.get("execute"))


def is_generator_tool(tool: Mapping[str, Any]) -> bool:
    fn = get_tool_function(tool)
    return is_client_tool(tool) and not is_unified_tool(tool) and "event_schema" in fn


def is_regular_execute_tool(tool: Mapping[str, Any]) -> bool:
    return has_execute_function(tool) and not is_generator_tool(tool)


def is_hitl_tool(tool: Mapping[str, Any]) -> bool:
    fn = get_tool_function(tool)
    return is_client_tool(tool) and callable(fn.get("on_tool_called"))


def is_manual_tool(tool: Mapping[str, Any]) -> bool:
    fn = get_tool_function(tool)
    return is_client_tool(tool) and not any(callable(fn.get(key)) for key in ("execute", "on_tool_called", "run"))


def is_auto_resolvable_tool(tool: Mapping[str, Any]) -> bool:
    return has_execute_function(tool) or is_hitl_tool(tool) or is_unified_tool(tool)


def tool_has_approval_configured(tool: Mapping[str, Any]) -> bool:
    if is_server_tool(tool):
        return False
    value = get_tool_function(tool).get("require_approval")
    return value is True or callable(value)


def has_approval_required_tools(tools: Sequence[Mapping[str, Any]]) -> bool:
    return any(tool_has_approval_configured(item) for item in tools)


def is_tool_preliminary_result_event(event: Mapping[str, Any]) -> bool:
    return event.get("type") == "tool.preliminary_result"


def is_tool_result_event(event: Mapping[str, Any]) -> bool:
    return event.get("type") == "tool.result"


def is_tool_call_output_event(event: Mapping[str, Any]) -> bool:
    return event.get("type") == "tool.call_output"


def is_tool_async_started_event(event: Mapping[str, Any]) -> bool:
    return event.get("type") == "tool.async_started"


def is_tool_async_settled_event(event: Mapping[str, Any]) -> bool:
    return event.get("type") == "tool.async_settled"


def is_turn_start_event(event: Mapping[str, Any]) -> bool:
    return event.get("type") == "turn.start"


def is_turn_end_event(event: Mapping[str, Any]) -> bool:
    return event.get("type") == "turn.end"
