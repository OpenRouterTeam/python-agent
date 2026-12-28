"""Subagent tools: `tool.agent()`. Mirrors upstream `agent-tool.ts`."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional

from typing_extensions import TypeAlias

from ._utils import get_field, maybe_await
from .tool_check import TASK_TOOL_NAME
from .tool_task import js_json, truncate_transcript_tail
from .tool_types import SHARED_CONTEXT_KEY, ConversationState, ToolType

#: A `call_model` request without `state`, `signal`, or approval decisions: the engine
#: supplies those. `hooks` are allowed; the parent's hooks are never inherited.
AgentRunSpec: TypeAlias = Mapping[str, Any]
#: Keyword arguments of `tool.agent()`.
AgentToolConfig: TypeAlias = Mapping[str, Any]

_TEXT_PREVIEW_CHARS = 200
_ARGS_PREVIEW_CHARS = 80
_ENGINE_OWNED_SPEC_KEYS = ("state", "signal", "approve_tool_calls", "reject_tool_calls")

#: Pauses an in-memory child can never recover from.
_CHILD_PAUSE_STATUSES = {"awaiting_approval", "awaiting_hitl", "awaiting_client_tools", "awaiting_async_tools"}


def _preview(value: Any, max_chars: int) -> str:
    text = value if isinstance(value, str) else js_json(value)
    return f"{text[:max_chars]}…" if len(text) > max_chars else text


class AgentTranscriptSource:
    """Live transcript rendered from the child's in-memory conversation state."""

    def __init__(self, read_state: Callable[[], Optional[ConversationState]]) -> None:
        self._read_state = read_state
        self._turns_started = 0
        self._turns_ended = 0
        self._current_activity = "starting"

    def note_turn_start(self) -> None:
        self._turns_started += 1
        self._current_activity = f"turn {self._turns_started} in progress"

    def note_turn_end(self, last_text: str) -> None:
        self._turns_ended += 1
        self._current_activity = f"responded: {_preview(last_text, 80)}" if last_text else "thinking"

    def set_activity(self, activity: str) -> None:
        self._current_activity = activity

    def status_extras(self) -> Dict[str, Any]:
        """Extra status-view fields. camelCase: the model reads them."""
        return {
            "turnsCompleted": self._turns_ended,
            "turnsStarted": self._turns_started,
            "currentActivity": self._current_activity,
        }

    def render(self, max_chars: int) -> str:
        state = self._read_state()
        if state is None or not isinstance(state.messages, list):
            return ""
        lines: List[str] = []
        for item in state.messages:
            kind, role, content = get_field(item, "type"), get_field(item, "role"), get_field(item, "content")
            if role == "user" and isinstance(content, str):
                lines.append(f"user: {_preview(content, _TEXT_PREVIEW_CHARS)}")
            elif kind == "message" and role == "assistant":
                parts = content if isinstance(content, list) else []
                text = "".join(str(get_field(part, "text") or "") for part in parts).strip()
                if text:
                    lines.append(f"assistant: {_preview(text, _TEXT_PREVIEW_CHARS)}")
            elif kind == "function_call":
                arguments = _preview(get_field(item, "arguments"), _ARGS_PREVIEW_CHARS)
                lines.append(f"→ {get_field(item, 'name')}({arguments})")
            elif kind == "function_call_output":
                lines.append(f"  ⇒ {_preview(get_field(item, 'output'), _ARGS_PREVIEW_CHARS)}")
        return truncate_transcript_tail("\n".join(lines), max_chars)


class _ChildState:
    """The child's private accessor. Its history is the transcript; the parent's
    accessor is never used, since a child saving there would clobber the parent."""

    def __init__(self) -> None:
        self.current: Optional[ConversationState] = None

    async def load(self) -> Optional[ConversationState]:
        return self.current

    async def save(self, state: ConversationState) -> None:
        self.current = state


async def _default_result(child: Any) -> Dict[str, Any]:
    return {"text": await child.get_text()}


def agent_tool_builder(
    *,
    name: str,
    input_schema: Any,
    output_schema: Any,
    agent: Callable[..., Any],
    result: Optional[Callable[[Any], Any]] = None,
    description: Optional[str] = None,
    strict: Optional[bool] = None,
    context_schema: Any = None,
    next_turn_params: Any = None,
    require_approval: Any = None,
    loop_key: Any = None,
    timeout_ms: Optional[float] = None,
    max_concurrency: Optional[int] = None,
    ack: Any = None,
    grace_ms: Optional[float] = None,
    check: Any = None,
) -> Dict[str, Any]:
    """Create a tool whose work is a child `call_model` conversation.

    `agent(params, ctx)` returns the child's request. The child runs as a
    background task: its turns feed the task log, its conversation is the
    transcript, steering messages become child user messages, and `result(child)`
    (default `{"text": ...}`) maps the finished child to this tool's output.
    """
    if name == SHARED_CONTEXT_KEY:
        raise ValueError(f'Tool name "{SHARED_CONTEXT_KEY}" is reserved for shared context. Choose a different name.')
    if name == TASK_TOOL_NAME:
        raise ValueError(
            f'Tool name "{TASK_TOOL_NAME}" is reserved for the built-in task-interaction tool. Choose a different name.'
        )
    if output_schema is None:
        raise ValueError(
            f'Agent tool "{name}" must declare an output_schema. The child\'s mapped result is validated when it settles.'
        )
    map_result = result or _default_result

    async def run(params: Any, ctx: Mapping[str, Any]) -> Any:
        client = ctx.get("client")
        if client is None:
            raise RuntimeError(
                f'Agent tool "{name}": no client available on the run context. '
                "Agent tools must execute inside a call_model run."
            )
        spec = await maybe_await(agent(params, ctx))
        child_state = _ChildState()
        transcript = AgentTranscriptSource(lambda: child_state.current)
        if "set_transcript_source" in ctx:
            ctx["set_transcript_source"](transcript)

        # Imported late: agent_tool -> call_model -> model_result -> tool.
        from .call_model import call_model
        from .conversation_state import extract_text_from_response

        user_turn_start, user_turn_end = spec.get("on_turn_start"), spec.get("on_turn_end")

        async def on_turn_start(turn_context: Any) -> None:
            transcript.note_turn_start()
            if user_turn_start is not None:
                await maybe_await(user_turn_start(turn_context))

        async def on_turn_end(turn_context: Any, response: Any) -> None:
            text = extract_text_from_response(response)
            transcript.note_turn_end(text)
            ctx["log"](
                {
                    "turn": turn_context["number_of_turns"],
                    "textPreview": _preview(text.strip(), _TEXT_PREVIEW_CHARS),
                }
            )
            if user_turn_end is not None:
                await maybe_await(user_turn_end(turn_context, response))

        child = call_model(
            client,
            {
                **{key: value for key, value in spec.items() if key not in _ENGINE_OWNED_SPEC_KEYS},
                "state": child_state,
                "signal": ctx["signal"],
                "on_turn_start": on_turn_start,
                "on_turn_end": on_turn_end,
            },
        )
        ctx["on_message"](
            lambda message: child.queue_user_message(message if isinstance(message, str) else js_json(message))
        )
        await child.get_response()
        transcript.set_activity("finished")

        # Fail loudly instead of returning a partial answer.
        status = child_state.current.status if child_state.current is not None else None
        if status in _CHILD_PAUSE_STATUSES:
            raise RuntimeError(
                f"Agent tool \"{name}\": the child run paused with status '{status}'. Agent children run in-memory and "
                "cannot pause — avoid HITL/manual/deferred/approval tools inside agents "
                "(use lifecycle='deferred' on the parent tool instead)."
            )
        return await maybe_await(map_result(child))

    fn: Dict[str, Any] = {
        "lifecycle": "background",
        "kind": "agent",
        "name": name,
        "input_schema": input_schema,
        "output_schema": output_schema,
        "run": run,
    }
    optional = {
        "description": description,
        "strict": strict,
        "context_schema": context_schema,
        "next_turn_params": next_turn_params,
        "require_approval": require_approval,
        "loop_key": loop_key,
        "timeout_ms": timeout_ms,
        "max_concurrency": max_concurrency,
        "ack": ack,
        "grace_ms": grace_ms,
        "check": check,
    }
    fn.update({key: value for key, value in optional.items() if value is not None})
    return {"type": ToolType.Function.value, "function": fn}
