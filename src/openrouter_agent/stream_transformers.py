from __future__ import annotations

import json
import warnings
from typing import Any, AsyncIterable, AsyncIterator, Callable, Dict, List, Mapping, Optional, Tuple, Union

from ._utils import get_field, json_dumps, json_loads_maybe
from .reusable_stream import ReusableReadableStream
from .tool_types import ParsedToolCall

StreamableOutputItem = Dict[str, Any]
ItemInProgress = Dict[str, Any]
stream_termination_events = {"response.completed", "response.failed", "response.incomplete"}
streamTerminationEvents = stream_termination_events


def _output_items(response: Any) -> List[Any]:
    output = get_field(response, "output", [])
    if output is None:
        return []
    return output if isinstance(output, list) else [output]


def extract_text_from_response(response: Any) -> str:
    """The response's `output_text` when set, else the text of its first message."""
    combined = get_field(response, "outputText") or get_field(response, "output_text")
    if combined:
        return str(combined)
    message = next((item for item in _output_items(response) if get_field(item, "type") == "message"), None)
    return "".join(
        str(get_field(part, "text", ""))
        for part in get_field(message, "content") or []
        if get_field(part, "type") in {"output_text", "text"}
    )


def extract_responses_message_from_response(response: Any) -> Any:
    for item in _output_items(response):
        if get_field(item, "type") == "message":
            return item
    raise ValueError("No message found in response output")


def _parse_call_arguments(name: str, raw: Any) -> Any:
    """Decode a call's JSON arguments. Blank means no parameters; invalid JSON is kept as the raw string."""
    if not isinstance(raw, str):
        return raw
    if not raw.strip():
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError as error:
        preview = raw[:100] + ("..." if len(raw) > 100 else "")
        warnings.warn(f"Failed to parse tool call arguments for {name}: {error}\nArguments: {preview}", stacklevel=3)
        return raw


def _function_call_id(item: Any) -> str:
    return str(get_field(item, "callId", get_field(item, "call_id", get_field(item, "id", ""))))


def _is_response_completed(response: Any) -> bool:
    """Only a `completed` response may trigger local tool execution. Any other status can
    mean truncated, filtered, failed, or still-running output."""
    return get_field(response, "status") == "completed"


def extract_tool_calls_from_response(response: Any) -> List[ParsedToolCall]:
    """Tool calls the loop may execute. Empty unless the response status is `completed`."""
    if not _is_response_completed(response):
        return []
    calls: List[ParsedToolCall] = []
    for item in _output_items(response):
        if get_field(item, "type") != "function_call":
            continue
        name = str(get_field(item, "name", ""))
        calls.append(
            ParsedToolCall(
                id=_function_call_id(item),
                name=name,
                arguments=_parse_call_arguments(name, get_field(item, "arguments", {})),
            )
        )
    return calls


def response_has_tool_calls(response: Any) -> bool:
    """Whether a `completed` response contains tool calls the loop should execute."""
    return _is_response_completed(response) and any(
        get_field(item, "type") == "function_call" for item in _output_items(response)
    )


def assert_streamed_tool_calls_match_response(events: List[Any], response: Any) -> None:
    """Raise if a function call finalized in the stream differs from the completed response.

    `get_tool_calls_stream()` shows calls built from stream events, while pending state and
    execution use the completed response. Both views must describe the same call.
    """
    names: Dict[str, str] = {}
    call_ids: Dict[str, str] = {}
    buffers: Dict[str, List[str]] = {}
    streamed: List[Tuple[str, str, str, Any]] = []
    for event in events:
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
            name = names.get(item_id, str(get_field(event, "name", "")))
            streamed.append((item_id, call_ids.get(item_id, item_id), name, json_loads_maybe(raw)))
    if not streamed:
        return

    terminal = [item for item in _output_items(response) if get_field(item, "type") == "function_call"]
    for item_id, call_id, name, args in streamed:
        for item in terminal:
            terminal_call_id = str(get_field(item, "callId", get_field(item, "call_id", get_field(item, "id", ""))))
            if terminal_call_id != call_id and str(get_field(item, "id", "")) != item_id:
                continue
            terminal_args = json_loads_maybe(get_field(item, "arguments", {}))
            if str(get_field(item, "name", "")) != name or terminal_args != args:
                raise ValueError(
                    f'Streamed function_call "{call_id}" does not match the function_call in the completed '
                    "response; refusing to save or run tool calls from this response"
                )


def _completion_from_terminal_event(event: Any) -> Any:
    if get_field(event, "type") == "response.failed":
        error = get_field(get_field(event, "response"), "error")
        detail = json_dumps(error) if error is not None else get_field(event, "message", "unknown error")
        raise RuntimeError(f"Response failed: {detail}")
    return get_field(event, "response")


def _find_buffered_terminal_event(stream: ReusableReadableStream) -> Any:
    return stream.find_last_buffered(lambda event: get_field(event, "type") in stream_termination_events)


def extract_completion_from_buffer(stream: ReusableReadableStream) -> Any:
    """Synchronous `consume_stream_for_completion` for a stream that is already complete.

    Raises if the response failed or no terminal event is buffered.
    """
    terminal = _find_buffered_terminal_event(stream)
    if terminal is None:
        raise RuntimeError("Stream ended without completion event")
    return _completion_from_terminal_event(terminal)


def try_extract_completion_from_buffer(stream: ReusableReadableStream) -> Any:
    """Non-raising variant for streams still in flight: the completed or incomplete
    response if its terminal event is buffered, else None."""
    terminal = _find_buffered_terminal_event(stream)
    if terminal is None or get_field(terminal, "type") == "response.failed":
        return None
    return get_field(terminal, "response")


async def consume_stream_for_completion(stream: Union[ReusableReadableStream, AsyncIterable[Any]]) -> Any:
    """Read up to the terminal event and return its response, without waiting for the source to close."""
    events: Any = stream.create_consumer() if isinstance(stream, ReusableReadableStream) else stream
    try:
        async for event in events:
            if get_field(event, "type") in stream_termination_events:
                return _completion_from_terminal_event(event)
    finally:
        if hasattr(events, "aclose"):
            await events.aclose()
    raise RuntimeError("Stream ended without completion event")


async def extract_text_deltas(events: AsyncIterable[Any]) -> AsyncIterator[str]:
    async for event in events:
        if get_field(event, "type") == "response.output_text.delta":
            yield str(get_field(event, "delta", ""))


async def extract_reasoning_deltas(events: AsyncIterable[Any]) -> AsyncIterator[str]:
    async for event in events:
        if get_field(event, "type") == "response.reasoning_text.delta":
            yield str(get_field(event, "delta", ""))


async def extract_tool_deltas(events: AsyncIterable[Any]) -> AsyncIterator[Dict[str, Any]]:
    async for event in events:
        if get_field(event, "type") == "response.function_call_arguments.delta":
            yield {"type": "delta", "content": str(get_field(event, "delta", ""))}


async def build_tool_call_stream(events: AsyncIterable[Any]) -> AsyncIterator[ParsedToolCall]:
    """Yield each tool call once its arguments are final.

    A consumer view of what the model emitted: calls are yielded before the
    response status is known, so not every one is necessarily executed.
    """
    names: Dict[str, str] = {}
    call_ids: Dict[str, str] = {}
    buffers: Dict[str, List[str]] = {}
    async for event in events:
        typ = get_field(event, "type")
        if typ in {"response.output_item.added", "response.output_item.done"}:
            item = get_field(event, "item", {})
            if get_field(item, "type") != "function_call":
                continue
            # Delta events refer to the item id; fall back to the call id when it is absent.
            item_id = str(get_field(item, "id") or _function_call_id(item))
            name = str(get_field(item, "name", ""))
            if typ == "response.output_item.added":
                names[item_id] = name
                call_ids[item_id] = _function_call_id(item)
                buffers[item_id] = []
            elif item_id in call_ids:
                # No arguments.done event arrived for this call.
                del call_ids[item_id]
                yield ParsedToolCall(
                    id=_function_call_id(item),
                    name=name,
                    arguments=_parse_call_arguments(name, get_field(item, "arguments", {})),
                )
        elif typ == "response.function_call_arguments.delta":
            item_id = str(get_field(event, "itemId", get_field(event, "item_id", get_field(event, "callId", ""))))
            if item_id in call_ids:
                buffers[item_id].append(str(get_field(event, "delta", "")))
        elif typ == "response.function_call_arguments.done":
            item_id = str(get_field(event, "itemId", get_field(event, "item_id", get_field(event, "callId", ""))))
            if item_id not in call_ids:
                continue
            name = str(get_field(event, "name") or names[item_id])
            yield ParsedToolCall(
                id=call_ids.pop(item_id),
                name=name,
                arguments=_parse_call_arguments(name, get_field(event, "arguments", "".join(buffers[item_id]))),
            )


def _item_key(item: Any) -> str:
    """The id delta events refer to; falls back to the call id."""
    return str(get_field(item, "id") or _function_call_id(item))


def _event_item(event: Any, in_progress: Dict[str, ItemInProgress], kind: str) -> Any:
    tracked = in_progress.get(str(get_field(event, "itemId", get_field(event, "item_id"))))
    return tracked if tracked is not None and tracked["type"] == kind and get_field(event, "delta") else None


def _message_snapshot(item_id: Any, text: str) -> Dict[str, Any]:
    return {
        "id": item_id,
        "type": "message",
        "role": "assistant",
        "status": "in_progress",
        "content": [{"type": "output_text", "text": text, "annotations": []}] if text else [],
    }


def _handle_item_added(event: Any, in_progress: Dict[str, ItemInProgress]) -> Any:
    item = get_field(event, "item")
    kind, item_id = get_field(item, "type"), get_field(item, "id")
    if kind == "message":
        in_progress[str(item_id)] = {"type": kind, "id": item_id, "text": ""}
        return _message_snapshot(item_id, "")
    if kind == "function_call":
        snapshot = {
            "type": kind,
            "id": item_id,
            "callId": _function_call_id(item),
            "name": get_field(item, "name"),
            "arguments": "",
            "status": "in_progress",
        }
        in_progress[_item_key(item)] = {"type": kind, "snapshot": snapshot}
        return snapshot
    if kind == "reasoning":
        in_progress[str(item_id)] = {"type": kind, "id": item_id, "text": ""}
        return {"type": kind, "id": item_id, "status": "in_progress", "summary": []}
    return item  # server-tool items have no deltas


def _handle_text_delta(event: Any, in_progress: Dict[str, ItemInProgress]) -> Any:
    tracked = _event_item(event, in_progress, "message")
    if tracked is None:
        return None
    tracked["text"] += get_field(event, "delta")
    return _message_snapshot(tracked["id"], tracked["text"])


def _handle_arguments_delta(event: Any, in_progress: Dict[str, ItemInProgress]) -> Any:
    tracked = _event_item(event, in_progress, "function_call")
    if tracked is None:
        return None
    snapshot = tracked["snapshot"]
    # A new dict each time: earlier snapshots were already handed out.
    tracked["snapshot"] = {**snapshot, "arguments": snapshot["arguments"] + get_field(event, "delta")}
    return tracked["snapshot"]


def _handle_reasoning_delta(event: Any, in_progress: Dict[str, ItemInProgress]) -> Any:
    tracked = _event_item(event, in_progress, "reasoning")
    if tracked is None:
        return None
    tracked["text"] += get_field(event, "delta")
    summary = [{"type": "summary_text", "text": tracked["text"]}]
    return {"type": "reasoning", "id": tracked["id"], "status": "in_progress", "summary": summary}


def _handle_item_done(event: Any, in_progress: Dict[str, ItemInProgress]) -> Any:
    item = get_field(event, "item")
    in_progress.pop(_item_key(item), None)
    return item


#: Event type -> handler returning the item's next cumulative snapshot, or None.
items_stream_handlers: Dict[str, Callable[[Any, Dict[str, ItemInProgress]], Any]] = {
    "response.output_item.added": _handle_item_added,
    "response.output_text.delta": _handle_text_delta,
    "response.function_call_arguments.delta": _handle_arguments_delta,
    "response.reasoning_text.delta": _handle_reasoning_delta,
    "response.output_item.done": _handle_item_done,
}
itemsStreamHandlers = items_stream_handlers


async def build_items_stream(events: AsyncIterable[Any]) -> AsyncIterator[Any]:
    """Cumulative snapshots of every output item: the same id is yielded again as its
    content grows, and finally complete. Tool outputs pass through."""
    in_progress: Dict[str, ItemInProgress] = {}
    async for event in events:
        kind = get_field(event, "type")
        if kind == "tool.call_output":
            yield get_field(event, "output")
        elif kind in stream_termination_events:
            in_progress.clear()
        elif kind in items_stream_handlers:
            item = items_stream_handlers[kind](event, in_progress)
            if item is not None:
                yield item


async def build_responses_message_stream(events: AsyncIterable[Any]) -> AsyncIterator[Any]:
    """Cumulative snapshots of one response's messages. Stops at its terminal event."""
    in_progress: Dict[str, ItemInProgress] = {}
    async for event in events:
        kind = get_field(event, "type")
        if kind in stream_termination_events:
            return
        if kind not in items_stream_handlers:
            continue
        item = items_stream_handlers[kind](event, in_progress)
        if get_field(item, "type") == "message" and kind != "response.output_item.added":
            yield item


def extract_unsupported_content(value: Any, original_type: Optional[str] = None) -> List[Any]:
    """Unsupported entries in a Claude message, or in anything nested in it. With
    `original_type`, only entries of that type."""
    found: List[Any] = []

    def walk(node: Any) -> None:
        if isinstance(node, Mapping):
            if "unsupported_content" in node:
                content = node["unsupported_content"]
                found.extend(content if isinstance(content, list) else [content])
            for child in node.values():
                walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)

    walk(value)
    if original_type is None:
        return found
    return [entry for entry in found if get_field(entry, "original_type") == original_type]


def has_unsupported_content(value: Any) -> bool:
    return bool(extract_unsupported_content(value))


def get_unsupported_content_summary(value: Any) -> Dict[str, int]:
    summary: Dict[str, int] = {}
    for item in extract_unsupported_content(value):
        typ = str(get_field(item, "original_type", get_field(item, "type", "unknown")))
        summary[typ] = summary.get(typ, 0) + 1
    return summary


def convert_to_claude_message(response: Any) -> Dict[str, Any]:
    from .anthropic_compat import to_claude_message

    return to_claude_message(response)
