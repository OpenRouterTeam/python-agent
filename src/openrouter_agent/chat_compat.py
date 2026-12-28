from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping, Sequence, Union

from openrouter.types.basemodel import Unset
from pydantic import BaseModel
from typing_extensions import TypeAlias

from ._utils import dump, get_field
from .stream_transformers import extract_responses_message_from_response

#: A Responses input item emitted by `from_chat_messages`.
ChatMessageInputItem: TypeAlias = Dict[str, Any]


def _content_to_string(content: Any) -> str:
    if isinstance(content, str):
        return content
    if content is None or isinstance(content, Unset):
        return ""
    # Matches JSON.stringify: compact, non-ASCII left as is.
    return json.dumps(content, separators=(",", ":"), ensure_ascii=False, default=dump)


def _first_field(value: Any, *names: str) -> Any:
    for name in names:
        found = get_field(value, name)
        if found is not None and not isinstance(found, Unset):
            return found
    return None


def from_chat_messages(messages: Sequence[Union[Mapping[str, Any], BaseModel]]) -> List[ChatMessageInputItem]:
    """Convert Chat Completions messages (dicts or SDK models) to Responses input items."""
    output: List[ChatMessageInputItem] = []
    for message in messages:
        role = get_field(message, "role")
        content = _content_to_string(get_field(message, "content"))
        if role == "tool":
            output.append(
                {
                    "type": "function_call_output",
                    "callId": _first_field(message, "tool_call_id", "toolCallId"),
                    "output": content,
                }
            )
            continue

        tool_calls = (_first_field(message, "tool_calls", "toolCalls") or []) if role == "assistant" else []
        # An empty assistant message is dropped only when tool calls take its place.
        if content or not tool_calls:
            output.append({"role": role, "content": content})
        for call in tool_calls:
            function = get_field(call, "function")
            call_id = get_field(call, "id")
            output.append(
                {
                    "type": "function_call",
                    "callId": call_id,
                    "id": call_id,
                    "name": get_field(function, "name"),
                    # Already serialized JSON in the chat format.
                    "arguments": get_field(function, "arguments"),
                    "status": "completed",
                }
            )
    return output


def to_chat_message(response: Any) -> Dict[str, Any]:
    message = extract_responses_message_from_response(response)
    text = "".join(
        str(get_field(part, "text", ""))
        for part in get_field(message, "content", []) or []
        if get_field(part, "type") in {"output_text", "text"}
    )
    result: Dict[str, Any] = {"role": "assistant", "content": text or None}
    tool_calls = [
        {
            "id": get_field(item, "callId", get_field(item, "call_id", get_field(item, "id"))),
            "type": "function",
            "function": {"name": get_field(item, "name"), "arguments": get_field(item, "arguments", "{}")},
        }
        for item in get_field(response, "output", []) or []
        if get_field(item, "type") == "function_call"
    ]
    if tool_calls:
        result["tool_calls"] = tool_calls
    return result
