from __future__ import annotations

import json
import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence

from typing_extensions import TypeAlias

from ._utils import get_field, json_dumps

#: A Responses input item emitted by `from_claude_messages`.
ClaudeMessageInputItem: TypeAlias = Dict[str, Any]


def _unsupported(original_type: str, data: Any, reason: str) -> Dict[str, Any]:
    return {"original_type": original_type, "data": data, "reason": reason}


def _image_url(source: Mapping[str, Any]) -> str:
    if source.get("type") == "base64":
        return f"data:{source.get('media_type')};base64,{source.get('data')}"
    return str(source.get("url") or "")


def _tool_result_items(block: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Text becomes the call output; images become `image_generation_call` items."""
    call_id = block.get("tool_use_id")
    content = block.get("content") or ""
    items: List[Dict[str, Any]] = []
    if not isinstance(content, str):
        images = [part for part in content if part.get("type") == "image"]
        for index, image in enumerate(images):
            items.append(
                {
                    "type": "image_generation_call",
                    "id": f"{call_id}-image-{index}",
                    "result": _image_url(image.get("source", {})),
                    "status": "completed",
                }
            )
        content = "".join(part.get("text", "") for part in content if part.get("type") == "text")
    if content:
        items.append({"type": "function_call_output", "callId": call_id, "output": content})
    return items


def from_claude_messages(messages: Sequence[Mapping[str, Any]]) -> List[ClaudeMessageInputItem]:
    """Convert Claude messages to Responses input items.

    Each message yields its tool calls, then its tool results, then one message
    item with the remaining content. `cache_control` and `is_error` have no
    Responses equivalent and are dropped.
    """
    output: List[ClaudeMessageInputItem] = []
    for message in messages:
        role = str(message.get("role", "user"))
        content = message.get("content", "")
        if isinstance(content, str):
            output.append({"role": role, "content": content})
            continue

        texts: List[str] = []
        images: List[Dict[str, Any]] = []
        results: List[Dict[str, Any]] = []
        # Not in upstream, which raises on unknown blocks: carry them through instead.
        unknown: List[Dict[str, Any]] = []
        for block in content or []:
            typ = block.get("type")
            if typ == "text":
                texts.append(block.get("text", ""))
            elif typ == "image":
                # Upstream emits `imageUrl`. The generated Python SDK validates `image_url`,
                # and only `callId` is renamed at the transport boundary.
                images.append(
                    {"type": "input_image", "detail": "auto", "image_url": _image_url(block.get("source", {}))}
                )
            elif typ == "tool_use":
                output.append(
                    {
                        "type": "function_call",
                        "callId": block.get("id"),
                        "name": block.get("name"),
                        "arguments": json_dumps(block.get("input", {})),
                        "id": block.get("id"),
                        "status": "completed",
                    }
                )
            elif typ == "tool_result":
                results.extend(_tool_result_items(block))
            else:
                unknown.append(
                    {
                        "type": "unsupported_content",
                        "unsupported_content": [
                            _unsupported(str(typ or "unknown"), dict(block), "Claude block has no Responses equivalent")
                        ],
                    }
                )
        output.extend(results)
        if images or unknown:
            parts: List[Dict[str, Any]] = [{"type": "input_text", "text": text} for text in texts]
            output.append({"role": role, "content": [*parts, *images, *unknown]})
        elif any(texts):
            output.append({"role": role, "content": "".join(texts)})

        for item in message.get("unsupported_content", []) or []:
            if isinstance(item, Mapping) and "data" in item:
                data = item["data"]
                output.append(
                    dict(data)
                    if isinstance(data, Mapping)
                    else {"type": item.get("original_type", "unknown"), "data": data}
                )
    return output


def _tool_input(item: Any) -> Any:
    raw = get_field(item, "arguments", {})
    if not isinstance(raw, str):
        return raw
    if not raw.strip():
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError as error:
        warnings.warn(f"Failed to parse tool call arguments for {get_field(item, 'name')}: {error}", stacklevel=3)
        return {"_raw_arguments": raw}


def _stop_reason(response: Any, has_tool_calls: bool) -> str:
    if has_tool_calls:
        return "tool_use"
    if get_field(response, "status") == "incomplete":
        details = get_field(response, "incomplete_details", get_field(response, "incompleteDetails"))
        if get_field(details, "reason") == "max_output_tokens":
            return "max_tokens"
    return "end_turn"


def _usage_count(usage: Any, *names: str) -> int:
    for name in names:
        value: Optional[int] = get_field(usage, name)
        if value is not None:
            return value
    return 0


def _citations(annotations: Any) -> List[Dict[str, Any]]:
    """Map Responses annotations to Claude citations; unknown kinds are skipped."""
    citations: List[Dict[str, Any]] = []
    for annotation in annotations or []:
        kind = get_field(annotation, "type")
        if kind == "url_citation":
            citations.append(
                {
                    "type": "web_search_result_location",
                    "cited_text": "",
                    "title": get_field(annotation, "title"),
                    "url": get_field(annotation, "url"),
                    "encrypted_index": "",
                }
            )
        elif kind in {"file_citation", "file_path"}:
            citations.append(
                {
                    "type": "char_location",
                    "cited_text": "",
                    "document_index": get_field(annotation, "index"),
                    "document_title": get_field(annotation, "filename") if kind == "file_citation" else "",
                    "file_id": get_field(annotation, "fileId", get_field(annotation, "file_id")),
                    "start_char_index": 0,
                    "end_char_index": 0,
                }
            )
    return citations


def to_claude_message(response: Any) -> Dict[str, Any]:
    blocks: List[Dict[str, Any]] = []
    unsupported: List[Dict[str, Any]] = []
    has_tool_calls = False
    for item in get_field(response, "output", []) or []:
        typ = get_field(item, "type")
        if typ == "message":
            for content in get_field(item, "content", []) or []:
                ctyp = get_field(content, "type")
                if ctyp in {"output_text", "text"}:
                    text_block: Dict[str, Any] = {"type": "text", "text": str(get_field(content, "text", ""))}
                    citations = _citations(get_field(content, "annotations"))
                    if citations:
                        text_block["citations"] = citations
                    blocks.append(text_block)
                elif ctyp == "unsupported_content":
                    for entry in get_field(content, "unsupported_content", []) or []:
                        if isinstance(entry, Mapping) and {"original_type", "data", "reason"}.issubset(entry.keys()):
                            unsupported.append(dict(entry))
                        else:
                            unsupported.append(
                                _unsupported(
                                    str(get_field(entry, "type", "unknown")),
                                    entry,
                                    "Unsupported message content preserved",
                                )
                            )
                elif ctyp == "refusal":
                    unsupported.append(
                        _unsupported("refusal", content, "Claude does not have a native refusal content type")
                    )
        elif typ == "function_call":
            has_tool_calls = True
            blocks.append(
                {
                    "type": "tool_use",
                    "id": get_field(item, "callId", get_field(item, "call_id", get_field(item, "id"))),
                    "name": get_field(item, "name"),
                    "input": _tool_input(item),
                }
            )
        elif typ == "reasoning":
            for summary in get_field(item, "summary", []) or []:
                if get_field(summary, "type") == "summary_text" and get_field(summary, "text"):
                    blocks.append({"type": "thinking", "thinking": get_field(summary, "text"), "signature": ""})
            encrypted = get_field(item, "encrypted_content", get_field(item, "encryptedContent", None))
            if encrypted:
                unsupported.append(
                    _unsupported("reasoning_encrypted", item, "Encrypted reasoning content preserved for round-trip")
                )
        elif typ == "web_search_call":
            search = {"status": get_field(item, "status")}
            blocks.append(
                {"type": "server_tool_use", "id": get_field(item, "id"), "name": "web_search", "input": search}
            )
        elif typ == "file_search_call":
            search = {"queries": get_field(item, "queries"), "status": get_field(item, "status")}
            blocks.append({"type": "tool_use", "id": get_field(item, "id"), "name": "file_search", "input": search})
        elif typ:
            # Upstream skips item types it does not know; they are kept here.
            unsupported.append(
                _unsupported(str(typ), item, "Claude format cannot represent this Responses output item")
            )
    usage = get_field(response, "usage", {}) or {}
    input_details = get_field(usage, "input_tokens_details", get_field(usage, "inputTokensDetails"))
    result = {
        "id": get_field(response, "id", "response"),
        "type": "message",
        "role": "assistant",
        "model": get_field(response, "model", "unknown"),
        "content": blocks,
        "stop_reason": _stop_reason(response, has_tool_calls),
        "stop_sequence": get_field(response, "stop_sequence", get_field(response, "stopSequence", None)),
        "usage": {
            "input_tokens": _usage_count(usage, "input_tokens", "inputTokens"),
            "output_tokens": _usage_count(usage, "output_tokens", "outputTokens"),
            "cache_creation_input_tokens": _usage_count(input_details, "cached_tokens", "cachedTokens"),
            "cache_read_input_tokens": 0,
        },
    }
    if unsupported:
        result["unsupported_content"] = unsupported
    return result
