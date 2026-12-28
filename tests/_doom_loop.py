"""Scripted-model helpers shared by the `call_model`-level doom-loop tests.

Payloads come from `tests/_fixtures.py`; this only numbers them, so every scripted call
in a test has a unique `call_id` as the real API guarantees.
"""

from __future__ import annotations

import itertools
import json
from typing import Any, Dict, List, Tuple

from openrouter_agent import HookEntry, HooksManager, tool
from tests._fixtures import QueuedClient, function_call_item, make_response, message_item

_ids = itertools.count(1)

#: Twenty identical sentences: crosses the default `stop` rung of the text detector.
DOOM_TEXT = " ".join(["I am stuck."] * 20)


def call_item(name: str, args: Any = None) -> Dict[str, Any]:
    """A `function_call` item. A str is sent as the raw arguments, so it may be invalid JSON."""
    raw = args if isinstance(args, str) else json.dumps(args or {})
    return function_call_item(f"call_{next(_ids)}", name, raw)


def say(text: str) -> Dict[str, Any]:
    return message_item(text, item_id=f"msg_{next(_ids)}")


def turn(*items: Dict[str, Any]) -> Dict[str, Any]:
    return make_response(f"resp_{next(_ids)}", list(items))


def call_turn(name: str, args: Any = None) -> Dict[str, Any]:
    return turn(call_item(name, args))


def text_turn(text: str) -> Dict[str, Any]:
    return turn(say(text))


def search_turns(*queries: str) -> List[Dict[str, Any]]:
    """One turn per query, each calling `web_search` once."""
    return [call_turn("web_search", {"query": query}) for query in queries]


def counted_tool(name: str, runs: List[Any], **options: Any) -> Any:
    """An executable tool that records the arguments of every execution."""

    def execute(params: Dict[str, Any], _ctx: Any) -> Dict[str, bool]:
        runs.append(params)
        return {"ok": True}

    return tool(name=name, input_schema=dict, execute=execute, **options)


def collect(hooks: HooksManager, hook_name: str) -> List[Dict[str, Any]]:
    """Every payload emitted for `hook_name`, in order."""
    seen: List[Dict[str, Any]] = []

    def handler(payload: Dict[str, Any], _ctx: Any) -> None:
        seen.append(payload)

    hooks.on(hook_name, HookEntry(handler=handler))
    return seen


def override(action: str) -> HooksManager:
    """Hooks whose DoomLoopDetected handler always answers `action`."""
    hooks = HooksManager()
    hooks.on("DoomLoopDetected", HookEntry(handler=lambda _payload, _ctx: {"override_action": action}))
    return hooks


def ladder_of(detections: List[Dict[str, Any]]) -> List[Tuple[str, int]]:
    return [(d["action"], d["streak"]) for d in detections]


def sent_outputs(client: QueuedClient, index: int) -> List[str]:
    """The tool outputs request `index` carried."""
    return [i["output"] for i in client.requests[index]["input"] if i.get("type") == "function_call_output"]


def user_messages(client: QueuedClient, index: int, containing: str) -> List[str]:
    return [
        item["content"]
        for item in client.requests[index]["input"]
        if item.get("role") == "user" and isinstance(item["content"], str) and containing in item["content"]
    ]


def assert_well_formed(items: Any) -> None:
    """Every function_call has exactly one matching output."""

    def ids(kind: str) -> List[str]:
        # Saved history uses `callId`; sent requests use `call_id` (ModelResult._send).
        return sorted(item.get("callId") or item["call_id"] for item in items if item.get("type") == kind)

    assert ids("function_call") == ids("function_call_output") != []
