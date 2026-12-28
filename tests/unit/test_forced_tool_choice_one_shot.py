"""Forced tool_choice is one-shot on follow-up and resume turns unless re-set via next_turn_params."""

from __future__ import annotations

from typing import Any, Dict, List

import pytest
from openrouter.components import OpenAIResponsesToolChoiceFunction, ToolChoiceAllowed

from openrouter_agent import call_model, tool
from tests._fixtures import MemoryStateAccessor, QueuedClient, text_response, tool_call_response


def _tool(name: str, executed: List[str], next_turn_params: Dict[str, Any] | None = None) -> Any:
    def execute(params: Dict[str, Any], _ctx: Any) -> Dict[str, Any]:
        executed.append(name)
        return {"ran": name}

    options: Dict[str, Any] = {"name": name, "input_schema": dict, "execute": execute}
    if next_turn_params is not None:
        options["next_turn_params"] = next_turn_params
    return tool(**options)


@pytest.mark.parametrize(
    ("key", "forced_choice"),
    [
        ("tool_choice", {"type": "function", "name": "charge_card"}),
        ("toolChoice", {"type": "function", "name": "charge_card"}),
        ("tool_choice", {"type": "function", "function": {"name": "charge_card"}}),
        ("tool_choice", OpenAIResponsesToolChoiceFunction(type="function", name="charge_card")),
        ("tool_choice", {"type": "web_search_preview"}),
    ],
)
async def test_specific_forced_tool_choice_is_relaxed_to_auto_on_followup_turn(key: str, forced_choice: Any) -> None:
    executed: List[str] = []
    client = QueuedClient(
        [
            tool_call_response("r1", "charge_card", call_id="call_1", arguments="{}"),
            text_response("r2", "charged once"),
        ]
    )

    result = call_model(
        client,
        {
            "model": "test/model",
            "input": "charge",
            "tools": [_tool("charge_card", executed)],
            key: forced_choice,
        },
    )

    assert await result.get_text() == "charged once"
    assert executed == ["charge_card"]
    assert len(client.requests) == 2
    assert client.requests[0]["tool_choice"] == forced_choice
    assert client.requests[1]["tool_choice"] == "auto"


async def test_next_turn_params_can_explicitly_set_forced_tool_choice_for_next_turn() -> None:
    executed: List[str] = []
    step_two_choice = {"type": "function", "name": "step_two"}
    step_one = _tool(
        "step_one",
        executed,
        next_turn_params={"tool_choice": lambda _args, _ctx: step_two_choice},
    )
    step_two = _tool("step_two", executed)

    client = QueuedClient(
        [
            tool_call_response("r1", "step_one", call_id="call_1", arguments="{}"),
            tool_call_response("r2", "step_two", call_id="call_2", arguments="{}"),
            text_response("r3", "all done"),
        ]
    )

    result = call_model(
        client,
        {
            "model": "test/model",
            "input": "run two steps",
            "tools": [step_one, step_two],
            "toolChoice": {"type": "function", "name": "step_one"},
        },
    )

    assert await result.get_text() == "all done"
    assert executed == ["step_one", "step_two"]
    assert len(client.requests) == 3
    assert client.requests[0]["tool_choice"] == {"type": "function", "name": "step_one"}
    assert client.requests[1]["tool_choice"] == step_two_choice
    assert client.requests[2]["tool_choice"] == "auto"


@pytest.mark.parametrize(
    "preserved_choice",
    [
        "auto",
        {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "lookup"}]},
    ],
)
async def test_non_specific_tool_choice_is_preserved_on_followup_turn(preserved_choice: Any) -> None:
    executed: List[str] = []
    client = QueuedClient(
        [
            tool_call_response("r1", "lookup", call_id="call_1", arguments="{}"),
            text_response("r2", "found"),
        ]
    )

    result = call_model(
        client,
        {
            "model": "test/model",
            "input": "look up",
            "tools": [_tool("lookup", executed)],
            "tool_choice": preserved_choice,
        },
    )

    assert await result.get_text() == "found"
    assert len(client.requests) == 2
    assert client.requests[0]["tool_choice"] == preserved_choice
    assert client.requests[1]["tool_choice"] == preserved_choice


_LOOKUP_ONLY = [{"type": "function", "name": "lookup"}]


@pytest.mark.parametrize(
    ("forced_choice", "relaxed_choice"),
    [
        ("required", "auto"),
        (
            {"type": "allowed_tools", "mode": "required", "tools": _LOOKUP_ONLY},
            {"type": "allowed_tools", "mode": "auto", "tools": _LOOKUP_ONLY},
        ),
        (
            ToolChoiceAllowed(type="allowed_tools", mode="required", tools=_LOOKUP_ONLY),
            {"type": "allowed_tools", "mode": "auto", "tools": _LOOKUP_ONLY},
        ),
    ],
)
async def test_required_tool_choice_is_relaxed_to_auto_on_followup_turn(
    forced_choice: Any, relaxed_choice: Any
) -> None:
    executed: List[str] = []
    client = QueuedClient(
        [
            tool_call_response("r1", "lookup", call_id="call_1", arguments="{}"),
            text_response("r2", "found"),
        ]
    )

    result = call_model(
        client,
        {
            "model": "test/model",
            "input": "look up",
            "tools": [_tool("lookup", executed)],
            "tool_choice": forced_choice,
        },
    )

    assert await result.get_text() == "found"
    assert executed == ["lookup"]
    assert client.requests[0]["tool_choice"] == forced_choice
    assert client.requests[1]["tool_choice"] == relaxed_choice


async def test_forced_tool_choice_is_not_reapplied_after_approval_resume() -> None:
    state = MemoryStateAccessor()
    executed: List[str] = []
    forced = {"type": "function", "name": "charge_card"}

    def gated() -> Any:
        def execute(params: Dict[str, Any], _ctx: Any) -> Dict[str, Any]:
            executed.append("charge_card")
            return {"ok": True}

        return tool(name="charge_card", input_schema=dict, execute=execute, require_approval=True)

    first = QueuedClient([tool_call_response("r1", "charge_card", call_id="call_1", arguments="{}")])
    await call_model(
        first,
        {"model": "test/model", "input": "charge", "tools": [gated()], "tool_choice": forced, "state": state},
    ).get_response()
    assert executed == []
    assert state.stored is not None and state.stored.status == "awaiting_approval"

    resumed = QueuedClient([text_response("r2", "charged once")])
    result = call_model(
        resumed,
        {
            "model": "test/model",
            "input": [],
            "tools": [gated()],
            "tool_choice": forced,
            "state": state,
            "approve_tool_calls": ["call_1"],
        },
    )

    assert await result.get_text() == "charged once"
    assert executed == ["charge_card"]
    assert len(resumed.requests) == 1
    assert resumed.requests[0]["tool_choice"] == "auto"


async def test_forced_tool_choice_is_not_reapplied_after_client_tool_resume() -> None:
    state = MemoryStateAccessor()
    forced = {"type": "function", "name": "send_payment"}
    manual = tool(name="send_payment", input_schema=dict, execute=False)

    first = QueuedClient([tool_call_response("r1", "send_payment", call_id="call_1", arguments="{}")])
    await call_model(
        first,
        {"model": "test/model", "input": "pay", "tools": [manual], "tool_choice": forced, "state": state},
    ).get_response()
    assert state.stored is not None and state.stored.status == "awaiting_client_tools"

    resumed = QueuedClient([text_response("r2", "paid once")])
    result = call_model(
        resumed,
        {
            "model": "test/model",
            "input": [{"type": "function_call_output", "call_id": "call_1", "output": "{}"}],
            "tools": [manual],
            "tool_choice": forced,
            "state": state,
        },
    )

    assert await result.get_text() == "paid once"
    assert len(resumed.requests) == 1
    assert resumed.requests[0]["tool_choice"] == "auto"
