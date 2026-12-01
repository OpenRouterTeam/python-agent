"""Specific forced tool_choice is one-shot on follow-up turns unless re-set via next_turn_params."""

from __future__ import annotations

from typing import Any, Dict, List

import pytest
from openrouter.components import OpenAIResponsesToolChoiceFunction

from openrouter_agent import call_model, tool
from tests._fixtures import QueuedClient, text_response, tool_call_response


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
async def test_specific_forced_tool_choice_is_cleared_on_followup_turn(key: str, forced_choice: Any) -> None:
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
    assert "tool_choice" not in client.requests[1]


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
    assert "tool_choice" not in client.requests[2]


@pytest.mark.parametrize(
    "preserved_choice",
    [
        "auto",
        "required",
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
