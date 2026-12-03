"""Port of upstream tests/unit/tool-choice-relaxation.test.ts (DEV-785, #100).

A forced tool choice (`"required"`, a specific tool, or `allowed_tools` with
`mode: "required"`) is one-shot: once a response dispatched under it called a
tool, follow-up turns get the relaxed form (`"auto"`, or `allowed_tools` with
`mode: "auto"`) so the model can answer in text instead of being looped
through tool calls until the step budget runs out. A tool-computed
`tool_choice` from `next_turn_params` becomes the new configured choice and
re-arms (#114).
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, List

import pytest
from openrouter.components import OpenAIResponsesToolChoiceFunction

from openrouter_agent import (
    call_model,
    create_initial_state,
    deserialize_conversation_state,
    serialize_conversation_state,
    step_count_is,
    tool,
)
from tests._fixtures import MemoryStateAccessor, QueuedClient, text_response, tool_call_response


def _weather_tool(executed: List[Dict[str, Any]]) -> Any:
    def execute(params: Dict[str, Any], _ctx: Any) -> Dict[str, Any]:
        executed.append(params)
        return {"temperature": 22}

    return tool(name="get_weather", input_schema=dict, execute=execute)


def _weather_call(response_id: str, call_id: str) -> Dict[str, Any]:
    return tool_call_response(response_id, "get_weather", call_id=call_id, arguments='{"location":"Tokyo"}')


async def test_relaxes_required_to_auto_after_a_successful_tool_round() -> None:
    executed: List[Dict[str, Any]] = []
    client = QueuedClient([_weather_call("resp_1", "call_1"), text_response("resp_text", "It is 22 degrees.")])

    text = await call_model(
        client,
        {
            "model": "test-model",
            "input": "What is the weather in Tokyo?",
            "tools": [_weather_tool(executed)],
            "tool_choice": "required",
            "stop_when": step_count_is(5),
        },
    ).get_text()

    assert text == "It is 22 degrees."
    assert len(client.requests) == 2
    assert executed == [{"location": "Tokyo"}]
    # Initial turn: the caller's forced choice reaches the wire intact.
    assert client.requests[0]["tool_choice"] == "required"
    # Follow-up: relaxed to "auto" with tools still present, so the model may
    # call another tool OR answer in text.
    assert client.requests[1]["tool_choice"] == "auto"
    assert client.requests[1]["tools"] == client.requests[0]["tools"]


@pytest.mark.parametrize(
    ("key", "forced_choice"),
    [
        ("tool_choice", {"type": "function", "name": "get_weather"}),
        ("toolChoice", {"type": "function", "name": "get_weather"}),
        ("tool_choice", {"type": "function", "function": {"name": "get_weather"}}),
        ("tool_choice", OpenAIResponsesToolChoiceFunction(type="function", name="get_weather")),
        ("tool_choice", {"type": "web_search_preview"}),
    ],
)
async def test_relaxes_a_forced_specific_tool_choice_after_a_successful_tool_round(
    key: str, forced_choice: Any
) -> None:
    executed: List[Dict[str, Any]] = []
    client = QueuedClient([_weather_call("resp_1", "call_1"), text_response("resp_text", "Done.")])

    text = await call_model(
        client,
        {
            "model": "test-model",
            "input": "What is the weather in Tokyo?",
            "tools": [_weather_tool(executed)],
            key: forced_choice,
            "stop_when": step_count_is(5),
        },
    ).get_text()

    assert text == "Done."
    assert len(executed) == 1
    assert len(client.requests) == 2
    assert client.requests[0]["tool_choice"] == forced_choice
    assert client.requests[1]["tool_choice"] == "auto"


async def test_relaxes_allowed_tools_mode_required_to_auto_keeping_the_tool_set() -> None:
    allowed_tools = [{"type": "function", "name": "get_weather"}]
    client = QueuedClient([_weather_call("resp_1", "call_1"), text_response("resp_text", "Done.")])

    text = await call_model(
        client,
        {
            "model": "test-model",
            "input": "What is the weather in Tokyo?",
            "tools": [_weather_tool([])],
            "tool_choice": {"type": "allowed_tools", "mode": "required", "tools": allowed_tools},
            "stop_when": step_count_is(5),
        },
    ).get_text()

    assert text == "Done."
    assert client.requests[1]["tool_choice"] == {"type": "allowed_tools", "mode": "auto", "tools": allowed_tools}


@pytest.mark.parametrize(
    "preserved_choice",
    [
        "auto",
        {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "get_weather"}]},
    ],
)
async def test_keeps_unforced_tool_choice_unchanged_on_followup_turns(preserved_choice: Any) -> None:
    client = QueuedClient([_weather_call("resp_1", "call_1"), text_response("resp_text", "Done.")])

    await call_model(
        client,
        {
            "model": "test-model",
            "input": "What is the weather in Tokyo?",
            "tools": [_weather_tool([])],
            "tool_choice": preserved_choice,
            "stop_when": step_count_is(5),
        },
    ).get_text()

    assert len(client.requests) == 2
    assert client.requests[0]["tool_choice"] == preserved_choice
    assert client.requests[1]["tool_choice"] == preserved_choice


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Pre-existing parity gap (not part of the tool-choice change): upstream evaluates stop_when "
        "against executed tool rounds (model-result.ts shouldStopExecution over allToolExecutionRounds), "
        "so step_count_is(1) allows one tool round; this port counts every response in self._steps, "
        "so it stops one round earlier and the second request is already the forced final turn."
    ),
)
async def test_still_forces_the_final_no_tools_turn_when_the_budget_is_exhausted() -> None:
    # The relaxed "auto" follow-up returns another tool call and step_count_is(1)
    # halts the loop there -- the run must still end via the forced final turn.
    client = QueuedClient(
        [
            _weather_call("resp_1", "call_1"),
            _weather_call("resp_2", "call_2"),
            text_response("resp_text", "Final summary."),
        ]
    )

    text = await call_model(
        client,
        {
            "model": "test-model",
            "input": "What is the weather in Tokyo?",
            "tools": [_weather_tool([])],
            "tool_choice": "required",
            "stop_when": step_count_is(1),
            "allow_final_response": True,
        },
    ).get_text()

    assert text == "Final summary."
    assert len(client.requests) == 3
    assert client.requests[1]["tool_choice"] == "auto"
    assert client.requests[2]["tool_choice"] == "none"


async def test_keeps_an_unchanged_consumed_choice_relaxed_across_multiple_followups() -> None:
    client = QueuedClient(
        [
            _weather_call("resp_1", "call_1"),
            _weather_call("resp_2", "call_2"),
            text_response("resp_text", "Final summary."),
        ]
    )

    text = await call_model(
        client,
        {
            "model": "test-model",
            "input": "What is the weather in Tokyo?",
            "tools": [_weather_tool([])],
            "tool_choice": "required",
            "stop_when": step_count_is(5),
        },
    ).get_text()

    assert text == "Final summary."
    assert [request["tool_choice"] for request in client.requests] == ["required", "auto", "auto"]


async def test_next_turn_params_tool_choice_rearms_a_different_forced_value() -> None:
    """A tool-computed forced choice is the new configured policy: it applies to
    the next turn, then is itself consumed and relaxed (upstream #114 + #100)."""
    executed: List[str] = []
    step_two_choice = {"type": "function", "name": "step_two"}

    def make(name: str, **extra: Any) -> Any:
        def execute(_params: Dict[str, Any], _ctx: Any) -> Dict[str, Any]:
            executed.append(name)
            return {"ran": name}

        return tool(name=name, input_schema=dict, execute=execute, **extra)

    client = QueuedClient(
        [
            tool_call_response("r1", "step_one", call_id="call_1"),
            tool_call_response("r2", "step_two", call_id="call_2"),
            text_response("r3", "all done"),
        ]
    )

    result = call_model(
        client,
        {
            "model": "test/model",
            "input": "run two steps",
            "tools": [
                make("step_one", next_turn_params={"tool_choice": lambda _args, _ctx: step_two_choice}),
                make("step_two"),
            ],
            "toolChoice": {"type": "function", "name": "step_one"},
        },
    )

    assert await result.get_text() == "all done"
    assert executed == ["step_one", "step_two"]
    assert [request["tool_choice"] for request in client.requests] == [
        {"type": "function", "name": "step_one"},
        step_two_choice,
        "auto",
    ]


async def test_persists_satisfaction_across_approval_resume_and_resets_after_completion() -> None:
    executed: List[Dict[str, Any]] = []

    def execute(params: Dict[str, Any], _ctx: Any) -> Dict[str, Any]:
        executed.append(params)
        return {"temperature": 22}

    approval_weather = tool(name="get_weather", input_schema=dict, execute=execute, require_approval=True)
    state = MemoryStateAccessor()
    client = QueuedClient(
        [
            _weather_call("resp_1", "call_1"),
            text_response("resp_text", "It is 22 degrees."),
            _weather_call("resp_2", "call_2"),
        ]
    )
    base = {"model": "test-model", "tools": [approval_weather], "tool_choice": "required", "state": state}

    await call_model(client, {**base, "input": "What is the weather in Tokyo?"}).get_response()

    assert client.requests[0]["tool_choice"] == "required"
    assert state.stored is not None
    assert state.stored.status == "awaiting_approval"
    # Same canonical form as upstream's RFC 8785 key for a string choice.
    assert state.stored.consumed_forced_tool_choice_key == '"required"'

    resumed_text = await call_model(client, {**base, "input": [], "approve_tool_calls": ["call_1"]}).get_text()

    assert resumed_text == "It is 22 degrees."
    assert executed == [{"location": "Tokyo"}]
    assert client.requests[1]["tool_choice"] == "auto"
    assert state.stored.status == "complete"
    assert state.stored.consumed_forced_tool_choice_key is None

    # A new conversational turn is a new logical run: it may force again.
    await call_model(client, {**base, "input": "Start a new weather request."}).get_response()

    assert len(client.requests) == 3
    assert client.requests[2]["tool_choice"] == "required"


async def test_relaxes_the_first_model_request_after_a_manual_client_tool_resume() -> None:
    manual_weather = tool(name="get_weather", input_schema=dict, execute=False)
    state = MemoryStateAccessor()
    client = QueuedClient([_weather_call("resp_1", "call_1"), text_response("resp_text", "It is 22 degrees.")])
    base = {"model": "test-model", "tools": [manual_weather], "tool_choice": "required", "state": state}

    await call_model(client, {**base, "input": "What is the weather in Tokyo?"}).get_response()

    assert state.stored is not None
    assert state.stored.status == "awaiting_client_tools"
    assert state.stored.consumed_forced_tool_choice_key == '"required"'

    resumed_text = await call_model(
        client,
        {
            **base,
            "input": [{"type": "function_call_output", "callId": "call_1", "output": '{"temperature":22}'}],
        },
    ).get_text()

    assert resumed_text == "It is 22 degrees."
    assert len(client.requests) == 2
    assert client.requests[1]["tool_choice"] == "auto"


def test_consumed_key_round_trips_through_serialization() -> None:
    state = dataclasses.replace(create_initial_state(), consumed_forced_tool_choice_key='"required"')

    restored = deserialize_conversation_state(serialize_conversation_state(state))

    assert restored.consumed_forced_tool_choice_key == '"required"'
