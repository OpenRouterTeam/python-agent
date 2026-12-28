"""A forced tool choice is spent once, until its resolved value changes.

Ports `packages/agent/tests/unit/tool-choice-relaxation.test.ts`. Its four single-follow-up
cases (`required`, a specific tool, `allowed_tools` required, and an unchanged `auto`) are
already in `test_forced_tool_choice_one_shot.py`.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Optional

import pytest

from openrouter_agent import call_model, step_count_is, tool
from openrouter_agent.doom_loop import canonicalize_key_material
from openrouter_agent.tool_types import ConversationState
from tests._fixtures import MemoryStateAccessor, QueuedClient, text_response, tool_call_response

FORCED = {"type": "function", "name": "get_weather"}
REQUIRED_KEY = canonicalize_key_material("required")


def weather_tool(**options: Any) -> Any:
    options.setdefault("execute", lambda _params, _ctx: {"temperature": 22})
    return tool(name="get_weather", input_schema=dict, **options)


def weather_calls(count: int, start: int = 1) -> List[Dict[str, Any]]:
    return [
        tool_call_response(f"r{n}", "get_weather", call_id=f"call_{n}", arguments='{"location":"Tokyo"}')
        for n in range(start, start + count)
    ]


def request_for(tool_def: Any, choice: Any, **options: Any) -> Dict[str, Any]:
    return {"model": "m", "input": "Weather in Tokyo?", "tools": [tool_def], "tool_choice": choice, **options}


@pytest.mark.parametrize(
    ("choice", "sent"),
    [
        pytest.param("required", ["required", "auto", "auto", "auto"], id="unchanged-stays-relaxed"),
        pytest.param(
            lambda ctx: "required" if ctx["number_of_turns"] == 0 else FORCED,
            ["required", FORCED, "auto", "auto"],
            id="a-different-value-re-arms",
        ),
        pytest.param(
            lambda ctx: "auto" if ctx["number_of_turns"] == 1 else "required",
            ["required", "auto", "required", "auto"],
            id="an-unforced-turn-re-arms",
        ),
    ],
)
async def test_choice_sent_on_each_turn(choice: Any, sent: List[Any]) -> None:
    client = QueuedClient([*weather_calls(3), text_response("done", "Done.")])
    result = call_model(client, request_for(weather_tool(), choice, stop_when=step_count_is(5)))
    assert await result.get_text() == "Done."
    assert [request["tool_choice"] for request in client.requests] == sent
    # Only the choice relaxes: the model may still call a tool on every turn.
    assert client.requests[0]["tools"]
    assert all(request["tools"] == client.requests[0]["tools"] for request in client.requests)


async def test_still_forbids_tools_on_the_final_turn_when_the_budget_is_exhausted() -> None:
    client = QueuedClient([*weather_calls(2), text_response("done", "Final summary.")])
    result = call_model(
        client, request_for(weather_tool(), "required", stop_when=step_count_is(1), allow_final_response=True)
    )
    assert await result.get_text() == "Final summary."
    assert [request["tool_choice"] for request in client.requests] == ["required", "auto", "none"]


async def test_satisfaction_survives_an_approval_resume_and_resets_on_completion() -> None:
    state = MemoryStateAccessor()
    client = QueuedClient([*weather_calls(1), text_response("done", "It is 22 degrees."), *weather_calls(1, start=2)])
    request = request_for(weather_tool(require_approval=True), "required", state=state)

    await call_model(client, request).get_response()
    assert state.stored is not None
    assert state.stored.status == "awaiting_approval"
    assert state.stored.consumed_forced_tool_choice_key == REQUIRED_KEY

    resumed = call_model(client, {**request, "input": [], "approve_tool_calls": ["call_1"]})
    assert await resumed.get_text() == "It is 22 degrees."
    assert state.stored.status == "complete"
    assert state.stored.consumed_forced_tool_choice_key is None

    await call_model(client, {**request, "input": "Start a new weather request."}).get_response()
    assert [sent["tool_choice"] for sent in client.requests] == ["required", "auto", "required"]


async def test_an_interrupted_run_does_not_spend_the_choice_of_a_fresh_request() -> None:
    class InterruptingAccessor(MemoryStateAccessor):
        """Reports a user interruption on the loop's first check (the second load)."""

        loads = 0

        async def load(self) -> Optional[ConversationState]:
            self.loads += 1
            if self.loads == 2 and self.stored is not None:
                return dataclasses.replace(self.stored, interrupted_by="user")
            return self.stored

    state = InterruptingAccessor()
    client = QueuedClient(weather_calls(2))
    await call_model(client, request_for(weather_tool(), "required", state=state)).get_response()
    assert state.stored is not None
    assert state.stored.status == "interrupted"
    assert state.stored.consumed_forced_tool_choice_key is None

    fresh = request_for(weather_tool(require_approval=True), "required", state=state)
    await call_model(client, fresh).get_response()
    assert [sent["tool_choice"] for sent in client.requests] == ["required", "required"]


async def test_relaxes_the_first_request_after_a_manual_client_tool_resume() -> None:
    state = MemoryStateAccessor()
    client = QueuedClient([*weather_calls(1), text_response("done", "It is 22 degrees.")])
    request = request_for(weather_tool(execute=False), "required", state=state)

    await call_model(client, request).get_response()
    assert state.stored is not None
    assert state.stored.status == "awaiting_client_tools"
    assert state.stored.consumed_forced_tool_choice_key == REQUIRED_KEY

    output = {"type": "function_call_output", "callId": "call_1", "output": '{"temperature":22}'}
    assert await call_model(client, {**request, "input": [output]}).get_text() == "It is 22 degrees."
    assert [sent["tool_choice"] for sent in client.requests] == ["required", "auto"]
