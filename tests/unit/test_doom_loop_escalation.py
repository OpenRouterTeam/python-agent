"""The doom-loop `escalate` rung: config resolution, ladder placement and budget.

Ports `packages/agent/tests/unit/doom-loop-escalation.test.ts`.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

import pytest

from openrouter_agent import HooksManager, call_model
from openrouter_agent.doom_loop import (
    DoomLoopCallRecord,
    DoomLoopMonitor,
    ResolvedDoomLoopConfig,
    ResolvedEscalationConfig,
    resolve_doom_loop_option,
)
from tests._doom_loop import (
    call_item,
    collect,
    counted_tool,
    ladder_of,
    override,
    say,
    search_turns,
    text_turn,
    turn,
    user_messages,
)
from tests._fixtures import MemoryStateAccessor, QueuedClient

#: Escalate at streak 2, block/stop far away: isolates the recovery rung.
ESCALATE_AT_2: Dict[str, Any] = {"observe": 1, "steer": False, "escalate": 2, "block": 5, "stop": 8}


def make_config(max_escalations: int = 2) -> ResolvedDoomLoopConfig:
    return resolve_doom_loop_option(
        {"ladder": ESCALATE_AT_2, "escalation": {"model": "openai/gpt-5", "max_escalations": max_escalations}}
    )


def summary(record: DoomLoopCallRecord) -> Optional[Tuple[str, int]]:
    return (record.verdict.action, record.verdict.streak) if record.verdict else None


def test_resolves_a_mechanism_with_the_default_budget() -> None:
    resolved = resolve_doom_loop_option({"ladder": {"escalate": 3}, "escalation": {"model": "openai/gpt-5"}})
    assert resolved.escalation == ResolvedEscalationConfig(max_escalations=2, model="openai/gpt-5", advisor=None)
    assert resolved.ladder.escalate == 3


def test_warns_and_disables_the_rung_without_a_mechanism() -> None:
    with pytest.warns(UserWarning, match="no escalation config"):
        resolved = resolve_doom_loop_option({"ladder": {"escalate": 3}})
    assert resolved.escalation is None


def test_warns_when_a_mechanism_is_configured_but_the_rung_is_disabled() -> None:
    with pytest.warns(UserWarning, match="escalate ladder rung is disabled"):
        resolved = resolve_doom_loop_option({"escalation": {"model": "openai/gpt-5"}})
    # Mechanism kept (hook overrides may still use it); rung stays off.
    assert resolved.escalation == ResolvedEscalationConfig(max_escalations=2, model="openai/gpt-5")
    assert resolved.ladder.escalate is False


def test_clamps_an_invalid_max_escalations_to_the_default() -> None:
    escalation = make_config(max_escalations=0).escalation
    assert escalation is not None
    assert escalation.max_escalations == 2


async def test_fires_between_steer_and_block_and_repeats_while_budget_remains() -> None:
    monitor = DoomLoopMonitor(make_config())
    # The engine consumes budget at application time, so the rung keeps firing.
    results = [summary(await monitor.record_tool_call("search", {"q": "same"}, r)) for r in (1, 2, 3)]
    assert results == [("observe", 1), ("escalate", 2), ("escalate", 3)]


async def test_falls_through_to_weaker_rungs_once_the_budget_is_exhausted() -> None:
    monitor = DoomLoopMonitor(make_config(max_escalations=1))
    args = {"q": "same"}
    await monitor.record_tool_call("search", args, 1)
    assert summary(await monitor.record_tool_call("search", args, 2)) == ("escalate", 2)
    monitor.consume_escalation()
    assert monitor.can_escalate() is False
    # Escalate crossed but unavailable -> observe (steer disabled, block at 5).
    assert summary(await monitor.record_tool_call("search", args, 3)) == ("observe", 3)
    await monitor.record_tool_call("search", args, 4)
    assert summary(await monitor.record_tool_call("search", args, 5)) == ("block", 5)


def test_escalations_used_round_trips_through_serialized_state() -> None:
    monitor = DoomLoopMonitor(make_config())
    monitor.consume_escalation()
    blob = json.loads(json.dumps(monitor.get_state()))
    assert blob["escalations_used"] == 1

    resumed = DoomLoopMonitor(make_config(), blob)
    assert resumed.can_escalate() is True
    resumed.consume_escalation()
    assert resumed.can_escalate() is False


async def run_escalated(responses: List[Any], escalation: Any, **options: Any) -> Tuple[QueuedClient, str]:
    """Run a `web_search` agent on `cheap-model` with the recovery rung isolated."""
    client = QueuedClient(responses)
    request: Dict[str, Any] = {
        "model": "cheap-model",
        "input": "go",
        "tools": [counted_tool("web_search", [])],
        "doom_loop": {"ladder": ESCALATE_AT_2, "escalation": escalation},
        **options,
    }
    return client, await call_model(client, request).get_text()


def models_of(client: QueuedClient) -> List[str]:
    return [request["model"] for request in client.requests]


def advisor_of(request: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [tool["parameters"] for tool in request["tools"] if tool.get("type") == "openrouter:advisor"]


class TestEngineEscalationRecovery:
    async def test_swaps_the_model_for_exactly_one_turn_then_reverts(self) -> None:
        client, text = await run_escalated(
            [*search_turns("same", "same", "different now"), text_turn("recovered")], {"model": "frontier-model"}
        )
        assert text == "recovered"
        assert models_of(client) == ["cheap-model", "cheap-model", "frontier-model", "cheap-model"]

    async def test_injects_a_pinned_advisor_for_the_escalated_turn_only(self) -> None:
        client, _ = await run_escalated(
            [*search_turns("same", "same", "unblocked"), text_turn("done")], {"advisor": True}
        )
        escalated = client.requests[2]
        (parameters,) = advisor_of(escalated)
        # snake_case: the generated SDK's AdvisorServerToolConfig field, not upstream's forwardTranscript.
        assert parameters["forward_transcript"] is True
        assert "escalation advisor" in parameters["instructions"]
        assert escalated["tool_choice"] == {
            "type": "allowed_tools",
            "mode": "required",
            "tools": [{"type": "openrouter:advisor"}],
        }
        # Advisor-only escalation leaves the model, and the configured tools, alone.
        assert models_of(client) == ["cheap-model"] * 4
        assert escalated["tools"][:-1] == client.requests[0]["tools"]
        assert client.requests[3]["tools"] == client.requests[0]["tools"]
        assert client.requests[3].get("tool_choice") is None

    async def test_does_not_consume_a_caller_choice_replaced_by_an_advisor(self) -> None:
        forced = {"type": "function", "name": "web_search"}
        client, _ = await run_escalated(
            [*search_turns("same", "same", "unblocked"), text_turn("done")],
            {"advisor": True},
            tool_choice=lambda context: forced if context["number_of_turns"] >= 2 else "auto",
        )
        choices = [request["tool_choice"] for request in client.requests]
        assert choices[:2] == ["auto", "auto"]
        assert (choices[2]["type"], choices[2]["mode"]) == ("allowed_tools", "required")
        # The caller's choice never reached dispatch 2, so it is still armed.
        assert choices[3] == forced

    async def test_advisor_config_merges_over_the_defaults(self) -> None:
        client, _ = await run_escalated(
            [*search_turns("same", "same"), text_turn("done")],
            {"advisor": {"model": "anthropic/claude-opus-4.6", "forward_transcript": False}},
        )
        (parameters,) = advisor_of(client.requests[2])
        assert parameters["model"] == "anthropic/claude-opus-4.6"
        assert parameters["forward_transcript"] is False
        assert "escalation advisor" in parameters["instructions"]

    async def test_a_steer_notice_accompanies_the_escalated_turn(self) -> None:
        client, _ = await run_escalated([*search_turns("same", "same"), text_turn("done")], {"model": "frontier-model"})
        notice = "escalated turn follows"
        assert [len(user_messages(client, index, notice)) for index in range(3)] == [0, 0, 1]

    async def test_consumes_budget_per_applied_escalation_then_falls_through(self) -> None:
        hooks = HooksManager()
        detections = collect(hooks, "DoomLoopDetected")
        state = MemoryStateAccessor()
        client, _ = await run_escalated(
            [*search_turns(*["same"] * 6), text_turn("gave up")],
            {"model": "frontier-model", "max_escalations": 1},
            state=state,
            hooks=hooks,
        )
        # The final text turn also crosses observe@1 through the text detector.
        assert ladder_of([d for d in detections if d["detector"] == "tool-fingerprint"]) == [
            ("observe", 1),
            ("escalate", 2),
            ("observe", 3),
            ("observe", 4),
            ("block", 5),
            ("block", 6),
        ]
        assert models_of(client).count("frontier-model") == 1
        assert state.stored is not None and state.stored.doom_loop is not None
        assert state.stored.doom_loop["escalations_used"] == 1

    @pytest.mark.parametrize(
        ("escalation", "third_model"), [({"model": "frontier-model"}, "frontier-model"), (None, "cheap-model")]
    )
    @pytest.mark.filterwarnings("ignore:.*escalate ladder rung is disabled")
    async def test_hook_override_escalate_needs_a_config(self, escalation: Any, third_model: str) -> None:
        # Without a config the override downgrades to observe: no crash, no model change.
        doom_loop: Dict[str, Any] = {"ladder": {"observe": 2, "block": 5, "stop": 8}}
        if escalation is not None:
            doom_loop["escalation"] = escalation
        client, text = await run_escalated(
            [*search_turns("same", "same"), text_turn("done")],
            None,
            doom_loop=doom_loop,
            hooks=override("escalate"),
        )
        assert text == "done"
        assert models_of(client) == ["cheap-model", "cheap-model", third_model]

    async def test_text_detector_verdicts_can_escalate_too(self) -> None:
        # Same filler, different calls: only the text streak fires.
        filler = "Let me look somewhere else."
        client, _ = await run_escalated(
            [
                turn(say(filler), call_item("web_search", {"query": "q1"})),
                turn(say(filler), call_item("web_search", {"query": "q2"})),
                *search_turns("q3"),
                text_turn("unblocked"),
            ],
            {"model": "frontier-model"},
        )
        assert models_of(client) == ["cheap-model", "cheap-model", "frontier-model", "cheap-model"]

    async def test_two_detectors_firing_in_one_window_escalate_once(self) -> None:
        state = MemoryStateAccessor()
        same = [turn(say("Trying the same thing."), call_item("web_search", {"query": "same"})) for _ in range(2)]
        client, _ = await run_escalated(
            [*same, text_turn("done")], {"model": "frontier-model", "max_escalations": 5}, state=state
        )
        assert models_of(client) == ["cheap-model", "cheap-model", "frontier-model"]
        assert state.stored is not None and state.stored.doom_loop is not None
        assert state.stored.doom_loop["escalations_used"] == 1
