"""Doom-loop detection in the `call_model` tool loop, against a scripted model.

Ports `packages/agent/tests/unit/doom-loop-integration.test.ts`, except its module-level
"resolveLoopKeyMaterial can throw" case, which lives in `test_doom_loop.py`.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

import pytest

from openrouter_agent import HooksManager, call_model, tool
from openrouter_agent.conversation_state import deserialize_conversation_state, serialize_conversation_state
from tests._doom_loop import (
    call_item,
    call_turn,
    collect,
    counted_tool,
    ladder_of,
    override,
    say,
    search_turns,
    sent_outputs,
    text_turn,
    turn,
)
from tests._fixtures import MemoryStateAccessor, QueuedClient, function_call_item

pytestmark = pytest.mark.filterwarnings("ignore:.*can never fire")


def normalized_query(args: Dict[str, Any]) -> str:
    return args["query"].strip().lower()


def search_tool(runs: List[Any]) -> Any:
    return counted_tool("web_search", runs, loop_key=normalized_query)


def request_for(*tools: Any, **options: Any) -> Dict[str, Any]:
    return {"model": "m", "input": "go", "tools": list(tools), "doom_loop": True, **options}


async def test_a_repeating_fan_out_observes_then_blocks_as_a_whole() -> None:
    runs: List[Any] = []
    hooks = HooksManager()
    detections = collect(hooks, "DoomLoopDetected")
    paths = [{"path": path} for path in "abc"]
    client = QueuedClient([*(turn(*(call_item("read", p) for p in paths)) for _ in range(4)), text_turn("recovered")])
    result = call_model(client, request_for(counted_tool("read", runs), hooks=hooks))

    assert await result.get_text() == "recovered"
    assert ladder_of(detections) == [("observe", 2)] * 3 + [("block", 3)] * 3 + [("block", 4)] * 3
    assert runs == paths * 2
    # The round detector's wording. Per-call counts give the same actions and streaks, so
    # only the message proves the round was declared correctly.
    assert ["same set of 3 parallel calls" in d["message"] for d in detections] == [True] * 9


async def test_a_batch_with_duplicate_call_ids_is_refused_before_detection() -> None:
    # Deliberate divergence: upstream executes such a batch and must still detect the
    # repeat. This port refuses it (ModelResult._assert_unique_call_ids), so nothing runs
    # and there is no loop to detect.
    runs: List[Any] = []
    hooks = HooksManager()
    detections = collect(hooks, "DoomLoopDetected")
    batch = [function_call_item("call_X", "read", json.dumps({"path": path})) for path in ("a", "b0")]
    client = QueuedClient([turn(*batch)])
    with pytest.raises(ValueError, match='more than one function_call with call_id "call_X"'):
        await call_model(client, request_for(counted_tool("read", runs), hooks=hooks)).get_text()
    assert runs == []
    assert detections == []
    assert len(client.requests) == 1


class TestRepeatedToolCall:
    async def test_observes_at_2_blocks_at_3_and_lets_the_model_recover(self) -> None:
        runs: List[Any] = []
        hooks = HooksManager()
        detections = collect(hooks, "DoomLoopDetected")
        # Case and whitespace vary; the loop_key collapses them.
        client = QueuedClient(
            [*search_turns("openrouter sdk", "OpenRouter SDK", "  openrouter sdk  "), text_turn("Here is my answer.")]
        )
        result = call_model(client, request_for(search_tool(runs), hooks=hooks))
        assert await result.get_text() == "Here is my answer."
        assert len(runs) == 2
        assert ladder_of(detections) == [("observe", 2), ("block", 3)]
        assert (detections[0]["detector"], detections[0]["tool_name"]) == ("tool-fingerprint", "web_search")
        blocked = sent_outputs(client, 3)[-1]
        for fragment in ("Doom loop suspected", "web_search", "3 consecutive rounds"):
            assert fragment in blocked

    async def test_stops_at_the_stop_threshold(self) -> None:
        turns = search_turns(*["same query"] * 10)
        client = QueuedClient(turns)
        runs: List[Any] = []
        result = call_model(
            client, request_for(search_tool(runs), doom_loop={"ladder": {"observe": 2, "block": 3, "stop": 4}})
        )
        response = await result.get_response()
        assert len(client.requests) == 4
        assert len(runs) == 2
        verdict = await result.get_doom_loop_verdict()
        assert verdict is not None
        assert (verdict.action, verdict.detector, verdict.streak, verdict.tool_name) == (
            "stop",
            "tool-fingerprint",
            4,
            "web_search",
        )
        # The run surfaces its last response instead of raising.
        assert response["id"] == turns[3]["id"]

    async def test_a_stop_emits_session_end_doom_loop(self) -> None:
        hooks = HooksManager()
        ends = collect(hooks, "SessionEnd")
        client = QueuedClient(search_turns(*["x"] * 6))
        await call_model(
            client, request_for(search_tool([]), doom_loop={"ladder": {"stop": 3}}, hooks=hooks)
        ).get_response()
        assert [end["reason"] for end in ends] == ["doom_loop"]

    async def test_does_not_interfere_with_a_healthy_run(self) -> None:
        hooks = HooksManager()
        detections = collect(hooks, "DoomLoopDetected")
        client = QueuedClient([*search_turns("first", "second", "third"), text_turn("All three found.")])
        result = call_model(client, request_for(search_tool([]), hooks=hooks))
        assert await result.get_text() == "All three found."
        assert detections == []
        assert len(client.requests) == 4

    async def test_is_inert_when_not_configured(self) -> None:
        runs: List[Any] = []
        client = QueuedClient([*search_turns(*["same"] * 4), text_turn("done")])
        request = request_for(search_tool(runs))
        del request["doom_loop"]
        assert await call_model(client, request).get_text() == "done"
        assert len(runs) == 4
        assert sent_outputs(client, 4) == ['{"ok":true}'] * 4


async def test_repeated_empty_calls_are_a_streak() -> None:
    hooks = HooksManager()
    detections = collect(hooks, "DoomLoopDetected")
    client = QueuedClient([*(call_turn("list_tasks") for _ in range(3)), text_turn("The list has not changed.")])
    result = call_model(client, request_for(counted_tool("list_tasks", []), hooks=hooks))
    assert await result.get_text() == "The list has not changed."
    assert ladder_of(detections) == [("observe", 2), ("block", 3)]
    assert "Doom loop suspected" in sent_outputs(client, 3)[-1]


@pytest.mark.filterwarnings("ignore:Failed to parse tool call arguments")
async def test_repeated_invalid_json_stops_instead_of_bouncing_forever() -> None:
    hooks = HooksManager()
    detections = collect(hooks, "DoomLoopDetected")
    client = QueuedClient([call_turn("web_search", '{"query": broken') for _ in range(4)])
    result = call_model(
        client,
        request_for(search_tool([]), doom_loop={"ladder": {"observe": 2, "block": 3, "stop": 3}}, hooks=hooks),
    )
    await result.get_response()
    # Streak 3 crosses both rungs; stop wins.
    assert ladder_of(detections) == [("observe", 2), ("stop", 3)]
    assert len(client.requests) == 3
    verdict = await result.get_doom_loop_verdict()
    assert verdict is not None
    assert (verdict.action, verdict.streak) == ("stop", 3)


class TestDoomText:
    async def test_stops_on_one_degenerate_response(self) -> None:
        hooks = HooksManager()
        detections = collect(hooks, "DoomLoopDetected")
        doom_text = " ".join(["I need to check the file again."] * 40)
        result = call_model(
            QueuedClient([text_turn(doom_text)]),
            {"model": "m", "input": "Summarize.", "doom_loop": True, "hooks": hooks},
        )
        # The tokens were already emitted, so the response is surfaced as is.
        assert await result.get_text() == doom_text
        assert [(d["detector"], d["action"], d["streak"]) for d in detections] == [("text-repetition", "stop", 40)]

    async def test_halts_when_every_turn_repeats_the_same_filler(self) -> None:
        # A different call each turn keeps the tool detector quiet.
        filler = "Hmm, let me look somewhere else."
        client = QueuedClient(
            [turn(say(filler), call_item("web_search", {"query": f"q{index}"})) for index in range(5)]
        )
        result = call_model(
            client,
            request_for(search_tool([]), doom_loop={"ladder": {"observe": 2, "block": 3, "stop": 3}, "text": True}),
        )
        await result.get_response()
        assert len(client.requests) == 3
        verdict = await result.get_doom_loop_verdict()
        assert verdict is not None
        assert (verdict.detector, verdict.action, verdict.streak) == ("text-streak", "stop", 3)


class TestLoopKey:
    async def test_the_same_command_in_a_different_cwd_is_not_a_loop(self) -> None:
        runs: List[Any] = []
        args = [{"command": "ls", "cwd": cwd} for cwd in ("/a", "/b", "/c")]
        bash = counted_tool("bash", runs, loop_key=lambda a: {"command": a["command"].strip(), "cwd": a["cwd"]})
        client = QueuedClient([*(call_turn("bash", a) for a in args), text_turn("Listed.")])
        # block: 2 would refuse ANY consecutive repeat.
        result = call_model(client, request_for(bash, doom_loop={"ladder": {"block": 2}}))
        assert await result.get_text() == "Listed."
        assert runs == args

    async def test_returning_none_exempts_a_polling_tool(self) -> None:
        runs: List[Any] = []
        hooks = HooksManager()
        detections = collect(hooks, "DoomLoopDetected")
        client = QueuedClient(
            [*(call_turn("check_status", {"job_id": "job-1"}) for _ in range(5)), text_turn("Still running.")]
        )
        poll = counted_tool("check_status", runs, loop_key=lambda _args: None)
        assert await call_model(client, request_for(poll, hooks=hooks)).get_text() == "Still running."
        assert detections == []
        assert len(runs) == 5

    async def test_a_raising_loop_key_falls_back_to_the_full_arguments(self) -> None:
        def broken(_args: Any) -> Any:
            raise RuntimeError("loop_key bug")

        hooks = HooksManager()
        detections = collect(hooks, "DoomLoopDetected")
        client = QueuedClient([*(call_turn("flaky", {"value": "same"}) for _ in range(3)), text_turn("done")])
        result = call_model(client, request_for(counted_tool("flaky", [], loop_key=broken), hooks=hooks))
        with pytest.warns(UserWarning, match=r"loop_key threw \(loop_key bug\); falling back to full arguments"):
            assert await result.get_text() == "done"
        assert ladder_of(detections) == [("observe", 2), ("block", 3)]

    async def test_is_invoked_exactly_once_per_call(self) -> None:
        seen: List[str] = []

        def counted_key(args: Dict[str, Any]) -> str:
            seen.append(args["query"])
            return normalized_query(args)

        client = QueuedClient([*search_turns("first", "second"), text_turn("Done.")])
        await call_model(client, request_for(counted_tool("web_search", [], loop_key=counted_key))).get_text()
        assert seen == ["first", "second"]

    async def test_is_never_invoked_for_a_manual_call(self) -> None:
        seen: List[str] = []

        def key_for(name: str) -> Any:
            def key(args: Dict[str, Any]) -> str:
                seen.append(name)
                return args["query"]

            return key

        manual = tool(name="ask_human", input_schema=dict, execute=False, loop_key=key_for("ask_human"))
        executable = counted_tool("web_search", [], loop_key=key_for("web_search"))
        # Mixed on purpose: an all-manual round never declares a doom-loop round.
        client = QueuedClient(
            [turn(call_item("web_search", {"query": "go"}), call_item("ask_human", {"query": "what now?"}))]
        )
        await call_model(client, request_for(executable, manual)).get_text()
        assert seen == ["web_search"]


class TestHookOverride:
    async def test_a_block_can_be_de_escalated_to_observe(self) -> None:
        runs: List[Any] = []
        client = QueuedClient([*(call_turn("noisy") for _ in range(3)), text_turn("done")])
        result = call_model(client, request_for(counted_tool("noisy", runs), hooks=override("observe")))
        assert await result.get_text() == "done"
        assert len(runs) == 3

    async def test_an_observe_can_be_escalated_to_stop(self) -> None:
        runs: List[Any] = []
        client = QueuedClient(search_turns("x", "x", "x"))
        result = call_model(client, request_for(search_tool(runs), hooks=override("stop")))
        await result.get_response()
        assert len(client.requests) == 2
        assert len(runs) == 1
        verdict = await result.get_doom_loop_verdict()
        assert verdict is not None
        assert verdict.streak == 2


class TestStatePersistence:
    async def test_keeps_counting_across_a_resume(self) -> None:
        state = MemoryStateAccessor()
        client = QueuedClient(
            [
                *search_turns("persistent", "persistent"),
                text_turn("pausing here"),
                *search_turns("persistent"),
                text_turn("recovered"),
            ]
        )
        await call_model(client, request_for(search_tool([]), state=state)).get_text()
        assert state.stored is not None and state.stored.doom_loop is not None
        assert state.stored.doom_loop["tools"]["web_search"]["streak"] == 2

        hooks = HooksManager()
        detections = collect(hooks, "DoomLoopDetected")
        await call_model(client, request_for(search_tool([]), state=state, hooks=hooks)).get_text()
        assert ladder_of(detections) == [("block", 3)]

    async def test_round_trips_through_serialization(self) -> None:
        state = MemoryStateAccessor()
        client = QueuedClient([*search_turns("x", "x"), text_turn("done")])
        await call_model(client, request_for(search_tool([]), state=state)).get_text()
        assert state.stored is not None and state.stored.doom_loop is not None
        assert json.loads(json.dumps(state.stored.doom_loop)) == state.stored.doom_loop
        revived = deserialize_conversation_state(serialize_conversation_state(state.stored))
        assert revived.doom_loop == state.stored.doom_loop
