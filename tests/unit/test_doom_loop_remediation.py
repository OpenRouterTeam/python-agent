"""Doom-loop remediation through `call_model`.

Ports `packages/agent/tests/unit/doom-loop-remediation.test.ts`. The B/D/H/API labels are
upstream's finding ids.
"""

from __future__ import annotations

import dataclasses
import json
import warnings
from typing import Any, Dict, List, Optional

import pytest

from openrouter_agent import HooksManager, call_model, tool
from openrouter_agent.doom_loop import DoomLoopVerdict
from openrouter_agent.tool_types import ConversationState
from tests._doom_loop import (
    DOOM_TEXT,
    assert_well_formed,
    call_item,
    call_turn,
    collect,
    counted_tool,
    ladder_of,
    say,
    search_turns,
    text_turn,
    turn,
    user_messages,
)
from tests._fixtures import MemoryStateAccessor, QueuedClient

# Several cases shadow a weaker rung on purpose, as upstream does.
pytestmark = pytest.mark.filterwarnings("ignore:.*can never fire")


def search_tool(runs: Optional[List[Any]] = None) -> Any:
    return counted_tool(
        "web_search", runs if runs is not None else [], loop_key=lambda args: args["query"].strip().lower()
    )


def stored(accessor: MemoryStateAccessor) -> ConversationState:
    assert accessor.stored is not None
    return accessor.stored


def doom_state(accessor: MemoryStateAccessor) -> Dict[str, Any]:
    state = stored(accessor).doom_loop
    assert state is not None
    return state


def brief(verdict: Optional[DoomLoopVerdict]) -> Any:
    return verdict and (verdict.detector, verdict.action, verdict.streak, verdict.tool_name)


class TestParallelDuplicates:
    """B3: identical calls in one round are one piece of evidence."""

    async def test_a_six_wide_identical_fan_out_executes_fully_with_no_detections(self) -> None:
        runs: List[Any] = []
        hooks = HooksManager()
        detections = collect(hooks, "DoomLoopDetected")
        client = QueuedClient(
            [turn(*(call_item("web_search", {"query": "same"}) for _ in range(6))), text_turn("All six ran.")]
        )
        text = await call_model(
            client,
            {
                "model": "m",
                "input": "Fan out.",
                "tools": [counted_tool("web_search", runs)],
                "doom_loop": True,
                "hooks": hooks,
            },
        ).get_text()
        assert text == "All six ran."
        assert len(runs) == 6
        assert detections == []

    async def test_duplicates_of_a_blocked_call_share_the_block_decision(self) -> None:
        runs: List[Any] = []
        hooks = HooksManager()
        detections = collect(hooks, "DoomLoopDetected")
        client = QueuedClient(
            [
                call_turn("noisy"),
                call_turn("noisy"),
                turn(*(call_item("noisy") for _ in range(3))),
                text_turn("done"),
            ]
        )
        text = await call_model(
            client,
            {"model": "m", "input": "go", "tools": [counted_tool("noisy", runs)], "doom_loop": True, "hooks": hooks},
        ).get_text()
        assert text == "done"
        # Rounds 1 and 2 ran one call each; all three of round 3 were blocked by ONE verdict.
        assert len(runs) == 2
        assert ladder_of(detections) == [("observe", 2), ("block", 3)]


class TestTextStops:
    """B1/D7: text-verdict stops seal the state and report `doom_loop`."""

    async def test_a_stop_on_a_response_with_tool_calls_leaves_no_dangling_call(self) -> None:
        state = MemoryStateAccessor()
        hooks = HooksManager()
        ends = collect(hooks, "SessionEnd")
        runs: List[Any] = []
        client = QueuedClient([turn(say(DOOM_TEXT), call_item("web_search", {"query": "never runs"}))])
        await call_model(
            client,
            {
                "model": "m",
                "input": "go",
                "tools": [search_tool(runs)],
                "doom_loop": True,
                "state": state,
                "hooks": hooks,
            },
        ).get_response()
        assert len(client.requests) == 1
        assert runs == []
        assert [end["reason"] for end in ends] == ["doom_loop"]
        messages = stored(state).messages
        assert_well_formed(messages)
        (output,) = [m["output"] for m in messages if m.get("type") == "function_call_output"]
        assert "halted by doom-loop detection" in output

    async def test_a_conversation_resumed_after_a_sealed_stop_sends_well_formed_input(self) -> None:
        state = MemoryStateAccessor()
        client = QueuedClient(
            [turn(say(DOOM_TEXT), call_item("web_search", {"query": "never runs"})), text_turn("resumed fine")]
        )
        request: Dict[str, Any] = {"model": "m", "tools": [search_tool()], "doom_loop": True, "state": state}
        await call_model(client, {**request, "input": "go"}).get_response()
        assert await call_model(client, {**request, "input": "continue please"}).get_text() == "resumed fine"
        assert len(client.requests) == 2
        assert_well_formed(client.requests[1]["input"])

    async def test_a_no_tools_stop_reports_session_end_doom_loop(self) -> None:
        hooks = HooksManager()
        ends = collect(hooks, "SessionEnd")
        result = call_model(
            QueuedClient([text_turn(DOOM_TEXT)]),
            {"model": "m", "input": "Summarize.", "doom_loop": True, "hooks": hooks},
        )
        assert await result.get_text() == DOOM_TEXT
        assert [end["reason"] for end in ends] == ["doom_loop"]
        assert brief(await result.get_doom_loop_verdict()) == ("text-repetition", "stop", 20, None)


async def test_d1_a_doom_stop_while_running_the_halted_turn_skips_the_final_request() -> None:
    # stop_when halts after round 1; the doom stop arms while the halted turn's calls are
    # checked. The third response must never be requested.
    client = QueuedClient([*search_turns("same", "same"), text_turn("should never be fetched")])
    result = call_model(
        client,
        {
            "model": "m",
            "input": "go",
            "tools": [search_tool()],
            "doom_loop": {"ladder": {"observe": 2, "block": 2, "stop": 2}},
            "stop_when": lambda context: len(context["steps"]) >= 1,
            "allow_final_response": True,
        },
    )
    await result.get_response()
    assert len(client.requests) == 2
    assert brief(await result.get_doom_loop_verdict()) == ("tool-fingerprint", "stop", 2, "web_search")


class TestApprovalResume:
    """D2/D3: resume gating, and persisting and clearing the stop verdict."""

    async def test_a_stop_after_approved_calls_makes_no_further_request(self) -> None:
        state = MemoryStateAccessor()
        runs: List[Any] = []
        client = QueuedClient([call_turn("risky", {"target": "same"}), call_turn("risky", {"target": "same"})])
        request: Dict[str, Any] = {
            "model": "m",
            "tools": [counted_tool("risky", runs, require_approval=True)],
            "doom_loop": {"ladder": {"observe": 1, "block": False, "stop": 2}},
            "tool_choice": "required",
            "state": state,
        }
        await call_model(client, {**request, "input": "do the risky thing"}).get_response()
        assert stored(state).status == "awaiting_approval"
        (pending,) = stored(state).pending_tool_calls or []
        assert len(client.requests) == 1
        assert runs == []

        resumed = call_model(client, {**request, "approve_tool_calls": [pending.id]})
        await resumed.get_response()

        # The repeated call crosses the stop rung before a second approval pause can begin.
        assert brief(await resumed.get_doom_loop_verdict()) == ("tool-fingerprint", "stop", 2, "risky")
        assert len(client.requests) == 2
        assert len(runs) == 1
        assert stored(state).pending_tool_calls is None
        persisted = doom_state(state)["stop_verdict"]
        assert (persisted["action"], persisted["streak"]) == ("stop", 2)
        # Terminal exit: a later fresh run may force its first call again.
        assert stored(state).consumed_forced_tool_choice_key is None

    async def test_a_fresh_turn_clears_the_stop_verdict_but_keeps_streaks(self) -> None:
        state = MemoryStateAccessor()
        client = QueuedClient([*search_turns("x"), text_turn("paused here"), text_turn("recovered")])
        request: Dict[str, Any] = {"model": "m", "tools": [search_tool()], "doom_loop": True, "state": state}
        await call_model(client, {**request, "input": "go"}).get_text()
        condemned = {
            "detector": "tool-fingerprint",
            "action": "stop",
            "streak": 6,
            "fingerprint": "f" * 64,
            "tool_name": "web_search",
            "message": "condemned",
        }
        state.stored = dataclasses.replace(stored(state), doom_loop={**doom_state(state), "stop_verdict": condemned})

        result = call_model(client, {**request, "input": "try something new"})
        assert await result.get_text() == "recovered"
        assert await result.get_doom_loop_verdict() is None
        assert "stop_verdict" not in doom_state(state)
        assert doom_state(state)["tools"]["web_search"]["streak"] == 1


class TestSteer:
    """D4."""

    ladder: Dict[str, Any] = {"observe": 2, "steer": 2, "block": False, "stop": 6}

    async def test_injects_guidance_before_the_next_request(self) -> None:
        client = QueuedClient([*search_turns("same", "same"), text_turn("adjusted course")])
        text = await call_model(
            client,
            {"model": "m", "input": "go", "tools": [search_tool()], "doom_loop": {"ladder": self.ladder}},
        ).get_text()
        assert text == "adjusted course"
        assert [len(user_messages(client, index, "Doom loop suspected")) for index in range(3)] == [0, 0, 1]

    async def test_guidance_queued_at_a_hitl_pause_persists_and_is_delivered_on_resume(self) -> None:
        state = MemoryStateAccessor()
        ask = tool(name="ask_human", input_schema=dict, output_schema=dict, on_tool_called=lambda _params, _ctx: None)
        question = call_item("ask_human", {"question": "help?"})
        client = QueuedClient(
            [
                call_turn("lookup", {"key": "same"}),
                turn(call_item("lookup", {"key": "same"}), question),
                call_turn("lookup", {"key": "other"}),
                text_turn("done"),
            ]
        )
        request: Dict[str, Any] = {
            "model": "m",
            "tools": [counted_tool("lookup", []), ask],
            "doom_loop": {"ladder": self.ladder},
            "state": state,
        }
        await call_model(client, {**request, "input": "go"}).get_response()
        assert stored(state).status == "awaiting_hitl"
        # Not injected mid-pause (invalid history): it rides the saved state.
        (guidance,) = doom_state(state)["pending_steer"]
        assert "Doom loop suspected" in guidance
        assert not any(m.get("role") == "user" and m["content"] == guidance for m in stored(state).messages)

        # Upstream's title promises delivery on resume but its body stops at the pause.
        answer = {"type": "function_call_output", "callId": question["callId"], "output": '{"answer":"x"}'}
        assert await call_model(client, {**request, "input": [answer]}).get_text() == "done"
        assert user_messages(client, 3, "Doom loop suspected") == [guidance]
        assert "pending_steer" not in doom_state(state)


def bash_key(args: Dict[str, Any]) -> Dict[str, Any]:
    # `verbose` is deliberately not part of the identity.
    return {"command": args["command"], "cwd": args["cwd"]}


class TestLoopKeyForms:
    """API1/D5."""

    async def run(self, tool_def: Any, args: List[Any], doom_loop: Any = True) -> List[Dict[str, Any]]:
        hooks = HooksManager()
        detections = collect(hooks, "DoomLoopDetected")
        name = tool_def["function"]["name"]
        client = QueuedClient([*(call_turn(name, a) for a in args), text_turn("done")])
        result = call_model(
            client, {"model": "m", "input": "go", "tools": [tool_def], "doom_loop": doom_loop, "hooks": hooks}
        )
        assert await result.get_text() == "done"
        return detections

    async def test_the_same_command_in_a_different_cwd_is_not_a_loop(self) -> None:
        runs: List[Any] = []
        args = [{"command": "ls", "cwd": "/a"}, {"command": "ls", "cwd": "/b"}]
        bash = counted_tool("bash", runs, loop_key=bash_key)
        assert await self.run(bash, args, {"ladder": {"block": 2}}) == []
        assert runs == args

    async def test_variation_in_an_excluded_field_does_not_hide_a_loop(self) -> None:
        args = [{"command": "ls", "cwd": "/a", "verbose": verbose} for verbose in (False, True)]
        detections = await self.run(counted_tool("bash", [], loop_key=bash_key), args)
        assert ladder_of(detections) == [("observe", 2)]

    async def test_false_statically_exempts_a_tool(self) -> None:
        runs: List[Any] = []
        assert await self.run(counted_tool("check_status", runs, loop_key=False), [{"job_id": "job-1"}] * 5) == []
        assert len(runs) == 5

    async def test_d5_a_function_without_a_return_exempts_the_call(self) -> None:
        # Deliberate divergence: upstream warns `returned undefined` and falls back to the
        # full arguments. Python has only None, which both mean "exempt"
        # (doom_loop.resolve_loop_key_material). The shared invariant is that such calls
        # never collide onto one constant identity.
        def forgot_to_return(args: Dict[str, Any]) -> None:
            args["value"]

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            distinct = await self.run(
                counted_tool("buggy", [], loop_key=forgot_to_return), [{"value": v} for v in "abc"]
            )
            identical = await self.run(counted_tool("buggy", [], loop_key=forgot_to_return), [{"value": "a"}] * 3)
        assert distinct == []
        assert identical == []

    async def test_h1_documented_miss_a_fresh_nonce_evades_the_default_identity(self) -> None:
        args = [{"key": "same", "request_id": f"r{index}"} for index in range(6)]
        assert await self.run(counted_tool("lookup", []), args) == []

    async def test_h1_a_loop_key_over_the_meaningful_fields_catches_the_nonce_loop(self) -> None:
        args = [{"key": "same", "request_id": f"r{index}"} for index in range(3)]
        detections = await self.run(counted_tool("lookup", [], loop_key=lambda a: {"key": a["key"]}), args)
        assert ladder_of(detections) == [("observe", 2), ("block", 3)]


def server_search(query: str, index: int, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {
        **(extra or {}),
        "type": "web_search_call",
        "id": f"ws_{index}",
        "status": "completed",
        "action": {"type": "search", "query": query},
    }


class TestServerTools:
    """H2: server-tool repetition, checked after each response lands."""

    async def run(self, items: List[Dict[str, Any]], doom_loop: Any = True) -> Any:
        """Each turn has one server call plus a distinct client call that keeps the loop going."""
        hooks = HooksManager()
        detections = collect(hooks, "DoomLoopDetected")
        turns = [turn(item, call_item("note", {"n": n})) for n, item in enumerate(items)]
        client = QueuedClient([*turns, text_turn("done")])
        result = call_model(
            client,
            {
                "model": "m",
                "input": "search",
                "tools": [counted_tool("note", [])],
                "doom_loop": doom_loop,
                "hooks": hooks,
            },
        )
        await result.get_response()
        return result, client, detections

    async def test_repeated_identical_calls_build_a_streak_and_stop_the_run(self) -> None:
        # `block` is meaningless for a server tool that already ran.
        result, client, detections = await self.run(
            [server_search("same query", n) for n in range(3)], {"ladder": {"observe": 2, "block": 3, "stop": 3}}
        )
        assert len(client.requests) == 3
        assert [(d["detector"], d["action"], d["streak"]) for d in detections] == [
            ("server-tool-fingerprint", "observe", 2),
            ("server-tool-fingerprint", "stop", 3),
        ]
        assert brief(await result.get_doom_loop_verdict()) == (
            "server-tool-fingerprint",
            "stop",
            3,
            "server:web_search_call",
        )

    async def test_distinct_queries_do_not_build_a_streak(self) -> None:
        result, _, detections = await self.run([server_search("first", 0), server_search("second", 1)])
        assert await result.get_text() == "done"
        assert detections == []

    async def test_a_dunder_proto_field_participates_in_the_fingerprint(self) -> None:
        items = [server_search("same query", n, json.loads(f'{{"__proto__":"{m}"}}')) for n, m in enumerate("abc")]
        result, _, detections = await self.run(items)
        assert await result.get_text() == "done"
        assert detections == []


class TestConfigLifecycle:
    async def test_on_then_off_leaves_the_saved_streaks_inert(self) -> None:
        state = MemoryStateAccessor()
        runs: List[Any] = []
        client = QueuedClient(
            [*search_turns("x", "x"), text_turn("run 1 done"), *search_turns("x", "x"), text_turn("run 2 done")]
        )
        request: Dict[str, Any] = {"model": "m", "tools": [search_tool(runs)], "state": state}
        await call_model(client, {**request, "input": "go", "doom_loop": True}).get_text()
        assert doom_state(state)["tools"]["web_search"]["streak"] == 2

        hooks = HooksManager()
        detections = collect(hooks, "DoomLoopDetected")
        assert await call_model(client, {**request, "input": "more", "hooks": hooks}).get_text() == "run 2 done"
        assert detections == []
        assert len(runs) == 4

    async def test_on_then_on_carries_streaks_across_the_resume(self) -> None:
        state = MemoryStateAccessor()
        client = QueuedClient(
            [
                *search_turns("persistent", "persistent"),
                text_turn("pausing"),
                *search_turns("persistent"),
                text_turn("recovered"),
            ]
        )
        request: Dict[str, Any] = {"model": "m", "tools": [search_tool()], "state": state, "doom_loop": True}
        await call_model(client, {**request, "input": "go"}).get_text()
        hooks = HooksManager()
        detections = collect(hooks, "DoomLoopDetected")
        await call_model(client, {**request, "input": "continue", "hooks": hooks}).get_text()
        assert ladder_of(detections) == [("block", 3)]
