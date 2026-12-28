"""Driving `DoomLoopMonitor` directly.

Ports `packages/agent/tests/unit/doom-loop-public-api.test.ts`. Upstream imports from the
package entrypoint ONLY, because a missing re-export is the regression it guards. Switch
this import to `openrouter_agent` once `__init__.py` re-exports these names.
"""

from __future__ import annotations

import json
from typing import Any, List, Optional

from openrouter_agent import (
    DEFAULT_DOOM_LOOP_LADDER,
    DoomLoopCallRecord,
    DoomLoopMonitor,
    resolve_doom_loop_option,
)


async def play_round(monitor: DoomLoopMonitor, round_number: int, paths: List[str]) -> List[DoomLoopCallRecord]:
    await monitor.declare_round(round_number, [{"tool_name": "read", "key_material": {"path": p}} for p in paths])
    return [await monitor.record_tool_call("read", {"path": p}, round_number) for p in paths]


async def test_detects_a_repeating_fan_out_and_honors_the_exported_ladder() -> None:
    monitor = DoomLoopMonitor(resolve_doom_loop_option(True))
    records: List[DoomLoopCallRecord] = []
    for round_number in range(3):
        records = await play_round(monitor, round_number, ["a", "b", "c"])
    verdict = records[-1].verdict
    assert verdict is not None
    assert verdict.streak == DEFAULT_DOOM_LOOP_LADDER.block
    assert verdict.action == "block"


async def test_accepts_a_config_dict_and_honors_a_custom_ladder() -> None:
    monitor = DoomLoopMonitor(resolve_doom_loop_option({"ladder": {"observe": 2, "block": False, "stop": 4}}))
    actions: List[Optional[str]] = []
    for round_number in range(4):
        record = await monitor.record_tool_call("search", {"q": "same"}, round_number)
        actions.append(record.verdict.action if record.verdict else None)
    assert actions == [None, "observe", "observe", "stop"]


async def test_accumulates_a_fan_out_streak_across_per_turn_process_boundaries() -> None:
    wire: Any = None
    per_turn: List[str] = []
    for _ in range(4):
        monitor = DoomLoopMonitor(resolve_doom_loop_option(True), wire)
        last = (await play_round(monitor, 0, ["a", "b", "c"]))[-1]
        per_turn.append(f"{last.streak}:{last.verdict.action if last.verdict else 'none'}")
        wire = json.loads(json.dumps(monitor.get_state()))
    assert per_turn == ["1:none", "2:observe", "3:block", "4:block"]


async def test_restores_a_legacy_blob_with_single_call_semantics() -> None:
    legacy = {"tools": {"read": {"fingerprint": "not-a-real-fingerprint", "streak": 2}}}
    monitor = DoomLoopMonitor(resolve_doom_loop_option(True), legacy)
    assert (await monitor.record_tool_call("read", {"path": "x"}, 0)).streak == 1

    hostile = {"tools": {"read": {"fingerprint": "ab", "streak": 2, "round_fingerprints": [1, {}, None]}}}
    survives = DoomLoopMonitor(resolve_doom_loop_option(True), hostile)
    # The malformed set degrades to the lone fingerprint instead of dropping the entry.
    assert survives.get_state() == {"tools": {"read": {"fingerprint": "ab", "streak": 2}}}
    assert (await survives.record_tool_call("read", {"path": "x"}, 0)).streak == 1


async def test_isolates_the_live_detector_from_snapshot_mutations() -> None:
    monitor = DoomLoopMonitor(resolve_doom_loop_option(True))
    for round_number in (0, 1):
        await play_round(monitor, round_number, ["a", "b"])
    monitor.get_state()["tools"]["read"]["round_fingerprints"].append("INJECTED")

    last = (await play_round(monitor, 2, ["a", "b"]))[-1]
    assert last.streak == 3
    assert last.verdict is not None
    assert last.verdict.action == "block"
    # The round SET still matched; the per-call count alone would also reach 3.
    assert "same set of 2 parallel calls" in last.verdict.message


async def test_round_trips_state_via_plain_json() -> None:
    first = DoomLoopMonitor(resolve_doom_loop_option(True))
    for round_number in (0, 1):
        await first.record_tool_call("search", {"q": "same"}, round_number)
    second = DoomLoopMonitor(resolve_doom_loop_option(True), json.loads(json.dumps(first.get_state())))
    assert (await second.record_tool_call("search", {"q": "same"}, 0)).streak == 3
