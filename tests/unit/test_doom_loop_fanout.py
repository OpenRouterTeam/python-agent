"""Same-tool fan-out streaks. Ports `packages/agent/tests/unit/doom-loop-fanout.test.ts`.

A round's identity for one tool is the *set* of fingerprints it was called with, declared
before any of its calls is scored. Scoring the set as it accumulated made a superset round
transiently equal the previous one, blocking real progress order-dependently.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Sequence

import pytest

from openrouter_agent.doom_loop import DoomLoopCallRecord, DoomLoopMonitor, resolve_doom_loop_option

# Stand-in for upstream's `1n`: an int past the binary64 range (see test_doom_loop.py).
UNHASHABLE = {"size": 10**400}
FALLBACK = {"size": "fallback-identity"}

STEER_AT_2 = {"ladder": {"steer": 2}}

pytestmark = [
    # `steer: 2` deliberately shadows the default observe rung, as upstream does.
    pytest.mark.filterwarnings("ignore:.*can never fire"),
    pytest.mark.filterwarnings("ignore:.*could not fingerprint a"),
]


def make_monitor(option: Any = True, state: Any = None) -> DoomLoopMonitor:
    config = resolve_doom_loop_option(option)
    assert config is not None
    return DoomLoopMonitor(config, state)


def action_of(record: DoomLoopCallRecord) -> str:
    return record.verdict.action if record.verdict else "none"


async def declare(monitor: DoomLoopMonitor, round_number: int, materials: Sequence[Any], tool: str = "read") -> None:
    await monitor.declare_round(round_number, [{"tool_name": tool, "key_material": m} for m in materials])


async def play_round(
    monitor: DoomLoopMonitor, round_number: int, paths: Sequence[str], tool: str = "read"
) -> List[DoomLoopCallRecord]:
    """Declare the round then record each call, as the engine does per execution batch."""
    await declare(monitor, round_number, [{"path": path} for path in paths], tool)
    return [await monitor.record_tool_call(tool, {"path": path}, round_number) for path in paths]


async def play_rounds(*fanouts: str) -> List[List[str]]:
    """Each fan-out is a string of single-character paths."""
    monitor = make_monitor()
    return [[action_of(r) for r in await play_round(monitor, i, list(paths))] for i, paths in enumerate(fanouts)]


async def test_accumulates_across_rounds_that_repeat_a_fan_out() -> None:
    assert await play_rounds("abc", "abc", "abc") == [["none"] * 3, ["observe"] * 3, ["block"] * 3]


async def test_is_order_insensitive_within_the_round() -> None:
    assert await play_rounds("abc", "cab", "bca") == [["none"] * 3, ["observe"] * 3, ["block"] * 3]


async def test_scores_each_call_individually_when_membership_changes() -> None:
    actions = await play_rounds("ab", "ab", "az", "az")
    assert actions[1:] == [["observe", "observe"], ["block", "none"], ["block", "observe"]]


async def test_flags_the_calls_of_a_partial_repeat() -> None:
    assert (await play_rounds("abc", "ab"))[1] == ["observe", "observe"]


async def test_flags_repeated_members_of_a_superset_round_never_the_new_one() -> None:
    assert (await play_rounds("ab", "ab", "abc"))[1:] == [["observe", "observe"], ["block", "block", "none"]]


async def test_scores_a_superset_round_the_same_in_any_order() -> None:
    assert (await play_rounds("ab", "ab", "abc"))[2] == ["block", "block", "none"]
    assert (await play_rounds("ab", "ab", "cab"))[2] == ["none", "block", "block"]


async def test_scores_an_expanding_fan_out_per_call() -> None:
    assert await play_rounds("a", "ab", "abc", "abcd") == [
        ["none"],
        ["observe", "none"],
        ["block", "observe", "none"],
        ["block", "block", "observe", "none"],
    ]


async def test_leaves_single_call_rounds_behaving_as_before() -> None:
    assert await play_rounds("a", "a", "a", "a") == [["none"], ["observe"], ["block"], ["block"]]


async def test_counts_identical_duplicates_within_one_round_once() -> None:
    monitor = make_monitor()
    first = await monitor.record_tool_call("read", {"path": "a"}, 0)
    second = await monitor.record_tool_call("read", {"path": "a"}, 0)
    assert first.duplicate_in_round is False
    assert second.duplicate_in_round is True
    assert first.streak == second.streak == 1


async def test_keeps_a_resumed_single_call_streak_incrementing() -> None:
    monitor = make_monitor()
    for round_number in (0, 1):
        await monitor.record_tool_call("read", {"path": "a"}, round_number)
    resumed = make_monitor(state=monitor.get_state())
    assert (await resumed.record_tool_call("read", {"path": "a"}, 0)).streak == 3


async def test_falls_back_to_per_call_scoring_when_never_declared() -> None:
    monitor = make_monitor()
    await monitor.record_tool_call("server:web_search", {"q": "x"}, 0)
    repeated = await monitor.record_tool_call("server:web_search", {"q": "x"}, 1)
    fresh = await monitor.record_tool_call("server:web_search", {"q": "y"}, 1)
    assert repeated.streak == 2
    assert fresh.streak == 1
    assert fresh.verdict is None


@pytest.mark.parametrize(
    ("rounds", "expected"),
    [
        (["ab", "ab"], [["1:none", "1:none"], ["2:observe", "2:observe"]]),
        (["ab", "ba"], [["1:none", "1:none"], ["2:observe", "2:observe"]]),
        (["ba", "bc", "bd"], [["1:none", "1:none"], ["2:observe", "1:none"], ["3:block", "1:none"]]),
    ],
)
async def test_scores_an_undeclared_multi_call_round_per_call(rounds: List[str], expected: List[List[str]]) -> None:
    monitor = make_monitor()
    out: List[List[str]] = []
    for round_number, paths in enumerate(rounds):
        records = [await monitor.record_tool_call("read", {"path": path}, round_number) for path in paths]
        out.append([f"{record.streak}:{action_of(record)}" for record in records])
    assert out == expected


async def test_a_call_outside_the_declared_set_does_not_inherit_the_round_streak() -> None:
    monitor = make_monitor()
    hashable = {"path": "a"}
    for round_number in (0, 1):
        await declare(monitor, round_number, [hashable, UNHASHABLE])
        await monitor.record_tool_call("read", hashable, round_number)
    await declare(monitor, 2, [hashable, UNHASHABLE])
    member = await monitor.record_tool_call("read", hashable, 2)
    dropped = await monitor.record_tool_call("read", FALLBACK, 2)
    assert member.streak == 3
    assert dropped.streak == 1
    assert dropped.verdict is None


async def test_declaring_an_unhashable_call_warns_with_the_tool_name() -> None:
    with pytest.warns(UserWarning, match='could not fingerprint a "read" call while declaring round 7'):
        await declare(make_monitor(), 7, [UNHASHABLE])


async def test_accumulates_per_call_evidence_for_an_unhashable_call() -> None:
    monitor = make_monitor()
    member_streaks: List[int] = []
    dropped_streaks: List[int] = []
    for round_number in range(3):
        await declare(monitor, round_number, [{"path": "a"}, UNHASHABLE])
        member_streaks.append((await monitor.record_tool_call("read", {"path": "a"}, round_number)).streak)
        dropped_streaks.append((await monitor.record_tool_call("read", FALLBACK, round_number)).streak)
    assert member_streaks == [1, 2, 3]
    assert dropped_streaks == [1, 2, 3]


@pytest.mark.parametrize("dropped_first", [False, True])
async def test_keeps_accumulating_when_an_unhashable_call_rides_along(dropped_first: bool) -> None:
    monitor = make_monitor()
    streaks: List[int] = []
    for round_number in range(4):
        await declare(monitor, round_number, [{"path": "a"}, UNHASHABLE])
        if dropped_first:
            await monitor.record_tool_call("read", FALLBACK, round_number)
        streaks.append((await monitor.record_tool_call("read", {"path": "a"}, round_number)).streak)
        if not dropped_first:
            await monitor.record_tool_call("read", FALLBACK, round_number)
    assert streaks == [1, 2, 3, 4]


async def test_persists_the_streak_against_the_member_that_earned_it() -> None:
    monitor = make_monitor()
    for round_number in (0, 1):
        await declare(monitor, round_number, [{"path": "a"}, UNHASHABLE])
        await monitor.record_tool_call("read", {"path": "a"}, round_number)
        # Recorded LAST, so it used to become the persisted identity.
        await monitor.record_tool_call("read", FALLBACK, round_number)

    # The non-member continues its OWN earned per-call count...
    own_repeat = await make_monitor(state=monitor.get_state()).record_tool_call("read", FALLBACK, 0)
    assert own_repeat.streak == 3
    # ...a call never recorded before the save inherits nothing...
    fresh = await make_monitor(state=monitor.get_state()).record_tool_call("read", {"size": "never-seen-before"}, 0)
    assert fresh.streak == 1
    assert fresh.verdict is None
    # ...and the real repeat keeps the evidence it earned.
    (real_repeat,) = await play_round(make_monitor(state=monitor.get_state()), 0, ["a"])
    assert real_repeat.streak == 3


async def test_keeps_counting_when_a_never_recorded_member_disappears() -> None:
    monitor = make_monitor()
    streaks: List[int] = []
    for round_number in range(4):
        phantom = [{"path": "phantom"}] if round_number < 2 else []
        await declare(monitor, round_number, [{"path": "a"}, *phantom])
        streaks.append((await monitor.record_tool_call("read", {"path": "a"}, round_number)).streak)
    assert streaks == [1, 2, 3, 4]


def messages_of(records: Sequence[DoomLoopCallRecord]) -> List[str]:
    return [record.verdict.message for record in records if record.verdict]


async def test_gives_every_call_of_a_repeating_round_the_same_message() -> None:
    monitor = make_monitor(STEER_AT_2)
    await play_round(monitor, 0, ["a", "b", "c"])
    messages = messages_of(await play_round(monitor, 1, ["a", "b", "c"]))
    assert len(messages) == 3
    assert len(set(messages)) == 1
    assert "3 parallel calls" in messages[0]


async def test_summarizes_rounds_wider_than_three_calls() -> None:
    monitor = make_monitor()
    await play_round(monitor, 0, list("abcde"))
    messages = messages_of(await play_round(monitor, 1, list("abcde")))
    members = sorted([(await monitor.record_tool_call("read", {"path": p}, 1)).fingerprint for p in "abcde"])
    assert f"(round identity {'+'.join(m[:8] for m in members[:3])}+2 more…)" in messages[0]


async def test_continues_a_resumed_fan_out_streak() -> None:
    monitor = make_monitor()
    for round_number in (0, 1):
        await play_round(monitor, round_number, ["a", "b"])
    resumed = make_monitor(state=json.loads(json.dumps(monitor.get_state())))
    records = await play_round(resumed, 0, ["a", "b"])
    assert [(record.streak, action_of(record)) for record in records] == [(3, "block"), (3, "block")]
    # Proves the round SET matched, not just the per-call counts.
    assert "same set of 2 parallel calls" in messages_of(records)[0]


async def test_keeps_counting_when_a_paused_hitl_member_drops() -> None:
    monitor = make_monitor()
    work: List[str] = []
    for round_number, members in enumerate((["work", "gated"], ["work"], ["work"])):
        record = (await play_round(monitor, round_number, members, "deploy"))[0]
        work.append(f"{record.streak}:{action_of(record)}")
    assert work == ["1:none", "2:observe", "3:block"]


async def test_collapses_staggered_per_call_counts_to_a_single_message() -> None:
    monitor = make_monitor(STEER_AT_2)
    records: List[DoomLoopCallRecord] = []
    for round_number, paths in enumerate(("a", "ab", "abc", "abcd")):
        records = await play_round(monitor, round_number, list(paths))
    assert [record.verdict.streak for record in records if record.verdict] == [4, 3, 2]
    messages = messages_of(records)
    assert len(messages) == 3
    assert len(set(messages)) == 1


async def test_bounds_a_mixed_evidence_round_to_one_message_per_fact() -> None:
    monitor = make_monitor(STEER_AT_2)
    records: List[DoomLoopCallRecord] = []
    for round_number, paths in enumerate(("a", "ab", "ab")):
        records = await play_round(monitor, round_number, list(paths))
    messages = messages_of(records)
    assert len(messages) == 2
    assert len(set(messages)) == 2
    assert 'this exact "read" call has been repeated' in messages[0]
    assert "same set of 2 parallel calls" in messages[1]


async def test_collapses_per_call_messages_across_a_wide_round() -> None:
    monitor = make_monitor(STEER_AT_2)
    wide = [f"f{index}" for index in range(20)]
    await play_round(monitor, 0, wide)
    await play_round(monitor, 1, wide)
    messages = messages_of(await play_round(monitor, 2, [*wide, "new"]))
    assert len(messages) == 20
    assert len(set(messages)) == 1


async def test_persists_per_call_evidence_when_the_round_has_shrunk() -> None:
    monitor = make_monitor()
    await play_round(monitor, 0, ["work", "gated"], "deploy")
    (before_save,) = await play_round(monitor, 1, ["work"], "deploy")
    assert before_save.streak == 2

    resumed = make_monitor(state=json.loads(json.dumps(monitor.get_state())))
    (after_resume,) = await play_round(resumed, 0, ["work"], "deploy")
    assert after_resume.streak == 3
    assert action_of(after_resume) == "block"


async def test_scores_a_resumed_single_call_on_its_own_evidence() -> None:
    monitor = make_monitor()
    paths = ["a", "b", "c"]
    for round_number in (0, 1):
        await play_round(monitor, round_number, paths)

    saved: Dict[str, Any] = dict(monitor.get_state()["tools"]["read"])
    assert saved["streak"] == 2
    assert len(saved["round_fingerprints"]) == 3
    # Steady state: every count equals the round streak, so the counts are omitted and
    # restore() rebuilds them for the whole set, which the resumes below pin.
    assert "call_streaks" not in saved

    for path in paths:
        (solo,) = await play_round(make_monitor(state=monitor.get_state()), 0, [path])
        assert solo.streak == 3
        assert action_of(solo) == "block"

    (fresh,) = await play_round(make_monitor(state=monitor.get_state()), 0, ["never-before"])
    assert fresh.streak == 1
    assert fresh.verdict is None


async def test_renders_one_verdict_text_per_undeclared_multi_call_round() -> None:
    monitor = make_monitor()
    distinct: List[int] = []
    for round_number in range(1, 5):
        records = [
            await monitor.record_tool_call("sh", {"cmd": cmd}, round_number, allow_block=False) for cmd in ("a", "b")
        ]
        distinct.append(len(set(messages_of(records))))
    # Stricter than upstream's `<= 1`: silent first round, then exactly one text.
    assert distinct == [0, 1, 1, 1]


async def test_keeps_the_fingerprint_text_for_a_genuine_single_call_round() -> None:
    monitor = make_monitor()
    records: List[DoomLoopCallRecord] = []
    for round_number in (1, 2, 3):
        records = await play_round(monitor, round_number, ["same"])
    (message,) = messages_of(records)
    assert f"identical arguments (fingerprint {records[0].fingerprint[:16]}…)" in message
