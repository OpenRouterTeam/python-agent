"""Doom-loop detection primitives.

Ports `packages/agent/tests/unit/doom-loop.test.ts`, plus the one module-level case of
`doom-loop-integration.test.ts` and Python-specific canonicalization cases.
"""

from __future__ import annotations

import json
import math
import re
import warnings
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

import pytest
from pydantic import BaseModel, Field

from openrouter_agent.doom_loop import (
    DEFAULT_DOOM_LOOP_LADDER,
    MAX_CANONICALIZE_DEPTH,
    DoomLoopCallRecord,
    DoomLoopMonitor,
    DoomLoopVerdict,
    LoopKeyResolution,
    canonicalize_key_material,
    detect_text_repetition,
    fingerprint_key_material,
    fingerprint_tool_call,
    resolve_doom_loop_option,
    resolve_ladder_action,
    resolve_loop_key_material,
)

VECTORS: Dict[str, Any] = json.loads(
    (Path(__file__).parent.parent / "vectors" / "doom-loop-fingerprints.json").read_text(encoding="utf-8")
)

# Upstream rejects a JS bigint. Python has no such type (ints are read as binary64, like
# JSON.parse does), so the unhashable stand-in is an int past the binary64 range.
UNHASHABLE_INT = 10**400


def make_monitor(option: Any = True) -> DoomLoopMonitor:
    config = resolve_doom_loop_option(option)
    assert config is not None
    return DoomLoopMonitor(config)


def summary(verdict: Optional[DoomLoopVerdict]) -> Optional[Tuple[str, str, int]]:
    return None if verdict is None else (verdict.detector, verdict.action, verdict.streak)


class TestCanonicalizeKeyMaterial:
    def test_is_insensitive_to_object_key_order_recursively(self) -> None:
        expected = '{"a":{"c":3,"d":4},"b":2}'
        assert canonicalize_key_material({"b": 2, "a": {"d": 4, "c": 3}}) == expected
        assert canonicalize_key_material({"a": {"c": 3, "d": 4}, "b": 2}) == expected

    def test_distinguishes_array_order(self) -> None:
        assert canonicalize_key_material([1, 2]) != canonicalize_key_material([2, 1])

    def test_keeps_none_entries_and_drops_functions(self) -> None:
        # Upstream drops `undefined` entries. Python has only None, which is JSON null; the
        # values JSON.stringify drops that DO exist here are callables.
        assert canonicalize_key_material({"a": 1, "b": None}) == '{"a":1,"b":null}'
        assert canonicalize_key_material({"a": 1, "b": len}) == canonicalize_key_material({"a": 1})
        assert canonicalize_key_material([len, 1]) == "[null,1]"

    def test_canonicalizes_primitives_per_jcs(self) -> None:
        assert canonicalize_key_material("query") == '"query"'
        assert canonicalize_key_material(42) == "42"
        assert canonicalize_key_material(None) == "null"
        assert canonicalize_key_material(-0.0) == "0"
        assert canonicalize_key_material(1e21) == "1e+21"

    def test_rejects_values_rfc_8785_cannot_represent(self) -> None:
        for value in (math.nan, math.inf, -math.inf, {"id": UNHASHABLE_INT}, Decimal("NaN")):
            with pytest.raises(ValueError, match="non-finite"):
                canonicalize_key_material(value)

    def test_throws_on_circular_key_material(self) -> None:
        circular: Dict[str, Any] = {}
        circular["self"] = circular
        with pytest.raises(ValueError, match="circular"):
            canonicalize_key_material(circular)

    def test_a_shared_but_acyclic_reference_is_not_circular(self) -> None:
        shared = {"x": 1}
        assert canonicalize_key_material([shared, shared]) == '[{"x":1},{"x":1}]'

    def test_throws_on_nesting_past_max_depth(self) -> None:
        deep: Any = "leaf"
        for _ in range(MAX_CANONICALIZE_DEPTH):
            deep = [deep]
        assert canonicalize_key_material(deep) == "[" * 64 + '"leaf"' + "]" * 64
        with pytest.raises(ValueError, match="deeper than"):
            canonicalize_key_material([deep])

    # Expected values are `JSON.stringify` output from Node.
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (1.0, "1"),
            (100, "100"),
            (0.1, "0.1"),
            (-1.5, "-1.5"),
            (1e20, "100000000000000000000"),
            (1e-6, "0.000001"),
            (1e-7, "1e-7"),
            (-1.5e-7, "-1.5e-7"),
            (123.456, "123.456"),
            (5e-324, "5e-324"),
            (1.7976931348623157e308, "1.7976931348623157e+308"),
            (2**53 + 1, "9007199254740992"),
            (2**63, "9223372036854776000"),
            (10**30, "1e+30"),
        ],
    )
    def test_formats_numbers_like_ecmascript(self, value: Any, expected: str) -> None:
        assert canonicalize_key_material(value) == expected

    def test_sorts_keys_by_utf16_code_units(self) -> None:
        # U+1F389 is a D83C DF89 pair, so it sorts BEFORE U+FFFD despite the higher code point.
        assert canonicalize_key_material({"\ufffd": 1, "\U0001f389": 2}) == '{"\U0001f389":2,"\ufffd":1}'

    def test_string_escapes_match_json_stringify(self) -> None:
        assert canonicalize_key_material('\x00\x1f\b\t\n\f\r"\\/\x7f\u2028') == (
            '"\\u0000\\u001f\\b\\t\\n\\f\\r\\"\\\\/\x7f\u2028"'
        )
        assert canonicalize_key_material("\udfffx") == '"\\udfffx"'
        # A pair spelled as two code points is the same JS string as the astral character.
        assert canonicalize_key_material("\ud83c" + "\udf89") == '"\U0001f389"'

    def test_python_only_types(self) -> None:
        class Color(Enum):
            RED = "red"

        @dataclass
        class Point:
            x: int
            y: int

        assert canonicalize_key_material([True, 1, False, 0]) == "[true,1,false,0]"
        assert canonicalize_key_material((1, "a")) == '[1,"a"]'
        assert canonicalize_key_material({"b", "a", "c"}) == '["a","b","c"]'
        assert canonicalize_key_material("café".encode()) == '"café"'
        assert canonicalize_key_material(b"\xff") == '"\\udcff"'
        assert canonicalize_key_material(datetime(2026, 1, 2, tzinfo=timezone.utc)) == '"2026-01-02T00:00:00+00:00"'
        assert canonicalize_key_material(date(2026, 1, 2)) == '"2026-01-02"'
        assert canonicalize_key_material(Decimal("1.50")) == "1.5"
        assert canonicalize_key_material(UUID(int=0)) == '"00000000-0000-0000-0000-000000000000"'
        assert canonicalize_key_material({Color.RED: Color.RED}) == '{"red":"red"}'
        assert canonicalize_key_material(Point(x=1, y=2)) == '{"x":1,"y":2}'
        assert canonicalize_key_material({2: "a", True: "b", None: "c", 1.5: "d"}) == (
            '{"1.5":"d","2":"a","null":"c","true":"b"}'
        )

    def test_dumps_pydantic_models_by_field_name(self) -> None:
        class Inner(BaseModel):
            tags: Tuple[str, ...]

        class Args(BaseModel):
            work_dir: str = Field(alias="workDir")
            inner: Inner

        args = Args.model_validate({"workDir": "/tmp", "inner": {"tags": ["b", "a"]}})
        assert canonicalize_key_material(args) == '{"inner":{"tags":["b","a"]},"work_dir":"/tmp"}'

    def test_rejects_arbitrary_objects_instead_of_collapsing_them(self) -> None:
        with pytest.raises(ValueError, match="Cannot canonicalize object"):
            canonicalize_key_material({"handle": object()})
        with pytest.raises(ValueError, match="object key of type tuple"):
            canonicalize_key_material({(1, 2): 1})


class TestFingerprints:
    async def test_reproduces_every_tool_call_vector(self) -> None:
        assert len(VECTORS["toolCallVectors"]) == 10
        for vector in VECTORS["toolCallVectors"]:
            assert canonicalize_key_material(vector["keyMaterial"]) == vector["jcs"], vector["name"]
            actual = await fingerprint_tool_call(vector["toolName"], vector["keyMaterial"])
            assert actual == vector["fingerprint"], vector["name"]

    async def test_reproduces_every_bare_key_material_vector(self) -> None:
        assert len(VECTORS["keyMaterialVectors"]) == 2
        for vector in VECTORS["keyMaterialVectors"]:
            assert canonicalize_key_material(vector["keyMaterial"]) == vector["jcs"], vector["name"]
            assert await fingerprint_key_material(vector["keyMaterial"]) == vector["fingerprint"], vector["name"]

    async def test_produces_64_char_lowercase_hex(self) -> None:
        assert re.fullmatch(r"[0-9a-f]{64}", await fingerprint_tool_call("t", {}))

    async def test_includes_the_tool_name(self) -> None:
        assert await fingerprint_tool_call("web_search", {"q": "x"}) != await fingerprint_tool_call(
            "fetch_page", {"q": "x"}
        )

    async def test_non_ascii_key_material_hashes_over_utf8_bytes(self) -> None:
        (vector,) = [v for v in VECTORS["toolCallVectors"] if "non-ascii" in v["name"]]
        assert await fingerprint_tool_call(vector["toolName"], vector["keyMaterial"]) == vector["fingerprint"]

    async def test_lone_surrogate_in_tool_name_encodes_as_replacement_character(self) -> None:
        # JS TextEncoder semantics; Python's utf-8 codec would raise.
        assert await fingerprint_tool_call("a\ud800", {}) == await fingerprint_tool_call("a\ufffd", {})


class TestResolveLoopKeyMaterial:
    args: Dict[str, Any] = {"command": "ls", "cwd": "/tmp", "verbose": True}

    def test_absent_declaration_uses_full_arguments(self) -> None:
        assert resolve_loop_key_material(None, self.args) == LoopKeyResolution(kind="key", key_material=self.args)

    def test_false_is_statically_exempt(self) -> None:
        assert resolve_loop_key_material(False, self.args) == LoopKeyResolution(kind="exempt")

    def test_field_list_picks_a_declarative_subset(self) -> None:
        expected = LoopKeyResolution(kind="key", key_material={"command": "ls", "cwd": "/tmp"})
        assert resolve_loop_key_material(["command", "cwd", "not_a_field"], self.args) == expected
        assert resolve_loop_key_material(("command", "cwd"), self.args) == expected

    def test_field_list_reads_model_arguments(self) -> None:
        class Args(BaseModel):
            command: str
            verbose: bool

        resolution = resolve_loop_key_material(["command", "model_dump"], Args(command="ls", verbose=True))
        assert resolution == LoopKeyResolution(kind="key", key_material={"command": "ls"})

    def test_empty_field_list_warns_and_falls_back(self) -> None:
        resolution = resolve_loop_key_material([], self.args)
        assert resolution.kind == "fallback"
        assert resolution.key_material is self.args
        assert "empty field list" in (resolution.warning or "")

    def test_empty_field_list_does_not_collapse_unrelated_calls(self) -> None:
        ls = resolve_loop_key_material([], {"command": "ls"})
        rm = resolve_loop_key_material([], {"command": "rm -rf /"})
        assert ls.key_material != rm.key_material

    def test_field_list_with_every_field_absent_falls_back(self) -> None:
        resolution = resolve_loop_key_material(["nope", "also_nope"], self.args)
        assert resolution.kind == "fallback"
        assert resolution.key_material is self.args
        assert "[nope, also_nope] are all absent from the arguments" in (resolution.warning or "")

    def test_preserves_dunder_proto_as_a_declared_field(self) -> None:
        resolution = resolve_loop_key_material(["__proto__"], json.loads('{"__proto__":"declared"}'))
        assert resolution == LoopKeyResolution(kind="key", key_material={"__proto__": "declared"})

    def test_function_returning_a_value(self) -> None:
        resolution = resolve_loop_key_material(lambda a: str(a["command"]).strip(), self.args)
        assert resolution == LoopKeyResolution(kind="key", key_material="ls")

    def test_function_returning_none_exempts_the_call(self) -> None:
        # Deliberate divergence: upstream exempts on `null` but warns and falls back on
        # `undefined`. Python cannot tell `return None` from a bare `return`.
        assert resolve_loop_key_material(lambda _: None, self.args) == LoopKeyResolution(kind="exempt")

    def test_throwing_function_falls_back_with_warning(self) -> None:
        def broken(_: Any) -> Any:
            raise RuntimeError("loop_key bug")

        resolution = resolve_loop_key_material(broken, self.args)
        assert resolution.kind == "fallback"
        assert resolution.key_material is self.args
        assert "threw (loop_key bug)" in (resolution.warning or "")

    def test_unsupported_shape_falls_back(self) -> None:
        resolution = resolve_loop_key_material("command", self.args)
        assert resolution.kind == "fallback"
        assert "unsupported shape (str)" in (resolution.warning or "")

    def test_can_raise_so_callers_must_guard_it(self) -> None:
        # From doom-loop-integration.test.ts: pins the need for the engine's guards.
        class Hostile(Mapping[str, Any]):
            def __init__(self, fail_on: str) -> None:
                self.fail_on = fail_on

            def __contains__(self, key: object) -> bool:
                if self.fail_on == "has":
                    raise RuntimeError("has boom")
                return True

            def __getitem__(self, key: str) -> Any:
                raise RuntimeError("getter boom")

            def __iter__(self) -> Iterator[str]:
                return iter(["command"])

            def __len__(self) -> int:
                return 1

        with pytest.raises(RuntimeError, match="getter boom"):
            resolve_loop_key_material(["command"], Hostile("get"))
        with pytest.raises(RuntimeError, match="has boom"):
            resolve_loop_key_material(["command"], Hostile("has"))


class TestDetectTextRepetition:
    def test_detects_a_single_repeated_token(self) -> None:
        result = detect_text_repetition(" ".join(["no"] * 12))
        assert result is not None
        assert (result.period_tokens, result.repeats, result.covered_tokens, result.sample) == (1, 12, 12, "no")

    def test_detects_a_repeating_phrase_block(self) -> None:
        phrase = "I am stuck in a loop."
        result = detect_text_repetition(" ".join([phrase] * 6))
        assert result is not None
        assert (result.period_tokens, result.repeats, result.sample) == (6, 6, phrase)

    def test_only_counts_repetition_at_the_tail(self) -> None:
        looping = " ".join(["retry now"] * 6)
        recovered = f"{looping} but then I found the actual answer to your question about databases"
        assert detect_text_repetition(recovered) is None

    def test_stays_quiet_on_ordinary_prose(self) -> None:
        prose = "The quick brown fox jumps over the lazy dog and then runs far away into the woods."
        assert detect_text_repetition(prose) is None

    def test_stays_quiet_below_the_repeat_threshold(self) -> None:
        assert detect_text_repetition("this is very very very good and quite long enough overall") is None

    def test_documented_miss_paraphrased_repetition(self) -> None:
        paraphrased = " ".join(
            [
                "I am unable to find the file.",
                "I cannot locate the file.",
                "I am not able to find that file.",
                "The file cannot be found by me.",
                "Finding the file is not possible.",
                "I could not locate that file.",
            ]
        )
        assert detect_text_repetition(paraphrased) is None

    def test_is_deterministic(self) -> None:
        text = " ".join(["loop detected"] * 8)
        result = detect_text_repetition(text)
        assert result is not None
        assert result == detect_text_repetition(text)

    def test_handles_multi_megabyte_input(self) -> None:
        filler = " ".join(f"w{i}" for i in range(400_000))
        result = detect_text_repetition(f"{filler} {' '.join(['stuck'] * 20)}")
        assert result is not None
        assert (result.period_tokens, result.repeats) == (1, 20)

    def test_honors_custom_thresholds(self) -> None:
        text = "ha ha ha"
        assert detect_text_repetition(text) is None
        result = detect_text_repetition(text, {"min_repeats": 3, "min_covered_tokens": 3})
        assert result is not None
        assert (result.repeats, result.period_tokens) == (3, 1)

    def test_char_budget_counts_utf16_units(self) -> None:
        # One window token = 64 UTF-16 units. Each token is 40 emoji = 80 units, so the
        # 4-token budget (256 units) holds three whole tokens plus a partial one.
        text = " ".join(["\U0001f389" * 40] * 6)
        options = {"max_window_tokens": 4, "min_repeats": 2, "min_covered_tokens": 2}
        result = detect_text_repetition(text, options)
        assert result is not None
        assert result.repeats == 3

    def test_uses_js_whitespace(self) -> None:
        # U+FEFF is whitespace to JS but not Python; U+0085 is the reverse.
        options = {"min_repeats": 4, "min_covered_tokens": 4}
        result = detect_text_repetition("\ufeff".join(["go"] * 4), options)
        assert result is not None
        assert result.repeats == 4
        assert detect_text_repetition("\x85".join(["go"] * 4), options) is None


class TestResolveLadderAction:
    ladder: Dict[str, Any] = {"observe": 2, "steer": False, "block": 3, "stop": 6}

    @pytest.mark.parametrize(("streak", "action"), [(1, None), (2, "observe"), (3, "block"), (5, "block"), (6, "stop")])
    def test_maps_streaks_onto_rungs_strongest_wins(self, streak: int, action: Optional[str]) -> None:
        assert resolve_ladder_action(self.ladder, streak, allow_block=True) == action

    def test_falls_through_block_for_non_blockable_verdicts(self) -> None:
        assert resolve_ladder_action(self.ladder, 3, allow_block=False) == "observe"
        assert resolve_ladder_action(self.ladder, 6, allow_block=False) == "stop"

    def test_respects_disabled_rungs(self) -> None:
        ladder = {"observe": False, "steer": False, "block": False, "stop": 4}
        assert resolve_ladder_action(ladder, 3, allow_block=True) is None


class TestResolveDoomLoopOption:
    def test_returns_none_when_off(self) -> None:
        assert resolve_doom_loop_option(None) is None
        assert resolve_doom_loop_option(False) is None

    def test_true_resolves_to_the_documented_defaults(self) -> None:
        resolved = resolve_doom_loop_option(True)
        assert resolved.ladder == DEFAULT_DOOM_LOOP_LADDER
        ladder = resolved.ladder
        assert (ladder.observe, ladder.steer, ladder.escalate, ladder.block, ladder.stop) == (2, False, False, 3, 6)
        assert resolved.text.enabled is True
        assert resolved.escalation is None

    def test_merges_partial_ladders_and_clamps_invalid_thresholds(self) -> None:
        resolved = resolve_doom_loop_option({"ladder": {"block": 5, "stop": 0}})
        assert resolved.ladder.block == 5
        assert resolved.ladder.stop == DEFAULT_DOOM_LOOP_LADDER.stop
        assert resolved.ladder.observe == DEFAULT_DOOM_LOOP_LADDER.observe

    def test_true_is_not_a_threshold(self) -> None:
        # bool is an int in Python; as in JS it must not read as a threshold of 1.
        assert resolve_doom_loop_option({"ladder": {"stop": True}}).ladder.stop == 6

    def test_advisor_false_is_not_a_recovery_mechanism(self) -> None:
        assert resolve_doom_loop_option({"escalation": {"advisor": False}}).escalation is None

    @pytest.mark.filterwarnings("ignore:.*escalate ladder rung is disabled")
    def test_advisor_false_does_not_resolve_alongside_a_real_mechanism(self) -> None:
        escalation = resolve_doom_loop_option({"escalation": {"model": "stronger-model", "advisor": False}}).escalation
        assert escalation is not None
        assert escalation.model == "stronger-model"
        assert escalation.advisor is None

    @pytest.mark.filterwarnings("ignore:.*escalate ladder rung is disabled")
    def test_advisor_true_is_a_recovery_mechanism(self) -> None:
        escalation = resolve_doom_loop_option({"escalation": {"advisor": True}}).escalation
        assert escalation is not None
        assert escalation.advisor is True

    def test_text_false_disables_text_detection(self) -> None:
        assert resolve_doom_loop_option({"text": False}).text.enabled is False

    def test_text_options_merge_over_defaults(self) -> None:
        text = resolve_doom_loop_option({"text": {"min_repeats": 9}}).text
        assert (text.enabled, text.min_repeats, text.max_period_tokens) == (True, 9, 16)

    def test_warns_when_block_is_enabled_with_stop_disabled(self) -> None:
        with pytest.warns(UserWarning, match="stop disabled"):
            resolve_doom_loop_option({"ladder": {"block": 3, "stop": False}})

    def test_warns_on_dead_rungs(self) -> None:
        with pytest.warns(UserWarning, match=re.escape('"observe" (5) can never fire')):
            resolve_doom_loop_option({"ladder": {"observe": 5, "block": 2}})

    def test_does_not_warn_on_the_default_ladder(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            resolve_doom_loop_option(True)
        assert caught == []


class TestMonitorToolCallStreaks:
    async def test_fires_observe_at_2_and_block_at_3(self) -> None:
        monitor = make_monitor()
        args = {"query": "same thing"}
        assert (await monitor.record_tool_call("search", args, 1)).verdict is None
        second = (await monitor.record_tool_call("search", args, 2)).verdict
        assert summary(second) == ("tool-fingerprint", "observe", 2)
        assert second is not None and second.tool_name == "search"
        third = (await monitor.record_tool_call("search", args, 3)).verdict
        assert summary(third) == ("tool-fingerprint", "block", 3)

    async def test_escalates_to_stop_at_the_stop_threshold(self) -> None:
        monitor = make_monitor()
        last: Optional[DoomLoopCallRecord] = None
        for round_number in range(1, 7):
            last = await monitor.record_tool_call("search", {"q": "x"}, round_number)
        assert last is not None
        assert summary(last.verdict) == ("tool-fingerprint", "stop", 6)

    async def test_identical_calls_in_the_same_round_are_duplicates(self) -> None:
        monitor = make_monitor()
        args = {"q": "parallel"}
        first = await monitor.record_tool_call("search", args, 1)
        assert (first.streak, first.duplicate_in_round) == (1, False)
        for _ in range(5):
            dup = await monitor.record_tool_call("search", args, 1)
            assert (dup.streak, dup.duplicate_in_round, dup.verdict) == (1, True, None)
        following = await monitor.record_tool_call("search", args, 2)
        assert (following.streak, following.duplicate_in_round) == (2, False)

    async def test_different_arguments_reset_the_streak(self) -> None:
        monitor = make_monitor()
        await monitor.record_tool_call("search", {"q": "a"}, 1)
        await monitor.record_tool_call("search", {"q": "a"}, 2)
        assert (await monitor.record_tool_call("search", {"q": "b"}, 3)).verdict is None
        verdict = (await monitor.record_tool_call("search", {"q": "b"}, 4)).verdict
        assert verdict is not None and verdict.streak == 2

    async def test_interleaved_calls_to_other_tools_do_not_reset(self) -> None:
        monitor = make_monitor()
        search = {"q": "x"}
        await monitor.record_tool_call("search", search, 1)
        await monitor.record_tool_call("read_file", {"path": "/a"}, 2)
        third = await monitor.record_tool_call("search", search, 3)
        assert summary(third.verdict) == ("tool-fingerprint", "observe", 2)
        await monitor.record_tool_call("read_file", {"path": "/b"}, 4)
        fifth = await monitor.record_tool_call("search", search, 5)
        assert summary(fifth.verdict) == ("tool-fingerprint", "block", 3)

    async def test_argument_key_order_does_not_defeat_detection(self) -> None:
        monitor = make_monitor()
        await monitor.record_tool_call("run", {"cmd": "ls", "cwd": "/tmp"}, 1)
        verdict = (await monitor.record_tool_call("run", {"cwd": "/tmp", "cmd": "ls"}, 2)).verdict
        assert verdict is not None and verdict.streak == 2

    async def test_repeated_empty_calls_trip_the_detector(self) -> None:
        monitor = make_monitor()
        verdicts = [summary((await monitor.record_tool_call("list_tasks", {}, r)).verdict) for r in (1, 2, 3)]
        assert verdicts == [None, ("tool-fingerprint", "observe", 2), ("tool-fingerprint", "block", 3)]

    async def test_propagates_canonicalization_errors(self) -> None:
        with pytest.raises(ValueError, match="non-finite"):
            await make_monitor().record_tool_call("search", {"id": UNHASHABLE_INT}, 1)

    async def test_server_tool_records_use_the_non_blockable_path(self) -> None:
        monitor = make_monitor()
        last: Optional[DoomLoopCallRecord] = None
        for round_number in (1, 2, 3):
            last = await monitor.record_tool_call(
                "server:web_search_call",
                {"query": "x"},
                round_number,
                allow_block=False,
                detector="server-tool-fingerprint",
            )
        assert last is not None
        assert summary(last.verdict) == ("server-tool-fingerprint", "observe", 3)

    async def test_is_deterministic(self) -> None:
        script: List[Tuple[str, Any, int]] = [
            ("a", {"x": 1}, 1),
            ("b", {}, 1),
            ("a", {"x": 1}, 2),
            ("a", {"x": 2}, 3),
            ("a", {"x": 2}, 4),
        ]

        async def run() -> List[Optional[DoomLoopVerdict]]:
            monitor = make_monitor()
            return [(await monitor.record_tool_call(*step)).verdict for step in script]

        first = await run()
        assert first == await run()
        assert [verdict is not None for verdict in first] == [False, False, True, False, True]

    async def test_mutated_key_material_is_rehashed_in_a_later_round(self) -> None:
        # The declare-time memo is keyed by object identity and must not outlive its round.
        monitor = make_monitor()
        args = {"q": "a"}
        await monitor.declare_round(1, [{"tool_name": "search", "key_material": args}])
        declared = await monitor.record_tool_call("search", args, 1)
        args["q"] = "b"
        assert (await monitor.record_tool_call("search", args, 1)).fingerprint == declared.fingerprint
        assert (await monitor.record_tool_call("search", args, 2)).streak == 1


class TestMonitorText:
    async def test_within_response_repetition_can_stop_immediately(self) -> None:
        verdict = await make_monitor().record_assistant_text(" ".join(["I am stuck."] * 20))
        assert summary(verdict) == ("text-repetition", "stop", 20)

    async def test_cross_step_identical_text_builds_a_streak(self) -> None:
        monitor = make_monitor()
        verdicts = [summary(await monitor.record_assistant_text("Let me try that again.")) for _ in range(6)]
        # Streak 3 crosses the block rung, but text cannot be blocked -> observe.
        assert verdicts == [
            None,
            ("text-streak", "observe", 2),
            ("text-streak", "observe", 3),
            ("text-streak", "observe", 4),
            ("text-streak", "observe", 5),
            ("text-streak", "stop", 6),
        ]

    async def test_whitespace_differences_do_not_defeat_the_streak(self) -> None:
        monitor = make_monitor()
        await monitor.record_assistant_text("Retrying   the\nsame plan.")
        verdict = await monitor.record_assistant_text("Retrying the same plan.")
        assert summary(verdict) == ("text-streak", "observe", 2)

    async def test_documented_miss_paraphrased_cross_step_text(self) -> None:
        monitor = make_monitor()
        for text in (
            "I am unable to find the file.",
            "I cannot locate the file.",
            "I am not able to find that file.",
            "The file cannot be found.",
            "Locating the file is not possible.",
            "I could not find that file.",
        ):
            assert await monitor.record_assistant_text(text) is None

    async def test_empty_text_neither_counts_nor_resets(self) -> None:
        monitor = make_monitor()
        for text in ("same", "", "   "):
            assert await monitor.record_assistant_text(text) is None
        assert summary(await monitor.record_assistant_text("same")) == ("text-streak", "observe", 2)

    async def test_text_false_disables_both_detectors(self) -> None:
        monitor = make_monitor({"text": False})
        assert await monitor.record_assistant_text(" ".join(["loop"] * 30)) is None

    async def test_reset_text_streak_clears_only_the_text_streak(self) -> None:
        monitor = make_monitor()
        await monitor.record_assistant_text("waiting")
        await monitor.record_tool_call("a", {}, 1)
        monitor.reset_text_streak()
        assert await monitor.record_assistant_text("waiting") is None
        assert (await monitor.record_tool_call("a", {}, 2)).streak == 2


class TestMonitorStateRoundTrip:
    async def test_resumes_counting_where_it_left_off(self) -> None:
        monitor = make_monitor()
        await monitor.record_tool_call("search", {"q": "x"}, 1)
        await monitor.record_tool_call("search", {"q": "x"}, 2)
        blob = json.loads(json.dumps(monitor.get_state()))
        assert blob == {
            "tools": {"search": {"fingerprint": await fingerprint_tool_call("search", {"q": "x"}), "streak": 2}}
        }
        resumed = DoomLoopMonitor(resolve_doom_loop_option(True), blob)
        # Round markers are not serialized, so a resumed round 1 still increments.
        verdict = (await resumed.record_tool_call("search", {"q": "x"}, 1)).verdict
        assert summary(verdict) == ("tool-fingerprint", "block", 3)

    async def test_text_streak_round_trips(self) -> None:
        monitor = make_monitor()
        await monitor.record_assistant_text("same")
        resumed = DoomLoopMonitor(resolve_doom_loop_option(True), json.loads(json.dumps(monitor.get_state())))
        assert summary(await resumed.record_assistant_text("same")) == ("text-streak", "observe", 2)

    async def test_ignores_corrupt_persisted_state(self) -> None:
        with pytest.warns(UserWarning, match="Ignoring invalid persisted doom-loop state"):
            monitor = DoomLoopMonitor(resolve_doom_loop_option(True), "not an object")
        assert (await monitor.record_tool_call("search", {"q": "x"}, 1)).verdict is None

    async def test_malformed_parts_degrade_individually(self) -> None:
        fingerprint = await fingerprint_tool_call("t", {})

        async def resumed_streak(**entry: Any) -> int:
            blob = {"tools": {"t": {"fingerprint": fingerprint, **entry}}, "text": 7, "escalations_used": "x"}
            monitor = DoomLoopMonitor(resolve_doom_loop_option(True), blob)
            assert "text" not in monitor.get_state() and "escalations_used" not in monitor.get_state()
            return (await monitor.record_tool_call("t", {}, 1)).streak

        assert await resumed_streak(streak=2.9) == 3  # floored
        assert await resumed_streak(streak=-50) == 2  # clamped up to 1
        assert await resumed_streak(streak=10**9) == 1_000_001  # clamped down
        assert await resumed_streak(streak="2") == 1  # invalid entry dropped
        assert await resumed_streak(streak=True) == 1
        assert await resumed_streak(streak=math.nan) == 1
        # One malformed per-call count must not poison the valid one.
        assert await resumed_streak(streak=1, call_streaks={fingerprint: 4, "x": "bad", "y": -1}) == 5

    async def test_persisted_dunder_proto_cannot_pollute_bookkeeping(self) -> None:
        hostile = json.loads('{"tools":{"__proto__":{"fingerprint":"x","streak":999}}}')
        monitor = DoomLoopMonitor(resolve_doom_loop_option(True), hostile)
        record = await monitor.record_tool_call("unrelated_tool", {"q": "first call"}, 1)
        assert record.streak == 1
        assert record.verdict is None

    async def test_a_tool_named_dunder_proto_is_ordinary_data(self) -> None:
        monitor = make_monitor()
        await monitor.record_tool_call("__proto__", {}, 1)
        assert (await monitor.record_tool_call("__proto__", {}, 2)).streak == 2
        revived = json.loads(json.dumps(monitor.get_state()))
        assert list(revived["tools"]) == ["__proto__"]

    async def test_get_state_returns_a_snapshot(self) -> None:
        monitor = make_monitor()
        await monitor.record_tool_call("a", {}, 1)
        snapshot = monitor.get_state()
        await monitor.record_tool_call("a", {}, 2)
        assert snapshot["tools"]["a"]["streak"] == 1
        assert monitor.get_state()["tools"]["a"]["streak"] == 2
