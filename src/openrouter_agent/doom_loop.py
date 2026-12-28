"""Doom-loop detection for the tool-execution loop.

Port of upstream `packages/agent/src/lib/doom-loop.ts`.

A "doom loop" is a run that stops making progress while continuing to spend: the
model re-issues the same tool call with identical arguments (including repeated
empty and unparseable calls), or emits the same text over and over. This module
holds the deterministic detection primitives; `ModelResult` wires them into the
loop behind the `doom_loop` option on `call_model`.

Design principles:

- **Deterministic.** Every verdict is a pure function of the recorded sequence of
  tool calls / assistant texts: no wall clocks, no randomness.
- **Cross-port fingerprints.** Key material is canonicalized per RFC 8785 (JCS) and
  hashed with SHA-256 over the UTF-8 bytes. `tests/vectors/doom-loop-fingerprints.json`
  is the conformance contract shared with the TypeScript and Go SDKs.
- **Tool-declared identity.** A tool opts into precise loop identity via `loop_key`:
  a function computing key material, a list of field names, or `False` to exempt it.
- **Round-scoped streaks.** A streak measures the model *re-issuing a call after
  seeing its result*. N identical calls in ONE round count once. A round's identity
  for one tool is the *set* of fingerprints it was called with, and that set must be
  declared before any of its calls is scored (see `DoomLoopMonitor.declare_round`).
- **Graduated response.** observe -> steer -> escalate -> block -> stop.
- **Never the cause of failure.** Detection may only affect a run through its defined
  actions; internal errors degrade to a fallback identity or skip detection.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
import sys
import warnings
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from enum import Enum
from pathlib import PurePath
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union, overload
from uuid import UUID

from pydantic import BaseModel
from typing_extensions import Literal, TypeAlias, TypedDict

from ._utils import get_field

# --- Public types -----------------------------------------------------------

#: Escalation actions, weakest to strongest:
#:
#: - `observe`  - emit the `DoomLoopDetected` hook only.
#: - `steer`    - inject a corrective user message before the next turn; the call runs.
#: - `escalate` - one-turn recovery on the NEXT request (stronger model and/or a forced
#:   `openrouter:advisor` consult), bounded by `escalation.max_escalations`; exhausted
#:   or unconfigured escalations fall through to the weaker rungs. The call runs.
#: - `block`    - refuse the call and synthesize an error `function_call_output`.
#: - `stop`     - halt before the next model request (`SessionEnd` reason `doom_loop`).
DoomLoopAction: TypeAlias = Literal["observe", "steer", "escalate", "block", "stop"]

#: Which detector produced a verdict.
DoomLoopDetectorKind: TypeAlias = Literal[
    "tool-fingerprint", "server-tool-fingerprint", "text-repetition", "text-streak"
]

#: A streak threshold, or `False` to disable the rung.
DoomLoopThreshold: TypeAlias = Union[int, Literal[False]]


@dataclass(frozen=True)
class DoomLoopVerdict:
    """A doom-loop detection event.

    `streak` is the repetition count that crossed a ladder rung: consecutive rounds
    for fingerprint detectors, consecutive block repeats for `text-repetition`,
    consecutive steps for `text-streak`.
    """

    detector: DoomLoopDetectorKind
    action: DoomLoopAction
    streak: int
    #: Deterministic fingerprint of the repeated unit (call identity or text).
    fingerprint: str
    #: Used verbatim for block outputs and steer messages.
    message: str
    #: Present for fingerprint verdicts.
    tool_name: Optional[str] = None


@dataclass(frozen=True)
class DoomLoopCallRecord:
    """Result of recording one tool call.

    `duplicate_in_round` means the same `(tool, fingerprint)` was already recorded
    this round: the streak did NOT increment, and the caller should reuse the decision
    it applied for the first occurrence rather than re-emitting hooks.
    """

    fingerprint: str
    streak: int
    duplicate_in_round: bool
    verdict: Optional[DoomLoopVerdict] = None


class DoomLoopLadder(TypedDict, total=False):
    """Streak thresholds per action; `False` disables a rung. Compared with `>=`, and
    the strongest crossed rung wins (stop > block > escalate > steer > observe)."""

    observe: DoomLoopThreshold
    steer: DoomLoopThreshold
    escalate: DoomLoopThreshold
    block: DoomLoopThreshold
    stop: DoomLoopThreshold


class DoomLoopEscalationConfig(TypedDict, total=False):
    """Recovery configuration for the `escalate` rung. At least one of
    `model`/`advisor` must be set for the rung to do anything."""

    #: Model slug for the NEXT turn only; the following turn reverts.
    model: str
    #: Force an `openrouter:advisor` consult on the next turn. `True` uses defaults; a
    #: dict is passed through as the advisor tool's `parameters`.
    advisor: Union[bool, Dict[str, Any]]
    #: How many times this run may escalate. Default 2.
    max_escalations: int


class DoomLoopTextOptions(TypedDict, total=False):
    """Options for text-loop detection."""

    #: Master switch for both text detectors. Default True.
    enabled: bool
    #: Longest repeating token block to search for. Default 16.
    max_period_tokens: int
    #: Minimum consecutive repeats of a block. Default 4.
    min_repeats: int
    #: Minimum total tokens covered by the repetition. Default 12.
    min_covered_tokens: int
    #: Only the trailing N tokens of a response are scanned. Default 400.
    max_window_tokens: int


class DoomLoopConfig(TypedDict, total=False):
    """Configuration for doom-loop detection. `doom_loop=True` uses all defaults."""

    ladder: DoomLoopLadder
    #: `False` disables text detection; a dict tunes it. Default on.
    text: Union[bool, DoomLoopTextOptions]
    #: Recovery behavior for the `escalate` rung. Off unless configured.
    escalation: DoomLoopEscalationConfig


#: The `doom_loop` option on `call_model`: `True` for defaults, or a config dict.
DoomLoopOption: TypeAlias = Union[bool, DoomLoopConfig, Mapping[str, Any]]


class _DoomLoopStreakRequired(TypedDict):
    fingerprint: str
    streak: int


class DoomLoopStreak(_DoomLoopStreakRequired, total=False):
    """Persisted consecutive-repetition counter for one identity."""

    #: The full fingerprint set of the tool's last round, present only when that round
    #: had more than one distinct call: `fingerprint` + `streak` alone cannot say WHICH
    #: set earned the count. Never present on text streaks.
    round_fingerprints: List[str]
    #: fingerprint -> consecutive rounds that exact call has been issued in. Evidence
    #: for the PER-CALL detector, which catches a call repeating inside rounds whose
    #: other members keep changing. Omitted when reconstructible from the set + streak.
    call_streaks: Dict[str, int]


class _DoomLoopSerializedStateRequired(TypedDict):
    #: Per-tool streaks keyed by tool name.
    tools: Dict[str, DoomLoopStreak]


class DoomLoopSerializedState(_DoomLoopSerializedStateRequired, total=False):
    """Plain-JSON detector state, persisted as `ConversationState.doom_loop` so loop
    memory survives serialize -> resume."""

    #: Cross-step assistant-text streak.
    text: DoomLoopStreak
    #: Engine-owned: the verdict that condemned this run. Kept across decision-only
    #: resumes, cleared by a fresh conversational turn.
    stop_verdict: Dict[str, Any]
    #: Engine-owned: steer guidance queued but not yet injected when the run paused.
    pending_steer: List[str]
    #: Escalations consumed, so a resumed run cannot reset its budget.
    escalations_used: int


class DoomLoopRoundCall(TypedDict):
    """One call of a round, as passed to `DoomLoopMonitor.declare_round`."""

    tool_name: str
    key_material: Any


@dataclass(frozen=True)
class LoopKeyResolution:
    """Result of resolving a tool's `loop_key` against one call's arguments.

    `key_material` is meaningful for `key` and `fallback`; `warning` for `fallback`.
    """

    kind: Literal["exempt", "key", "fallback"]
    key_material: Any = None
    warning: Optional[str] = None


# --- Defaults & config resolution -------------------------------------------


@dataclass(frozen=True)
class ResolvedDoomLoopLadder:
    observe: DoomLoopThreshold
    steer: DoomLoopThreshold
    escalate: DoomLoopThreshold
    block: DoomLoopThreshold
    stop: DoomLoopThreshold


@dataclass(frozen=True)
class ResolvedDoomLoopTextOptions:
    enabled: bool = True
    max_period_tokens: int = 16
    min_repeats: int = 4
    min_covered_tokens: int = 12
    max_window_tokens: int = 400


@dataclass(frozen=True)
class ResolvedEscalationConfig:
    """Escalation config with the budget resolved. `None` means not configured (an
    explicit `advisor: False` also resolves to `None`)."""

    max_escalations: int
    model: Optional[str] = None
    advisor: Optional[Union[bool, Dict[str, Any]]] = None


@dataclass(frozen=True)
class ResolvedDoomLoopConfig:
    ladder: ResolvedDoomLoopLadder
    text: ResolvedDoomLoopTextOptions
    escalation: Optional[ResolvedEscalationConfig] = None


#: Observe at 2 consecutive identical rounds, block at 3, stop at 6. Steer is off by
#: default: blocking already delivers feedback in the tool output.
DEFAULT_DOOM_LOOP_LADDER = ResolvedDoomLoopLadder(observe=2, steer=False, escalate=False, block=3, stop=6)

#: Default escalation budget when the rung is enabled without a cap.
DEFAULT_MAX_ESCALATIONS = 2

_DEFAULT_TEXT_OPTIONS = ResolvedDoomLoopTextOptions()

#: Ladder rungs ordered weakest -> strongest.
_LADDER_ORDER: Tuple[DoomLoopAction, ...] = ("observe", "steer", "escalate", "block", "stop")


def _is_finite_number(value: Any) -> bool:
    """JS `typeof value === 'number' && Number.isFinite(value)`. `bool` is an `int`
    subclass in Python but not a number in JS."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # an int past binary64 range is Infinity to JS
        return False


def _sanitize_threshold(value: Any, fallback: DoomLoopThreshold) -> DoomLoopThreshold:
    if value is False:
        return False
    if _is_finite_number(value) and value >= 1:
        return math.floor(value)
    return fallback


def _warn_on_ladder_hazards(ladder: ResolvedDoomLoopLadder) -> None:
    """Warn about ladders that are accepted but probably not what the caller meant:
    an unbounded block/re-issue ping-pong, and rungs that can never fire."""
    if ladder.block is not False and ladder.stop is False:
        warnings.warn(
            "[DoomLoop] ladder has block enabled with stop disabled: a model that keeps "
            "re-issuing a blocked call loops indefinitely (each blocked round still costs a "
            "model request). Bound the run with stop_when, or enable the stop rung.",
            stacklevel=2,
        )
    for index, weak_name in enumerate(_LADDER_ORDER):
        weak = getattr(ladder, weak_name)
        if weak is False:
            continue
        for strong_name in _LADDER_ORDER[index + 1 :]:
            strong = getattr(ladder, strong_name)
            if strong is not False and weak >= strong:
                warnings.warn(
                    f'[DoomLoop] ladder rung "{weak_name}" ({weak}) can never fire: '
                    f'stronger rung "{strong_name}" ({strong}) already wins at that streak '
                    "(strongest crossed rung is applied).",
                    stacklevel=2,
                )
                break  # one warning per dead rung is enough


def _resolve_text_options(value: Any) -> ResolvedDoomLoopTextOptions:
    """Fill missing (or `None`) options with the defaults."""
    resolved: Dict[str, Any] = {}
    for spec in dataclasses.fields(ResolvedDoomLoopTextOptions):
        given = get_field(value, spec.name)
        resolved[spec.name] = getattr(_DEFAULT_TEXT_OPTIONS, spec.name) if given is None else given
    return ResolvedDoomLoopTextOptions(**resolved)


@overload
def resolve_doom_loop_option(
    option: Union[Literal[True], DoomLoopConfig, Mapping[str, Any]],
) -> ResolvedDoomLoopConfig: ...


@overload
def resolve_doom_loop_option(option: Optional[DoomLoopOption]) -> Optional[ResolvedDoomLoopConfig]: ...


def resolve_doom_loop_option(option: Optional[DoomLoopOption]) -> Optional[ResolvedDoomLoopConfig]:
    """Normalize the `doom_loop` option. `None` / `False` -> `None` (detection off)."""
    if option is None or option is False:
        return None
    config: Any = {} if option is True else option
    ladder_input = get_field(config, "ladder")
    thresholds: Dict[str, DoomLoopThreshold] = {
        name: _sanitize_threshold(get_field(ladder_input, name), getattr(DEFAULT_DOOM_LOOP_LADDER, name))
        for name in _LADDER_ORDER
    }
    ladder = ResolvedDoomLoopLadder(**thresholds)
    _warn_on_ladder_hazards(ladder)

    # An enabled rung without a mechanism (or the reverse) is probably a config
    # mistake: warn, and treat the rung as absent so verdicts fall through.
    escalation_input = get_field(config, "escalation")
    model = get_field(escalation_input, "model")
    # `advisor: False` is an explicit opt-out, not a mechanism: counting it would
    # resolve a rung that consumes budget and announces recovery without applying one.
    advisor = get_field(escalation_input, "advisor")
    if advisor is False:
        advisor = None
    escalation: Optional[ResolvedEscalationConfig] = None
    if model is not None or advisor is not None:
        cap = get_field(escalation_input, "max_escalations")
        escalation = ResolvedEscalationConfig(
            max_escalations=math.floor(cap) if _is_finite_number(cap) and cap >= 1 else DEFAULT_MAX_ESCALATIONS,
            model=model,
            advisor=advisor,
        )
        if ladder.escalate is False:
            warnings.warn(
                "[DoomLoop] escalation config provided but the escalate ladder rung is disabled; "
                "set ladder.escalate to a streak threshold for recovery to trigger.",
                stacklevel=2,
            )
    elif ladder.escalate is not False:
        warnings.warn(
            "[DoomLoop] ladder.escalate is enabled but no escalation config (model/advisor) was "
            "provided; the rung is skipped and verdicts fall through to weaker rungs.",
            stacklevel=2,
        )

    text_input = get_field(config, "text")
    text = (
        dataclasses.replace(_DEFAULT_TEXT_OPTIONS, enabled=False)
        if text_input is False
        else _resolve_text_options(text_input)
    )
    return ResolvedDoomLoopConfig(ladder=ladder, text=text, escalation=escalation)


# --- loop_key resolution ----------------------------------------------------


def _pick_fields(names: Iterable[Any], args: Any) -> Dict[str, Any]:
    if isinstance(args, BaseModel):
        # Validated Python arguments may be a model; read by field name, not alias.
        available = {*type(args).model_fields, *(args.model_extra or {})}
        return {name: getattr(args, name) for name in names if isinstance(name, str) and name in available}
    return {name: args[name] for name in names if isinstance(name, str) and name in args}


def resolve_loop_key_material(loop_key: Any, args: Any) -> LoopKeyResolution:
    """Resolve a tool's `loop_key` declaration against one call's validated arguments.

    - absent (`None`) -> the full arguments.
    - `False` -> the tool is statically exempt.
    - list/tuple of field names -> that subset of the arguments.
    - callable -> called with the arguments. Returning `None` exempts THIS call; a raise
      falls back to the full arguments (detection must never take down a run).

    Divergence from upstream: JS distinguishes a returned `null` (exempt) from
    `undefined` (a bare `return;`, treated as a bug: warn and fall back). Python has only
    `None`, so a function that forgets to return a value exempts the call.

    Raises whatever `args` itself raises on field access in the list form, so callers
    must guard this function (see the engine's per-call fallback chain).
    """
    if loop_key is None:
        return LoopKeyResolution(kind="key", key_material=args)
    if loop_key is False:
        return LoopKeyResolution(kind="exempt")
    if isinstance(loop_key, (list, tuple)):
        # An empty subset makes identity constant (`ls` and `rm -rf /` collapse), so a
        # detector armed to block a repeat would refuse the second unrelated call. Once
        # the list can be advertised by an MCP server, that is an attack vector.
        if not loop_key:
            return LoopKeyResolution(
                kind="fallback",
                key_material=args,
                warning=(
                    "loop_key is an empty field list, which would give every call to this tool the same "
                    "identity; falling back to full arguments. Use `False` to exempt the tool."
                ),
            )
        subset = _pick_fields(loop_key, args)
        if not subset:
            names = ", ".join(name for name in loop_key if isinstance(name, str))
            return LoopKeyResolution(
                kind="fallback",
                key_material=args,
                warning=(
                    f"loop_key fields [{names}] are all absent from the arguments, which would give every "
                    "call the same identity; falling back to full arguments."
                ),
            )
        return LoopKeyResolution(kind="key", key_material=subset)
    if callable(loop_key):
        try:
            result = loop_key(args)
        except Exception as error:
            return LoopKeyResolution(
                kind="fallback",
                key_material=args,
                warning=f"loop_key threw ({error}); falling back to full arguments",
            )
        if result is None:
            return LoopKeyResolution(kind="exempt")
        return LoopKeyResolution(kind="key", key_material=result)
    return LoopKeyResolution(
        kind="fallback",
        key_material=args,
        warning=f"loop_key has unsupported shape ({type(loop_key).__name__}); falling back to full arguments",
    )


# --- Canonicalization & fingerprinting --------------------------------------

#: Maximum nesting depth accepted by `canonicalize_key_material`. Real tool arguments
#: stay shallow; deeper material is hostile or buggy and must fail with a catchable error.
MAX_CANONICALIZE_DEPTH = 64

_SURROGATE = re.compile("[\ud800-\udfff]")


def _join_surrogate_pairs(value: str) -> str:
    """Combine surrogate pairs held as two code points, leaving lone surrogates. JS
    strings are UTF-16, where the two spellings are the same string."""
    if not _SURROGATE.search(value):
        return value
    return value.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "surrogatepass")


def _utf16_sort_key(value: str) -> bytes:
    """Order by UTF-16 code units, as JCS requires. Python's native code point order
    differs for astral characters vs U+E000-U+FFFF."""
    return value.encode("utf-16-be", "surrogatepass")


def _canonical_string(value: str) -> str:
    """ECMAScript `JSON.stringify` for a string: lone surrogates become `\\udXXX`."""
    quoted = json.dumps(_join_surrogate_pairs(value), ensure_ascii=False)
    return _SURROGATE.sub(lambda match: f"\\u{ord(match.group()):04x}", quoted)


def _canonical_number(value: Union[int, float, Decimal]) -> str:
    """ECMAScript `Number::toString`.

    Every number goes through binary64, exactly as `JSON.parse` would read it in the
    TypeScript SDK: `1` and `1.0` are one identity, and ints beyond 2**53 round.
    """
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        raise ValueError(
            "Cannot canonicalize non-finite number (NaN/Infinity) for doom-loop fingerprinting: "
            "RFC 8785 has no representation"
        )
    if number == 0:
        return "0"  # covers -0.0
    # `repr` yields the same shortest round-tripping digits as ECMAScript; only the
    # placement of the point/exponent differs.
    sign, digit_tuple, exponent = Decimal(repr(number)).as_tuple()
    assert isinstance(exponent, int)
    all_digits = "".join(map(str, digit_tuple))
    digits = all_digits.rstrip("0")
    point = len(all_digits) + exponent  # value = 0.digits * 10**point
    if len(digits) <= point <= 21:
        text = digits + "0" * (point - len(digits))
    elif 0 < point <= 21:
        text = f"{digits[:point]}.{digits[point:]}"
    elif -6 < point <= 0:
        text = "0." + "0" * -point + digits
    else:
        fraction = f".{digits[1:]}" if len(digits) > 1 else ""
        text = f"{digits[0]}{fraction}e{point - 1:+d}"
    return f"-{text}" if sign else text


def _object_key(key: Any) -> str:
    """Coerce a mapping key to a property name the way JS does (`{1: x}` -> `"1"`)."""
    if isinstance(key, Enum):
        return _object_key(key.value)
    if isinstance(key, str):
        return _join_surrogate_pairs(key)
    if key is None:
        return "null"
    if isinstance(key, bool):
        return "true" if key else "false"
    if isinstance(key, (int, float)):
        return _canonical_number(key)
    raise ValueError(f"Cannot canonicalize object key of type {type(key).__name__} for doom-loop fingerprinting")


def _to_plain(value: Any) -> Any:
    """Map Python-only values onto the JSON data model, returning anything already in it
    unchanged. Chosen so a validated value matches what the TypeScript SDK sees on the
    wire where possible (Decimal -> number, UTF-8 bytes -> string)."""
    if isinstance(value, Enum):
        return _to_plain(value.value)
    if isinstance(value, BaseModel):
        return value.model_dump(mode="python", by_alias=False)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {spec.name: getattr(value, spec.name) for spec in dataclasses.fields(value)}
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, timedelta):
        return value.total_seconds()
    if isinstance(value, (UUID, PurePath)):
        return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8", "surrogateescape")
    return value


def _is_function(value: Any) -> bool:
    return callable(value) and not isinstance(value, (Mapping, Sequence, Set, BaseModel, Enum))


def canonicalize_key_material(value: Any) -> str:
    """RFC 8785 (JCS) canonical JSON: object keys sorted by UTF-16 code units, strings
    and finite numbers serialized per ECMAScript `JSON.stringify`.

    This is the cross-port contract: every SDK must produce byte-identical strings for
    the same key material. `json.dumps` alone does not (`-0.0`, `1e+21`, key order).

    `None` is JSON `null` and is kept in objects; omit the key to express JS `undefined`.
    Callables are dropped from objects and serialize as `null` elsewhere. Python-only
    types: tuples are arrays, sets are arrays in canonical order, models are dumped by
    field name; see `_to_plain` for scalars.

    Raises `ValueError` on material with no representation: non-finite numbers (including
    ints beyond binary64 range, the counterpart of upstream's bigint rejection), circular
    references, nesting deeper than `MAX_CANONICALIZE_DEPTH`, and arbitrary objects. The
    engine catches it and falls back to the full-arguments identity.
    """
    seen: set[int] = set()

    def canon(raw: Any, depth: int) -> str:
        if depth > MAX_CANONICALIZE_DEPTH:
            raise ValueError(
                f"Cannot canonicalize key material nested deeper than {MAX_CANONICALIZE_DEPTH} levels "
                "for doom-loop fingerprinting"
            )
        if id(raw) in seen:
            raise ValueError("Cannot canonicalize circular key material for doom-loop fingerprinting")
        v = _to_plain(raw)
        if v is None:
            return "null"
        if isinstance(v, bool):  # before int: bool is an int subclass
            return "true" if v else "false"
        if isinstance(v, (int, float, Decimal)):
            return _canonical_number(v)
        if isinstance(v, str):
            return _canonical_string(v)
        if _is_function(v):
            return "null"
        if not isinstance(v, (Mapping, Sequence, Set)):
            raise ValueError(
                f"Cannot canonicalize {type(v).__name__} for doom-loop fingerprinting: no JSON representation "
                "(convert to a string or number in loop_key)"
            )
        # `raw`, not `v`: a converted model/dataclass is a fresh dict on every visit.
        seen.add(id(raw))
        try:
            if isinstance(v, Mapping):
                record = {_object_key(key): entry for key, entry in v.items() if not _is_function(entry)}
                members = (
                    f"{_canonical_string(key)}:{canon(record[key], depth + 1)}"
                    for key in sorted(record, key=_utf16_sort_key)
                )
                return "{" + ",".join(members) + "}"
            items = [canon(item, depth + 1) for item in v]
            if isinstance(v, Set):
                items.sort(key=_utf16_sort_key)  # iteration order is hash-randomized
            return "[" + ",".join(items) + "]"
        finally:
            seen.discard(id(raw))

    return canon(value, 0)


def _sha256_hex(text: str) -> str:
    # A lone surrogate can only come from a tool name here (canonical JSON escapes them);
    # JS TextEncoder encodes those as U+FFFD.
    well_formed = _SURROGATE.sub("\ufffd", _join_surrogate_pairs(text))
    return hashlib.sha256(well_formed.encode("utf-8")).hexdigest()


async def fingerprint_key_material(key_material: Any) -> str:
    """`sha256(utf8(jcs(key_material)))`, lowercase hex. Async to mirror upstream."""
    return _sha256_hex(canonicalize_key_material(key_material))


async def fingerprint_tool_call(tool_name: str, key_material: Any) -> str:
    """`sha256(utf8(tool_name + "\\n" + jcs(key_material)))`, lowercase hex. The tool name
    participates so equal arguments on different tools never share a fingerprint."""
    return _sha256_hex(f"{tool_name}\n{canonicalize_key_material(key_material)}")


# --- Text repetition detection ----------------------------------------------

# JS `\s`. Python's `\s` additionally matches U+001C-U+001F and U+0085 and misses U+FEFF,
# which would change text fingerprints between ports.
_JS_WHITESPACE = "\t\n\v\f\r \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
_WHITESPACE_RUN = re.compile(f"[{_JS_WHITESPACE}]+")
_TOKEN = re.compile(f"[^{_JS_WHITESPACE}]+")


@dataclass(frozen=True)
class TextRepetitionResult:
    """A detected repeating token block at the tail of a response."""

    #: Consecutive repeats of the block (feeds the ladder as the streak).
    repeats: int
    #: Block length in whitespace-delimited tokens.
    period_tokens: int
    #: repeats * period_tokens.
    covered_tokens: int
    #: The repeating block itself.
    sample: str


def _to_index(value: Union[int, float]) -> int:
    """JS `ToIntegerOrInfinity` for slice bounds, so `float("inf")` means unbounded."""
    if isinstance(value, float) and not math.isfinite(value):
        return sys.maxsize if value > 0 else 0
    return int(value)


def _utf16_tail(text: str, units: int) -> str:
    """The last `units` UTF-16 code units of `text` (JS `text.slice(-units)`)."""
    tail = text[-units:]  # never fewer units than requested
    encoded = tail.encode("utf-16-le", "surrogatepass")
    if len(encoded) <= 2 * units:
        return tail
    return encoded[-2 * units :].decode("utf-16-le", "surrogatepass")


def detect_text_repetition(
    text: str,
    options: Optional[Union[DoomLoopTextOptions, ResolvedDoomLoopTextOptions, Mapping[str, Any]]] = None,
) -> Optional[TextRepetitionResult]:
    """Detect a token block repeating at the *tail* of `text` ("I am stuck. I am stuck. ...").

    Only a fixed budget (64 UTF-16 units per window token) is sliced off the tail before
    tokenizing, so huge responses stay cheap; the budget is part of the deterministic
    contract. Ties on covered tokens prefer the smallest period (the most repeats), since
    the repeat count feeds the ladder.

    Returns `None` when no block meets the thresholds. KNOWN LIMIT: blocks must repeat
    exactly; paraphrased loops do not trip.
    """
    resolved = _resolve_text_options(options)
    window = _to_index(resolved.max_window_tokens)
    char_budget = min(_to_index(resolved.max_window_tokens * 64), sys.maxsize)
    tokens = _TOKEN.findall(_utf16_tail(text, char_budget))[-window:]
    if len(tokens) < max(resolved.min_covered_tokens, 2):
        return None

    best: Optional[TextRepetitionResult] = None
    for period in range(1, min(_to_index(resolved.max_period_tokens), len(tokens) // 2) + 1):
        block = tokens[-period:]
        repeats = 1
        start = len(tokens) - 2 * period
        while start >= 0 and tokens[start : start + period] == block:
            repeats += 1
            start -= period
        covered = repeats * period
        if repeats >= resolved.min_repeats and covered >= resolved.min_covered_tokens:
            if best is None or covered > best.covered_tokens:
                best = TextRepetitionResult(
                    repeats=repeats, period_tokens=period, covered_tokens=covered, sample=" ".join(block)
                )
    return best


# --- Ladder resolution ------------------------------------------------------


def resolve_ladder_action(
    ladder: Union[ResolvedDoomLoopLadder, DoomLoopLadder, Mapping[str, Any]],
    streak: int,
    *,
    allow_block: bool,
    allow_escalate: bool = True,
) -> Optional[DoomLoopAction]:
    """Map a streak onto the strongest crossed ladder rung.

    `allow_block=False` is for text and server-tool verdicts, where there is nothing left
    to block; `allow_escalate=False` for a missing mechanism or exhausted budget. Either
    way the streak falls through to the weaker rungs, while stop still stops.
    """

    def meets(name: DoomLoopAction) -> bool:
        threshold = get_field(ladder, name)
        return threshold is not None and threshold is not False and streak >= threshold

    if meets("stop"):
        return "stop"
    if allow_block and meets("block"):
        return "block"
    if allow_escalate and meets("escalate"):
        return "escalate"
    if meets("steer"):
        return "steer"
    if meets("observe"):
        return "observe"
    return None


# --- Monitor ----------------------------------------------------------------


@dataclass
class _StreakEntry:
    """In-memory streak entry: the persisted shape plus run-local round bookkeeping."""

    fingerprint: str
    streak: int
    #: The COMPLETE sorted fingerprint set of the tool's last round.
    round_fingerprints: Tuple[str, ...]
    #: This round's per-call counts, only for calls actually recorded.
    call_streaks: Dict[str, int]
    #: Round of the most recent record. Never serialized: a resumed run must always
    #: increment on its first record, whatever its round numbering.
    round: Optional[int] = None
    #: Fingerprints already recorded this round, to collapse in-round duplicates.
    seen_this_round: set[str] = field(default_factory=set)
    # The PREVIOUS round's set, streak and per-call counts. Fixed at the round transition
    # so arrival order within a round can never affect a score.
    prior_round_fingerprints: Optional[Tuple[str, ...]] = None
    prior_streak: int = 0
    prior_call_streaks: Dict[str, int] = field(default_factory=dict)


def _is_valid_streak(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and isinstance(value.get("fingerprint"), str)
        and _is_finite_number(value.get("streak"))
    )


def _entries(value: Any) -> List[Tuple[str, Any]]:
    """JS `Object.entries` over parsed JSON: arrays enumerate by index."""
    if isinstance(value, Mapping):
        return [(str(key), entry) for key, entry in value.items()]
    if isinstance(value, (list, tuple)):
        return [(str(index), entry) for index, entry in enumerate(value)]
    return []


def _call_streaks_reconstructible(entry: _StreakEntry) -> bool:
    """True when per-call counts carry nothing beyond the round set and streak, the steady
    state of a repeating fan-out. Persisting both would store each hash twice. A shrunk
    round (count > streak) or a recorded non-member is real evidence and is kept."""
    return entry.call_streaks == dict.fromkeys(entry.round_fingerprints, entry.streak)


def _restore_streak_entry(entry: Mapping[str, Any]) -> _StreakEntry:
    """Rebuild one tool's entry from its persisted shape.

    The blob is caller-writable JSON, so parts are validated individually and malformed
    ones degrade rather than dropping the entry. A missing or malformed set (legacy blobs,
    single-call rounds) falls back to the lone fingerprint.
    """
    fingerprint: str = entry["fingerprint"]
    raw_set = entry.get("round_fingerprints")
    round_set: Tuple[str, ...] = (fingerprint,)
    if isinstance(raw_set, (list, tuple)) and len(raw_set) > 1 and all(isinstance(v, str) for v in raw_set):
        round_set = tuple(sorted(raw_set))
    call_streaks = {
        key: math.floor(count)
        for key, count in _entries(entry.get("call_streaks"))
        if _is_finite_number(count) and count >= 1
    }
    # Clamped, not rejected: a negative count would hold the guardrail below every rung,
    # but a corrupt streak must not drop the tool's evidence. The cap only bounds arithmetic.
    streak = min(max(math.floor(entry["streak"]), 1), 1_000_000)
    return _StreakEntry(
        fingerprint=fingerprint,
        streak=streak,
        round_fingerprints=round_set,
        # Absent counts mean get_state() proved every member carried the round streak, so
        # rebuild them for the WHOLE set, not just the last-recorded member.
        call_streaks=call_streaks or dict.fromkeys(round_set, streak),
    )


class DoomLoopMonitor:
    """Pure state machine over the recorded transcript: feed it tool calls and assistant
    texts, get verdicts back. Hook emission, blocking, steering and stopping live in the
    engine. State is bounded, plain JSON and round-trips through `ConversationState`."""

    def __init__(self, config: ResolvedDoomLoopConfig, initial_state: Any = None) -> None:
        self._config = config
        self._tools: Dict[str, _StreakEntry] = {}
        self._text: Optional[Tuple[str, int]] = None  # (fingerprint, streak)
        self._escalations_used = 0
        # The current round's number and declared per-tool sets. Never serialized.
        self._declared_round: Optional[Tuple[int, Dict[str, Tuple[str, ...]]]] = None
        # (id(key_material), tool_name) -> (key_material, fingerprint) for the declared round.
        self._declared_memo: Dict[Tuple[int, str], Tuple[Any, str]] = {}
        if initial_state is not None:
            self.restore(initial_state)

    async def declare_round(self, round: int, calls: Sequence[Union[DoomLoopRoundCall, Mapping[str, Any]]]) -> None:
        """Declare the complete set of calls a round will make, before any is recorded.

        A round's identity is the *set* of fingerprints a tool was called with, so it must
        be known up front. Accumulating it call by call made a superset round
        (`[a,b]`, `[a,b]`, `[a,b,c]`) transiently equal the previous one, blocking real
        progress in an emission-order-dependent way.

        Idempotent per round and safe to skip: per-call detection needs no declaration.
        Declaring adds round-set evidence: the fan-out scored as one unit with a shared
        message. Unhashable key material is left out with a warning; the caller's fallback
        chain handles that call at record time.
        """
        collected: Dict[str, set[str]] = {}
        memo: Dict[Tuple[int, str], Tuple[Any, str]] = {}
        for call in calls:
            tool_name, key_material = call["tool_name"], call["key_material"]
            try:
                fingerprint = await fingerprint_tool_call(tool_name, key_material)
            except Exception as error:
                warnings.warn(
                    f'[DoomLoop] could not fingerprint a "{tool_name}" call while declaring round '
                    f"{round}; excluding it from the round set: {error}",
                    stacklevel=2,
                )
                continue
            memo[(id(key_material), tool_name)] = (key_material, fingerprint)
            collected.setdefault(tool_name, set()).add(fingerprint)
        self._declared_round = (round, {name: tuple(sorted(members)) for name, members in collected.items()})
        self._declared_memo = memo

    async def _fingerprint_once(self, tool_name: str, key_material: Any, round: int) -> str:
        """Reuse the declare-time fingerprint when handed the SAME object again.

        Saves hashing every call twice, and pins the identity the round was declared with
        if the caller mutates the object in between. Upstream uses a WeakMap; dicts cannot
        be weakly referenced, so the memo holds the objects (keeping their ids valid) for
        the declared round only.
        """
        if self._declared_round is not None and self._declared_round[0] == round:
            hit = self._declared_memo.get((id(key_material), tool_name))
            if hit is not None:
                return hit[1]
        return await fingerprint_tool_call(tool_name, key_material)

    def can_escalate(self) -> bool:
        """True when a mechanism is configured and the budget is not exhausted."""
        escalation = self._config.escalation
        return escalation is not None and self._escalations_used < escalation.max_escalations

    def consume_escalation(self) -> None:
        """Consume one escalation. The ENGINE calls this when it actually applies the
        recovery, so a verdict it does not honor (e.g. a hook override) burns no budget."""
        self._escalations_used += 1

    def get_state(self) -> DoomLoopSerializedState:
        """Snapshot the serializable detector state (a deep copy: mutating it cannot
        corrupt the live detector). The engine merges in `stop_verdict`/`pending_steer`."""
        tools: Dict[str, DoomLoopStreak] = {}
        for name, entry in self._tools.items():
            streak: DoomLoopStreak = {"fingerprint": entry.fingerprint, "streak": entry.streak}
            # Without the set, a resumed streak would either attach to one arbitrary member
            # or have to be discarded at every save.
            if len(entry.round_fingerprints) > 1:
                streak["round_fingerprints"] = list(entry.round_fingerprints)
            if not _call_streaks_reconstructible(entry):
                streak["call_streaks"] = dict(entry.call_streaks)
            tools[name] = streak
        state: DoomLoopSerializedState = {"tools": tools}
        if self._text is not None:
            state["text"] = {"fingerprint": self._text[0], "streak": self._text[1]}
        if self._escalations_used > 0:
            state["escalations_used"] = self._escalations_used
        return state

    def restore(self, state: Any) -> None:
        """Restore persisted state. Invalid blobs are ignored with a warning: corrupt
        detector state must never take down a resumed run. Engine-owned fields
        (`stop_verdict`, `pending_steer`) are ignored here."""
        if not isinstance(state, Mapping):
            warnings.warn("[DoomLoop] Ignoring invalid persisted doom-loop state", stacklevel=2)
            return
        self._tools = {
            name: _restore_streak_entry(entry)
            for name, entry in _entries(state.get("tools"))
            if _is_valid_streak(entry)
        }
        text = state.get("text")
        self._text = None
        if text is not None and _is_valid_streak(text):
            count = text["streak"]
            # Unclamped, like upstream; an integral float prints as an integer in JS.
            self._text = (text["fingerprint"], int(count) if count == math.floor(count) else count)
        used = state.get("escalations_used")
        self._escalations_used = math.floor(used) if used is not None and _is_finite_number(used) and used >= 0 else 0

    async def record_tool_call(
        self,
        tool_name: str,
        key_material: Any,
        round: int,
        *,
        allow_block: bool = True,
        detector: Literal["tool-fingerprint", "server-tool-fingerprint"] = "tool-fingerprint",
    ) -> DoomLoopCallRecord:
        """Record one tool call and return the streak record plus any verdict.

        - Per tool: interleaved calls to *other* tools do not reset a tool's streak.
        - Per round: the same `(tool, fingerprint)` again in one `round` is a duplicate.
        - A round whose declared set differs from the previous round's, in either
          direction, resets the ROUND streak; each call's own consecutive-round count is
          tracked separately, and the stronger of the two decides.

        Blocked calls are recorded like any other: re-issuing one is stronger evidence.
        Pass `allow_block=False` for post-execution records (server tools).

        Raises whatever `canonicalize_key_material` raises; the caller must fall back.
        """
        fingerprint = await self._fingerprint_once(tool_name, key_material, round)
        previous = self._tools.get(tool_name)

        prior_set: Optional[Tuple[str, ...]] = None
        prior_streak = 0
        prior_call_streaks: Dict[str, int] = {}
        # Grown in place across the round; a fresh object per round, so the baseline
        # aliased from the previous round is never disturbed.
        call_streaks: Dict[str, int] = {}
        seen: set[str] = set()
        if previous is not None and previous.round == round:
            prior_set = previous.prior_round_fingerprints
            prior_streak = previous.prior_streak
            prior_call_streaks = previous.prior_call_streaks
            call_streaks = previous.call_streaks
            seen = previous.seen_this_round
        elif previous is not None:
            prior_set = previous.round_fingerprints
            prior_streak = previous.streak
            prior_call_streaks = previous.call_streaks
        duplicate_in_round = fingerprint in seen

        # A declaration only speaks for the calls it contains: a call dropped as unhashable
        # records here under a fallback identity as a NON-member, which can neither inherit
        # nor move the round's counters. Its own repetition still counts per call.
        declared: Optional[Tuple[str, ...]] = None
        if self._declared_round is not None and self._declared_round[0] == round:
            declared = self._declared_round[1].get(tool_name)
        declared_member = declared is not None and fingerprint in declared

        def score(members: Tuple[str, ...]) -> int:
            return prior_streak + 1 if prior_set == members else 1

        # PER-CALL evidence: consecutive rounds THIS fingerprint was issued in, whatever
        # its round-mates did. Round identity alone is blind to `[a,b]`, `[a,c]`, `[a,d]`.
        call_streak = prior_call_streaks.get(fingerprint, 0) + 1

        # What the CALL reports: the declared set for a member, else its own singleton.
        # What the ROUND stores: the declared set whenever there is one, or a non-member
        # would overwrite it and the next round's members would reset forever.
        call_set = declared if declared is not None and declared_member else (fingerprint,)
        round_streak = score(call_set)
        round_set = declared if declared is not None else (fingerprint,)

        seen.add(fingerprint)
        call_streaks[fingerprint] = call_streak
        self._tools[tool_name] = _StreakEntry(
            # Pairs with `streak` in persisted state, so a non-member must not become it.
            fingerprint=(
                previous.fingerprint
                if declared is not None and not declared_member and previous is not None
                else fingerprint
            ),
            streak=score(round_set),
            round_fingerprints=round_set,
            call_streaks=call_streaks,
            round=round,
            seen_this_round=seen,
            prior_round_fingerprints=prior_set,
            prior_streak=prior_streak,
            prior_call_streaks=prior_call_streaks,
        )

        # For an exactly-repeating round both counts are equal, so nothing double-fires.
        streak = max(round_streak, call_streak)
        action = resolve_ladder_action(
            self._config.ladder, streak, allow_block=allow_block, allow_escalate=self.can_escalate()
        )
        verdict: Optional[DoomLoopVerdict] = None
        if action is not None:
            verdict = DoomLoopVerdict(
                detector=detector,
                action=action,
                streak=streak,
                fingerprint=fingerprint,
                tool_name=tool_name,
                message=_build_tool_verdict_message(
                    tool_name=tool_name,
                    fingerprint=fingerprint,
                    call_set=call_set,
                    round_streak=round_streak,
                    call_streak=call_streak,
                    round_declared=declared_member,
                ),
            )
        return DoomLoopCallRecord(
            fingerprint=fingerprint, streak=streak, duplicate_in_round=duplicate_in_round, verdict=verdict
        )

    def reset_text_streak(self) -> None:
        """Clear the cross-step text streak. The engine calls this when a late async-tool
        result is injected: that is progress, so "still waiting..." between deliveries must
        not accumulate toward a stop. Tool streaks are deliberately kept."""
        self._text = None

    async def record_assistant_text(self, text: str) -> Optional[DoomLoopVerdict]:
        """Record one step's assistant text and return the stronger verdict of:

        - `text-repetition`: a token block repeating within THIS response.
        - `text-streak`: whitespace-normalized identical text across consecutive steps.

        Empty text (typical of tool-only turns) neither counts nor resets the streak.
        """
        if not self._config.text.enabled:
            return None
        normalized = _WHITESPACE_RUN.sub(" ", text).strip(" ")
        if not normalized:
            return None

        within_response: Optional[DoomLoopVerdict] = None
        repetition = detect_text_repetition(normalized, self._config.text)
        if repetition is not None:
            action = resolve_ladder_action(
                self._config.ladder, repetition.repeats, allow_block=False, allow_escalate=self.can_escalate()
            )
            if action is not None:
                within_response = DoomLoopVerdict(
                    detector="text-repetition",
                    action=action,
                    streak=repetition.repeats,
                    fingerprint=await fingerprint_key_material(repetition.sample),
                    message=(
                        f'Doom loop suspected: the response repeats "{repetition.sample}" '
                        f"{repetition.repeats} times in a row. Stop repeating and take a different approach."
                    ),
                )

        fingerprint = await fingerprint_key_material(normalized)
        streak = self._text[1] + 1 if self._text is not None and self._text[0] == fingerprint else 1
        self._text = (fingerprint, streak)
        cross_step: Optional[DoomLoopVerdict] = None
        cross_action = resolve_ladder_action(
            self._config.ladder, streak, allow_block=False, allow_escalate=self.can_escalate()
        )
        if cross_action is not None:
            cross_step = DoomLoopVerdict(
                detector="text-streak",
                action=cross_action,
                streak=streak,
                fingerprint=fingerprint,
                message=(
                    f"Doom loop suspected: the assistant produced identical text for {streak} "
                    "consecutive turns. Stop repeating and take a different approach."
                ),
            )
        return _stronger_verdict(within_response, cross_step)


def _stronger_verdict(a: Optional[DoomLoopVerdict], b: Optional[DoomLoopVerdict]) -> Optional[DoomLoopVerdict]:
    if a is None or b is None:
        return a or b
    # Within-response (a) wins ties: its message names the repeated block.
    return b if _LADDER_ORDER.index(b.action) > _LADDER_ORDER.index(a.action) else a


def _summarize_round(fingerprints: Sequence[str]) -> str:
    """Short identity for a round's set, identical for every call of the round."""
    shown = "+".join(value[:8] for value in fingerprints[:3])
    return f"{shown}+{len(fingerprints) - 3} more…" if len(fingerprints) > 3 else f"{shown}…"


def _build_tool_verdict_message(
    *,
    tool_name: str,
    fingerprint: str,
    call_set: Sequence[str],
    round_streak: int,
    call_streak: int,
    round_declared: bool,
) -> str:
    """Verdict text naming what actually repeated.

    The steer rung dedupes queued guidance by exact text, so one piece of evidence must
    render ONE string: at most two per tool per round (one per-call, one round-set).
    """
    if call_streak > round_streak or not round_declared:
        # Free of both fingerprint and count, which vary between members of one round. Also
        # used when the round's true membership is unknown. The exact count is in `streak`.
        return (
            f'Doom loop suspected: this exact "{tool_name}" call has been repeated across '
            "consecutive rounds. Repeating it will not change the result. "
            "Take a different approach, or explain why repetition is required."
        )
    if len(call_set) > 1:
        return (
            f'Doom loop suspected: tool "{tool_name}" was invoked in {round_streak} consecutive rounds '
            f"with the same set of {len(call_set)} parallel calls "
            f"(round identity {_summarize_round(call_set)}). Reissuing the same fan-out "
            "will not change the results. Take a different approach, or explain why repetition is required."
        )
    return (
        f'Doom loop suspected: tool "{tool_name}" was invoked in {round_streak} consecutive rounds '
        f"with identical arguments (fingerprint {fingerprint[:16]}…). Repeating the call "
        "will not change the result. Take a different approach, or explain why repetition is required."
    )
