FAIL

# Port Parity Eval — openrouter-agent-sdk vs @openrouter/agent @ b195a8b (second pass)

- Target upstream commit: `b195a8bfb64b63179188b3e4f0ddc1526c3bf67a`. `packages/agent/package.json` = `1.3.1`. The commit is level with the `@openrouter/agent@1.3.1` tag.
- Last ported commit (`.upstreamer/state.yaml`): `680bceb` (`@openrouter/agent@0.8.0`).
- Upstream delta under `packages/agent`: 63 commits and 151 files (+52k / −0.9k lines), spanning releases 0.9.0 → 1.3.1.
- Converter's work reviewed: the uncommitted working tree. That is 9 modified source/README files, plus 8 new untracked `tests/unit/test_*.py` files and the deleted `tests/unit/test_forced_tool_choice_one_shot.py`.
- Reviewer: independent, fresh context. I wrote only this file. Scratch reproductions live in `tmp/upstreamer/opencode/`.

## Verdict rationale

**FAIL.** The converter's slice of work is correct. The prior pass's defect, where forced `tool_choice` was not persisted across resumes, is now fixed and matches upstream. The repository as a whole is still not a port of `@openrouter/agent` at the target commit, for four reasons:

1. **The version check fails, and advancing state would be dishonest.** `pyproject.toml` says `0.8.3`, but upstream is `1.3.1`. `verify.sh` fails with `version drift: pyproject.toml=0.8.3, upstream @openrouter/agent=1.3.1`. `0.8.3` is also not an upstream release (upstream went 0.8.0 → 0.9.0). Bumping to 1.3.1 would overstate the port. Leaving 0.8.3 while advancing `state.yaml` to `b195a8b` would record a port level that does not exist. Under eval.md, either choice is a FAIL.
2. **Most upstream features from 0.9.0 through 1.3.1 are absent.** These include doom-loop detection, tool sets, async/background/deferred tools, subagents, steering, cancellation and timeouts, `activeTools`, the manual-tool wire schema, and MCP under `packages/agent/src/mcp`. Several of these touch the tool loop.
3. **There are behavioral parity gaps in approval/HITL ordering and loop stop semantics.** I reproduced each one (details below).
4. **58 upstream unit test files have no Python counterpart.** Many of them cover the tool loop, state, approval/HITL, hooks, and streaming.

## Mechanical verification

`.upstreamer/scripts/verify.sh`:
- PASS: uv sync, lockfile, ruff check/format, mypy (src + tests), pytest + coverage floor 83%, all 31 required symbols exported, no TS artifacts, repo-owned files present.
- **FAIL:** version drift (0.8.3 vs 1.3.1).
- NOTE: 58 upstream test files have no `tests/unit` counterpart.

`uv run pytest tests/unit -q`: 287 passed, 1 xfailed (strict xfail: `test_still_forces_the_final_no_tools_turn_when_the_budget_is_exhausted`, see gap B3).

Repo-owned files are intact:
- The coverage floor is unchanged at `--cov-fail-under=83` in `.github/workflows/ci.yaml`.
- `.github/`, LICENSE, the package name/identity and the user-agent token (`openrouter-agent-sdk`) are untouched.

## Converter's ported items verified

| # | Upstream | Port change | Result |
|---|---|---|---|
| 1 | a629cf1 / #97 `getUsage()` | `ModelResult.get_usage` (`model_result.py:1675`) | Correct. `test_get_usage.py` uses the shared fixtures. Upstream's streaming-resume case is not portable because the port has no parked-stream resume path. |
| 2 | 3028554 / #99 function-tool `strict` | `tool(strict=...)` (`tool.py`), `convert_tools_to_api_format` always emits `strict` (`None` when unset) (`tool_executor.py:62`) | Correct. Matches `tool-executor.ts:132` (`strict: tool.function.strict ?? null`). |
| 3 | 5a7ed03 / #95 `validateFinalResponse` messages | `_validate_final_response` | Correct (`test_final_response_validation.py`). |
| 4 | dacf4d1 / #11, #41 `fromChatMessages` emits `function_call` items | `chat_compat.from_chat_messages` | Correct. The message is skipped only when content is empty and tool calls exist. Accepts `tool_calls` and `toolCalls`, and dumps SDK models. |
| 5 | 69aae63, 703e236, 37a2aa0: no tool execution from non-`completed` responses | `stream_transformers._is_response_completed`, `response_has_tool_calls`, `extract_tool_calls_from_response` | Correct. Matches `stream-transformers.ts:819`. `test_max_output_tokens_truncation.py` ports 3 of 3 cases. The upstream file `non-completed-response-tool-calls.test.ts` maps to the port's differently named `test_non_completed_response_tools.py`, so the 1:1 name mapping is broken there. |
| 6 | 844845f: stopWhen checked before auto-approved siblings | `_pause_for_approval_skipping_siblings` | Mostly correct. Minor structural difference: the path is only entered when `resolvable_pending` is non-empty, whereas upstream calls the approval check unconditionally. |
| 7 | 66d7232 / #114 `nextTurnParams` may set `toolChoice` | `NEXT_TURN_KEYS` gains `tool_choice`; a computed choice becomes the configured policy (`model_result.py:1248-1253`) | Correct for in-run behavior (`test_next_turn_tool_choice_loop.py`). |
| 8 | 0efdbb0 / #100 (DEV-785) forced `toolChoice` relaxation, plus consumed-key persistence | `_is_forced_tool_choice`, `_relax_forced_tool_choice`, `_forced_tool_choice_key`, `_effective_tool_choice`, `_commit_tool_choice_dispatch`, `_apply_tool_choice_policy`, `ConversationState.consumed_forced_tool_choice_key` | **Now correct** (see next section). |

Test quality of the new files:
- No hand-rolled clients. All new files use `QueuedClient`, `make_response` and `MemoryStateAccessor` from `tests/_fixtures.py`.
- `assert ... is not None` appears only as narrowing before real assertions.
- Tool-choice assertions check the full per-request sequence (for example `["required", "auto", "auto"]`), not just membership.
- Execution counts are asserted exactly (`executed == [{"location": "Tokyo"}]`).

## Status of the prior pass's defect: FIXED

The prior defect was that forced tool_choice relaxation state was not persisted across approval and client-tool resumes.

Code read:
- `ConversationState.consumed_forced_tool_choice_key` (`tool_types.py:66`) mirrors upstream `consumedForcedToolChoiceKey` (`tool-types.ts:1952`).
- `_save_state` stamps the key on every save and clears it when `status == "complete"` (`model_result.py:381-391`). This mirrors upstream's persist block (`model-result.ts:5899-5910`) and `markStateComplete → resetForcedToolChoicePolicy`.
- `_load_state` reloads the key unless the loaded state is `complete` (`model_result.py:374-377`). This mirrors `model-result.ts:6074`.
- `deserialize_conversation_state` reads the key; `serialize_conversation_state` writes it via `asdict`.
- Commit timing: `_commit_tool_choice_dispatch` runs immediately after tool calls are extracted and before `_save_response_to_state` or any approval/HITL/client pause (`model_result.py:1021-1022`). This mirrors upstream's `commitToolChoiceDispatch` before pause.
- Engine overrides do not consume the choice. A `"none"` final turn or retry never commits, because the dispatched choice is compared against the policy-derived effective choice. This mirrors `beginToolChoiceDispatch`.
- A different forced value re-arms, because its key differs from the consumed key.

Reproduction (`tmp/upstreamer/opencode/repro.py`):
- **Setup:** a specific-tool forced choice and a `require_approval` tool. The state passed through `serialize` → `deserialize` before the resume.
- **Pause:** the state stored the key `{"name":"get_weather","type":"function"}`.
- **Resume request:** sent `tool_choice: "auto"`. Afterwards the state was `complete` with the key cleared.
- **New run:** the next fresh conversational turn forced again.
- **Re-arm:** a resume with a different forced value (`"required"`) sent `"required"`.

All of these match upstream. The ported upstream cases (approval resume plus reset, and manual client-tool resume) pass. A serialization round-trip test was added.

Remaining minor deviations (warning-level, not defects):
- **Clear-on-unforced timing.** Upstream clears the consumed key on any dispatched unforced turn (`commitToolChoiceDispatch` with `type: 'clear'` ignores `hasToolCalls`). The port only commits when the response has calls. The only observable case is a no-calls response, which ends the run and clears the key anyway, so there is no behavioral impact.
- **Null key in serialized output.** The serialized state always contains `"consumed_forced_tool_choice_key": null`, whereas upstream deletes the property. This is cosmetic, and the state is not cross-language.
- **Uncovered upstream cases.** Three upstream `tool-choice-relaxation` cases are not ported, because the underlying features are missing (gaps B4 and B5):
  - "re-arms when a dynamic forced choice resolves to a different semantic value"
  - "re-arms the same dynamic forced choice after an unforced turn"
  - "clears consumed choice state when an interrupted run becomes a fresh request"

## Major absent upstream features (severity)

### A. Whole features missing at the target (0.9.0 → 1.3.1)

| Upstream | Port | Severity |
|---|---|---|
| Doom-loop detection, escalation, fan-out, remediation and public API (`lib/doom-loop.ts`, #73, #89; `doomLoop` option, `doom_loop` SessionEnd reason, state snapshot) | absent (`grep doom` finds nothing) | **FAIL**: loop, state, hooks |
| Unified `run()` tools, async lifecycles, task check-ins and steering, `tool.agent()` subagents (e8d7d6d / #90: `agent-tool.ts`, `async-tool-registry.ts`, `tool-task.ts`, `tool-concurrency.ts`, `inner-loop/resume-tool-results.ts`) | absent | **FAIL**: loop, state |
| Tool sets and `activeTools` (8d2ed61, 787cbf8: `tool-set.ts`, `tool-set-types.ts`) | absent | FAIL: affects the tool loop request shape |
| Tool timeouts and cancellation across background grace, approval resume and MCP wrappers (bd1c358 / #178: `toolTimeoutMs`, `signal`) | absent | FAIL: loop, approval resume |
| `tool-check.ts` | absent | Major |
| Manual-tool wire input schema (4dce84e) | absent | Major |
| Replay-buffer compaction and backlog release (17418f7, 250e64e) | not ported or verified | Major: streaming memory |
| MCP moved into `packages/agent/src/mcp` (787cbf8, 907beec, db16748, 733b6fe; 17 upstream `tests/unit/mcp/*` files) | absent | **Scope decision needed.** The contract excludes `packages/mcp/` but says "port only `packages/agent/`", and MCP now lives inside `packages/agent/`. The contract must be amended either way. Until then, this is an unreported gap. |

### B. Behavioral parity gaps in existing features (reproduced)

- **B1. Approval: partial decisions drop undecided calls.** Repro: `tmp/upstreamer/opencode/repro2.py`. Two approval-gated calls `a` and `b` were pending, and the run resumed with `approve_tool_calls=["a"]`.
  - The port's `_build_resume_request` (`model_result.py:1347-1383`) sets `pending_tool_calls=None` and `status="in_progress"`, then sends a model request. That request has no output for `b`. The run completed with `b` silently discarded.
  - Upstream keeps `b` in `remainingPending` with status `awaiting_approval` (`model-result.ts:~6455-6475`). This logic was already present at 680bceb.
  - Severity: **FAIL** (approval/HITL ordering).
- **B2. Approval: decision validation from 1601bff and 1008d7e is not ported.**
  - The same call ID in both `approve_tool_calls` and `reject_tool_calls` is accepted silently. Upstream throws "cannot be both approved and rejected".
  - Approval IDs are not de-duplicated.
  - A decision-less resume of an `awaiting_approval` state sends a new model request and completes. Upstream stays paused, and `getResponse` / `getText` reject with an explicit "awaiting approval" error.
  - Severity: **FAIL** (approval/HITL).
- **B3. `stop_when` is counted over responses, not executed tool rounds.** This is the port's own strict xfail in `test_tool_choice_relaxation.py`. Upstream `shouldStopExecution` evaluates over `allToolExecutionRounds`, so `step_count_is(1)` allows one tool round. The port stops one round earlier. Severity: **FAIL** (load-bearing loop and stop conditions). It is documented in the xfail but not in the contract's divergences.
- **B4. Async/dynamic request params are resolved only at turn 0.** `model_result.py:932` calls `resolve_async_functions(..., {"number_of_turns": 0})` once. Upstream calls `resolveAsyncFunctionsForTurn` per turn (and did at 680bceb too). Dynamic `tool_choice`, `model` and similar callables never see later turns. Severity: Major (loop). This is pre-existing.
- **B5. No interruption support.** Upstream's `checkForInterruption` polls `interruptedBy` on the state accessor and saves `status: 'interrupted'` with `partialResponse`. The port never reads `interrupted_by` in `model_result.py`. Severity: Major (state). This is pre-existing.

## Unported upstream test files (58), by severity

Mapping is `foo-bar.test.ts` → `test_foo_bar.py`. Some tests exist under different names; those are noted.

**FAIL-worthy (loop, state, approval/HITL, hooks, streaming):**
- Doom-loop: `doom_loop`, `doom_loop_escalation`, `doom_loop_fanout`, `doom_loop_integration`, `doom_loop_public_api`, `doom_loop_remediation`.
- Async tools and tasks: `async_tool_background`, `async_tool_deferred`, `async_tool_registry`, `agent_tool`, `task_tool_actions`, `task_tool_integration`, `steering`.
- Cancellation: `run_cancellation`, `tool_cancellation`.
- Tool sets: `call_model_active_tools`, `tool_set`.
- HITL and manual tools: `hitl_tool`, `manual_tool_calls_adversarial`, `get_items_stream_manual_tools`, `user_input_persistence`.
- Hooks: `hooks_contract_fixes`, `hooks_post_model_call`, `hooks_session_lifecycle`, `hooks_emit`, `hooks_emit_adversarial`, `hooks_resolve`, `hooks_resolve_adversarial`, `hooks_manager_adversarial`, `hooks_matchers_adversarial`, `hooks_types_adversarial`, `hooks_void_schema`.
- State and loop: `conversation_state`, `stop_conditions`, `next_turn_params`, `tool_orchestrator`, `tool_executor_return`, `turn_context`.
- Upstream `non_completed_response_tool_calls` exists only as the port's `test_non_completed_response_tools.py` (name mismatch).
- Streaming: `model_result_stream_detection`, `model_result_replay_compaction`, `replay_buffer_compaction`, `reusable_stream`, `tool_event_broadcaster`, `build_tool_call_stream`, `tool_name_events`.

Several of these may be partially covered by differently named port files (for example `test_parity_requirements.py`, `test_lifecycle_hook_enforcement.py`, `test_hooks_abort_fail_closed.py`). They are not 1:1, so coverage cannot be confirmed per case.

**Major:** `tool_check`, `manual_tool_wire_schema`, `tool_context`, `shared_context`, `schema_sanitization`, `create_tool`, `assistant_message_images`, `openrouter`.

**Warning (type-level, packaging or cosmetic):** `claude_type_guards`, `tool_type_compat`, `package_boundaries`, `startup_import_closure`.

**Scope decision pending:** the 17 files under `tests/unit/mcp/`.

Also not mapped: upstream co-located tests `src/lib/anthropic-compat.test.ts`, `src/lib/chat-compat.test.ts` (partly covered by the new `test_chat_compat.py`) and `src/lib/next-turn-params.test.ts`.

## Recommended human next action

1. **Do not advance `.upstreamer/state.yaml` to `b195a8b`.** The converter's working-tree changes are sound and can be committed as a partial sync. Keep `version = "0.8.3"` and keep `upstream_commit` at `680bceb`, or at the highest upstream commit whose delta is fully ported and tested.
2. **Fix the approval/HITL gaps next.** These are B1 (partial decisions keep remaining calls pending) and B2 (approve/reject conflict error, ID de-duplication, decision-less resume stays paused and getters reject). They are FAIL-class and small. Port the matching cases from `approval-gate-regressions.test.ts` and `hitl-tool.test.ts`.
3. **Resolve B3.** Make `stop_when` count executed tool rounds, then remove the strict xfail. If it is kept, document it as a divergence.
4. **Decide the MCP scope and amend `upstreamer.md`.** Upstream moved MCP into `packages/agent/src/mcp`.
5. **Plan the 0.9.0 → 1.3.1 feature port as staged runs, one per upstream release.** Covers doom-loop, unified run/async tools/steering/subagents, tool sets/activeTools, cancellation/timeouts, per-turn async params and interruption. Port the corresponding test files in each run, and advance state per stage only after an eval passes.

---

# Converter bankruptcy declaration (run targeting b195a8b)

**Outcome: the parity eval FAILED. `.upstreamer/state.yaml` was NOT advanced; it stays at `680bceb4598f228d3e2ec58e2416e4335cdff059`. The next run retries the same delta.**

## Why the gap can't be closed in this run

The delta `680bceb..b195a8b` covers `@openrouter/agent` 0.8.0 → 1.3.1: 63 agent commits across 11 upstream releases, about 13.1k inserted lines in `packages/agent/src` outside MCP, and about 33.8k lines of tests. It brings in whole subsystems this port lacks:
- unified `run()` tools, background/deferred async tools, task check-ins, steering and `tool.agent()` subagents (`resume-tool-results`, `async-tool-registry`, `tool-task`, `tool-check`, `agent-tool`, `tool-concurrency`);
- doom-loop detection (`doom-loop.ts`, 1.7k lines plus fingerprint vectors);
- tool sets and `activeTools`;
- run cancellation and tool timeouts;
- replay-buffer compaction.

`model-result.ts` grew by about 5k lines. Porting all of that faithfully, with tests, in one reviewable change is not possible inside the contract. The skill says a big unreviewable diff counts as a failed port. Setting `pyproject.toml` to `1.3.1` without those subsystems would overstate what was ported, so the version stays `0.8.3`. As a result the verifier's version-drift check fails, as it should.

## Attempts

1. **Attempt 1: bounded partial port.** Ported eight self-contained upstream behaviors, each with tests ported from upstream:
   - `get_usage` (#97)
   - tool `strict` (#99)
   - final-response diagnostics (#95)
   - `from_chat_messages` `function_call` items (#11/#41)
   - no tool calls from non-completed responses (#125/#177)
   - forced `tool_choice` relaxation (#100)
   - `next_turn_params.tool_choice` (#114)
   - stop_when-before-approval siblings (844845f)

   Eval pass 1: FAIL. It found one defect in this work: the consumed forced-choice key was not persisted across resumes.
2. **Attempt 2: fixed that defect.** Added `ConversationState.consumed_forced_tool_choice_key`. It is persisted on every save, cleared on completion, restored on resume, and round-trips through serialization. Ported the two matching upstream resume cases. Eval pass 2: the defect is confirmed fixed and all eight items verified, but still FAIL because of the missing subsystems above.
3. **No third attempt.** Only a full port of the missing subsystems would close the remaining gap. That is not a focused fix.

## Recommended human action

1. Review and merge the working-tree changes as a partial sync. Keep version `0.8.3` and `state.yaml` at `680bceb`. **Do not publish this as 1.x.**
2. **Settle the MCP scope in `.upstreamer/upstreamer.md`.** Upstream moved MCP into `packages/agent/src/mcp`, exported as the `@openrouter/agent/mcp` subpath with an optional `@modelcontextprotocol/client` peer dependency. That makes it literally inside "`packages/agent/` only" but against the intent of the `packages/mcp` exclusion. This run did not port it.
3. **Stage the port.** Point `scripts/upstream` at intermediate upstream release tags (`@openrouter/agent@0.9.0`, then each 1.x release in turn) instead of HEAD, so each run's delta is reviewable. Suggested order:
   1. approval-decision validation and decision-less resume (1601bff, 1008d7e)
   2. stop_when round counting
   3. unified run/async tools (e8d7d6d)
   4. cancellation and timeouts (bd1c358)
   5. tool sets (8d2ed61, 787cbf8)
   6. doom-loop (78c562e, 75271c3)
   7. replay compaction (17418f7, 250e64e)
   8. manual-tool wire schema (4dce84e)
4. **Fix the pre-existing gaps this run surfaced.** They are present at 0.8.0 too and were missed by the previous eval:
   - `stop_when` counts every response rather than executed tool rounds, so `step_count_is(n)` stops one round early. It is pinned by a strict `xfail` in `tests/unit/test_tool_choice_relaxation.py`.
   - Async request params are resolved only on turn 0.
   - With `allow_final_response=False` and a met stop condition on the first response, manual-only calls end the run as `complete` instead of pausing as `awaiting_client_tools`.
