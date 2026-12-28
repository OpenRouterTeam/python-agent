FAIL

# Port Parity Eval — Python (`@openrouter/agent` 0.8.0 → 1.3.2), fifth pass

Independent review of upstream `680bceb4598f228d3e2ec58e2416e4335cdff059` →
`1a07d67cac07b3a2b1654fa2c871faca7618f781`, `packages/agent/` only. The Python side is the uncommitted
working tree. `src/` means `src/openrouter_agent/`; `up/` means
`tmp/upstreamer/upstream/packages/agent/src/`.

## Rationale

All six previous findings are fixed or documented, but the fix for the first one is incomplete, and that causes
this FAIL. When a paused human-in-the-loop (HITL) tool is resumed with a `function_call_output`, Python
validates the tool context even if the tool has no `on_response_received`. Upstream validates it only when
that hook exists. If the resume request passes a `context` that does not satisfy the schema, for example one
that covers only other tools, Python raises before sending anything and TypeScript answers.

This is an undocumented behavioral gap in HITL resume. `eval.md` makes a behavioral gap in the load-bearing
loop, state, approval ordering, or hooks a FAIL, and allows PASS WITH WARNINGS only when gaps are cosmetic,
type-level, or documented.

The gap is narrow and the fix is to move one line. I tried it on a scratch copy: all 1464 unit tests passed
and the affected scenarios matched TypeScript. The rest of the port matched closely over about 5,000
generated side-by-side scenarios. With finding 1 fixed and findings 2-6 fixed or documented, I would expect
PASS WITH WARNINGS.

## New findings

"TS" is upstream's real source run under bun against a mock HTTP client. "Python" is the port run through
`openrouter.OpenRouter` and `httpx.MockTransport` with the same payloads.

### Medium — causes the FAIL

**1. Resuming a HITL tool validates context that upstream never looks at.**
- Python: `src/tool_executor.py:488` builds the context for every HITL output, before checking for a hook.
- Upstream: `up/lib/tool-executor.ts:1126` builds it inside `invokeOnResponseReceived`, which runs only when
  the tool has `onResponseReceived`.
- Confirmed by running both. The tool has no `on_response_received`, pauses, and is resumed by
  `function_call_output`:

| Context on the resume request | TS | Python |
|---|---|---|
| tool needs `key`; `context={}` | `"done"` | `get_text()` raises `ValidationError`, no request sent |
| tool needs `key`; `context={"other": {...}}` | `"done"` | same error |
| tool has no context schema; `shared_context_schema` has a required field; `context={}` | `"done"` | same error |
| no `context` option, or a valid one | `"done"` | `"done"` |

- With `on_response_received`, both raise, so only tools without the hook differ.
- Fix: move the `ctx = ...` line to just before the `try` that calls the hook. Add a test for the first and
  third rows; no current test fails with or without the change.

### Low — undocumented behavior differences

**2. `get_context_updates()` runs tools when there is no context.**
- Python: `src/model_result.py:2779` starts the run before checking for a store. Upstream:
  `up/lib/model-result.ts:7744` returns first.
- Confirmed: on an approval resume without `context`, Python went on to execute the next tool call and send
  another request. TS stopped after the resume request.
- Fix: check the store before `_ensure_run()`. Also verified on the scratch copy.

**3. An empty response raises in the streaming getters of a run without tools.**
- Python: `src/model_result.py:2375`, surfaced at `:2590`. Upstream: `up/lib/model-result.ts:7265` and the
  other tool-less getters do not validate.
- Confirmed with a completed response whose `output` is `[]`: `get_text_stream()` and `get_items_stream()`
  raise "Invalid final response" and `SessionEnd` has reason `error`. TS ends quietly with `complete`.
  `get_text()` and `get_new_messages_stream()` raise in both.
- The changelog covers failed and truncated streams only. Fix: extend that note, or skip the check.

**4. State getters raise after a failed run that was resumed from a pause.**
- Python: `src/model_result.py:2806-2817`. Upstream: `up/lib/model-result.ts:7913`, `:7932`, `:7955` skip
  the run whenever it was resumed from an approval or HITL pause.
- Confirmed: after `get_text()` failed on such a run, `get_state()` returns the state in TS and re-raises
  the run's error in Python. `get_pending_tool_calls()` and `get_doom_loop_verdict()` use the same helper.
- Fix: return early for a resumed run even when the run task exists, or document it.

**5. `to_model_output` gets different input when a hook changed it and the turn pauses for approval.**
- Python: `src/model_result.py:1438` passes the changed input, which is what `execute` received. Upstream:
  `up/lib/model-result.ts:3253` passes the model's original input.
- Confirmed: output `v15:5` in Python, `v15:6` in TS. Python looks more correct. Fix: a compatibility note.

**6. Smaller undocumented differences.** One compatibility note would cover them.
- A `run` tool whose context fails its schema fires `PostToolUseFailure` in Python but not in TS
  (`up/lib/tool-executor.ts:793` is outside the `try`). `execute` and HITL tools fire it in both. The
  changelog lists the behavior as a fix without saying that it differs from TS.
- A second approval pause replaces old unsent results. TS keeps them when the new pause has none
  (`up/lib/model-result.ts:3564`; Python `src/model_result.py:1392`), so stale outputs can be sent later.
- TS emits `tool.result` twice for a `task` tool call; Python emits it once.
- Stub outputs on the final turn carry an `id` in Python and none in TS.
- Events of parallel tools interleave differently. Each call's own order is the same.

### Tests

**7. Some behavior is not pinned.** These edits to a scratch copy passed the whole suite:
- `on_run_end: "cancel"` treated as `drain`. The suite took 64 s instead of 5 s, but the test still passed,
  because the drain also cancels when it times out. Assert that the run returns promptly.
- Not dropping settled results in `detach` mode.
- Keeping a `models` fallback list when an escalation swaps the model.
- Not resetting the text streak after a background result is delivered.
- Agent progress logs using only the first message's text (`src/agent_tool.py:154`).

## Status of the previous findings

| # | Topic | Status | How checked |
|---|---|---|---|
| 1 | Required context field, no `context` option | Fixed as reported; finding 1 is the remaining case | Equal to TS for `execute`, `run`, HITL, and shared schemas; three mutations caught |
| 2 | `turn_type` after client-tool and async pauses | Fixed | Equal to TS; mutation caught |
| 3 | Text saved for an interrupted run | Fixed | Code read; mutation caught. The `agent_tool.py` use is untested |
| 4 | Unretrieved failure in `get_context_updates()` | Fixed | Code read; mutation caught |
| 5 | Small differences | Documented | Changelog covers string input, encrypted reasoning, duplicate task IDs, and failed streams |
| 6 | Missing type exports | Fixed | Every name in `index.ts` resolves from the package root except `HooksManagerOptions`, which is documented |

I found no regression from these fixes.

## MCP scope

Upstream moved its MCP code from `packages/mcp/` into `packages/agent/src/mcp/` and publishes it as
`@openrouter/agent/mcp`. The contract excludes `packages/mcp/` by path and includes `packages/agent/`, so by
its letter the new path is in scope. By its intent it is not: the contract says adding MCP is a deliberate
contract change. I treated it as excluded and did not count it. The changelog discloses it.

A human should amend `.upstreamer/upstreamer.md`. Either exclude `packages/agent/src/mcp/`,
`tests/unit/mcp/`, and `tests/e2e/mcp/` by name, or plan the port as separate work with its own dependency
decision. Until then, "1.3.2" means "1.3.2 without `/mcp`".

## Checks done

- `verify.sh`, run once: 0 failures. Version 1.3.2 matches and the tree is level with the release tag.
- The CI coverage floor is still 83, and the port now also measures `tool_orchestrator.py`. `.github/`,
  `LICENSE`, the package name, and the `openrouter` pin are untouched.
- Read in full: `model_result.py`, `tool_context.py`, `call_model.py`, `tool.py`, and
  `resume_tool_results.py`; nearly all of upstream's `model-result.ts`. Read in part: both tool executors,
  `tool-context.ts`, and `agent_tool.py`.
- Not re-read: compatibility modules, doom-loop internals, tool sets, the orchestrator, and the stream
  transformers. The last pass checked them, and their files have not changed since. Live e2e was not run.

Side-by-side runs, about 5,000 generated scenarios of one to four `call_model` calls sharing one state:
- About 3,000 for the general loop, 1,500 with doom loop, and 600 with background and deferred tools.
- They mixed tool kinds, approvals, hooks (block, mutate, deny, force-resume, throw), stop conditions,
  `allow_final_response`, forced tool choice, contexts, bad JSON, failed requests, empty and incomplete
  responses, approve and reject decisions, client outputs, and `resume_tool_results`, streamed and not.
- Compared request bodies, hook payloads and order, tool executions, getter results, saved state, usage, and
  task lists. Order inside a round with parallel tools was compared as a set.
- Remaining differences are the findings above, documented divergences, or timing between parallel tasks.
- Separately: agent tools (success, failure, child pause, cancel, timeout, steering, bad spec) and aborts
  (before the run, during a tool, during a request) matched TS. `cancel()` differs as documented.

Mutation check: 18 edits; the unmodified copy passed. 12 were caught. Of the 6 that survived, 5 are listed in
finding 7, and the sixth is the fix for finding 1.

## Test quality

The tests I read assert exact values, request counts, and execution counts. A search found no `len(x) > 0`
or vacuous conditional assertions. Five test files still define their own fake client or `send_async`:
`test_agent_tool.py`, `test_task_tool_integration.py`, `test_manual_tool_pending_state.py`,
`test_model_result_hooks.py`, and `test_parity_requirements.py`. I did not check each one; this is minor.

## Test files without a counterpart

- `tests/unit/*.test.ts` and `src/lib/*.test.ts`: none missing.
- `tests/unit/mcp/` (17 files, see MCP scope): `annotations`, `build-tools`, `cache`, `call-tool-shape`,
  `create-mcp-tools`, `elicitation`, `json-schema-to-zod`, `list-tools-pagination`, `loop-key`,
  `mcp-connection`, `mcp-sdk`, `protocol-era`, `rehydrate`, `resource-tools`, `result-mapper`, `version`,
  `wire-input-schema`. They protect MCP connection, caching, and wrapping.
- `tests/unit/*.test-d.ts` (13 files): compile-time types, covered by divergence 4. Warning only.
- `tests/e2e/`: `call-model`, `call-model-state`, `call-model-tools`, `cancellation`,
  `multi-turn-tool-state`, and `mcp/mcp-tools`, against one Python live file. Warning only.

## Divergences

Documented and accepted: Pydantic for Zod; final yield as a generator's result; looser typing;
`CancelSignal`; `cancel()` raising `CancelledError`; user-agent token; `loop_key` returning `None`; refusing
repeated `call_id`s; extra events in `get_tool_stream` and tool-less runs; content from unstreamed responses;
`requires_approval()` running the loop; `code` on timeouts; string `error` in `PostToolUseFailure`;
`tool_calls` in `to_chat_message`; unknown blocks and items kept by the Claude helpers; string input sent as
a list; failed and truncated streams raising; unknown top-level state fields dropped; camelCase in
model-facing JSON; `HooksManagerOptions`; no MCP client.

Undocumented: findings 1-6.

## Test parity table

Test functions per file, before parametrization. Lower Python counts are often parametrized cases or cases
held in a sibling file; I did not match them case by case.

| Upstream file | Upstream | Python (`test_*.py`) |
|---|---|---|
| `agent-tool` | 9 | 9 |
| `allow-final-response` | 9 | 8 |
| `anthropic-compat` | 21 | 18 |
| `approval-gate-regressions` | 43 | 39 |
| `assistant-message-images` | 5 | 4 |
| `async-tool-background` | 11 | 11 |
| `async-tool-deferred` | 23 | 23 |
| `async-tool-registry` | 5 | 5 |
| `build-tool-call-stream` | 5 | 6 |
| `call-model-active-tools` | 9 | 9 |
| `chat-compat` | 22 | 19 |
| `claude-type-guards` | 14 | 8 |
| `conversation-state` | 42 | 26 |
| `conversation-state-serialization` | 7 | 9 |
| `create-tool` | 13 | 13 |
| `doom-loop` | 66 | 84 |
| `doom-loop-escalation` | 16 | 16 |
| `doom-loop-fanout` | 27 | 29 |
| `doom-loop-integration` | 21 | 20 |
| `doom-loop-public-api` | 6 | 6 |
| `doom-loop-remediation` | 21 | 21 |
| `duplicate-tool-names` | 2 | 3 |
| `final-response-validation` | 17 | 6 |
| `get-items-stream-manual-tools` | 1 | 1 |
| `get-usage` | 13 | 11 |
| `hitl-tool` | 39 | 35 |
| `hooks-contract-fixes` | 16 | 11 |
| `hooks-emit` | 17 | 14 |
| `hooks-emit-adversarial` | 25 | 18 |
| `hooks-manager` | 24 | 13 |
| `hooks-manager-adversarial` | 19 | 19 |
| `hooks-matchers` | 4 | 5 |
| `hooks-matchers-adversarial` | 13 | 3 |
| `hooks-post-model-call` | 9 | 9 |
| `hooks-resolve` | 5 | 5 |
| `hooks-resolve-adversarial` | 13 | 5 |
| `hooks-session-lifecycle` | 11 | 10 |
| `hooks-types-adversarial` | 19 | 3 |
| `hooks-void-schema` | 4 | 3 |
| `manual-tool-calls-adversarial` | 14 | 13 |
| `manual-tool-pending-state` | 8 | 6 |
| `manual-tool-wire-schema` | 4 | 5 |
| `max-output-tokens-truncation` | 3 | 2 |
| `mixed-manual-tool-round` | 2 | 2 |
| `model-result-hooks` | 27 | 37 |
| `model-result-replay-compaction` | 6 | 6 |
| `model-result-stream-detection` | 2 | 2 |
| `next-turn-params` (two files) | 22 | 21 |
| `next-turn-tool-choice-loop` | 7 | 5 |
| `non-completed-response-tool-calls` | 8 | 7 |
| `openrouter` | 16 | 10 |
| `package-boundaries` | 1 | 1 |
| `replay-buffer-compaction` | 7 | 7 |
| `resume-string-input` | 2 | 2 |
| `reusable-stream` | 7 | 15 |
| `run-cancellation` | 7 | 9 |
| `schema-sanitization` | 9 | 8 |
| `server-tool` | 16 | 12 |
| `shared-context` | 16 | 15 |
| `startup-import-closure` | 1 | 1 |
| `steering` | 4 | 4 |
| `stop-conditions` | 20 | 11 |
| `stop-when-before-approval` | 2 | 2 |
| `task-tool-actions` | 11 | 10 |
| `task-tool-integration` | 7 | 7 |
| `to-model-output-parity` | 2 | 5 |
| `tool-cancellation` | 14 | 14 |
| `tool-check` | 13 | 13 |
| `tool-choice-relaxation` | 11 | 5 |
| `tool-context` | 42 | 40 |
| `tool-event-broadcaster` | 19 | 23 |
| `tool-execution-once` | 4 | 4 |
| `tool-executor-return` | 5 | 5 |
| `tool-name-events` | 5 | 5 |
| `tool-orchestrator` | 22 | 22 |
| `tool-set` | 57 | 57 |
| `tool-terminal-empty-final` | 8 | 8 |
| `tool-type-compat` | 18 | 16 |
| `turn-context` | 7 | 9 |
| `turn-end-race-condition` | 3 | 4 |
| `user-agent` | 1 | 6 |
| `user-input-persistence` | 7 | 4 |

# Bankruptcy record (added by the port run, not by the evaluator)

The eval still failed after three focused fix attempts, so `state.yaml` was **not** advanced. It stays at
`680bceb4598f228d3e2ec58e2416e4335cdff059`. The working tree is exactly what the evaluation above graded; no
fix was applied after it.

## Attempts

| Eval | Result | Fix attempt that followed |
|---|---|---|
| 1 | FAIL, 12 findings | Getters no longer execute tools or cancel each other; cumulative item streams with type scope; Claude citations and search calls; `advisor: {}`; one request resolution on resume; tolerant state loading; header merge |
| 2 | FAIL, 8 findings plus one partly open | SDK `UNSET` values treated as missing (runs without `usage.cost` crashed); hooks see context failures; paused HITL calls in the message stream; caller's signal reaches detached tasks; `get_text()`; state `version` checks; tests through the real SDK over a mock transport |
| 3 | FAIL, 6 findings | Tools with a required context run without a `context` option; `turn_type`; interrupted text; unretrieved-exception log; missing type exports; compatibility notes |
| 4 | FAIL, 7 findings (above) | None: the limit of three attempts was reached |

## Remaining blocker

Finding 1. In `apply_on_response_received_hooks` (`src/openrouter_agent/tool_executor.py:488`) the tool context
is built, and so validated, before the check for an `on_response_received` hook, and outside any `try`. A HITL
tool without that hook, resumed with a `context` that does not satisfy its schema, raises before any request.

## Recommended human action

1. Move the `ctx = build_tool_execute_context(...)` line to just before the `try` that calls the hook, and add a
   test that resumes such a tool with an invalid `context`. The evaluator tried this on a scratch copy: all 1464
   unit tests passed and the affected scenarios matched TypeScript.
2. Fix or document findings 2 to 6, and tighten the tests in finding 7 (first `on_run_end: "cancel"`).
3. Amend `.upstreamer/upstreamer.md` to say whether `packages/agent/src/mcp/` is excluded.
4. Re-run `scripts/upstream`. State is unchanged, so it retries this same delta on top of the ported tree.
