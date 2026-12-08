# openrouter-agent-sdk Changelog

## Unreleased — partial sync toward `@openrouter/agent` 1.3.2

This brings over part of the `@openrouter/agent` 0.9.0–1.3.2 changes. The package version stays at `0.8.3` because this is not yet a full 1.3.2 port (see *Not yet ported*).

### New API

- **`ModelResult.get_usage()`** returns token and cost totals summed over every model call in a run: the initial request, each tool round, the empty-final retry, the final `allow_final_response` turn, and approval-resume requests. It has the same shape as the `SessionEnd` hook's `total_usage` and works without any hooks. It never raises: a failed or paused run reports what was spent so far and emits a warning naming the cause. `cost` appears only when the API reported it. `get_response()` still returns only the final round's response.
- **`tool(..., strict=True | False)`** puts the provider's strict argument-adherence flag on the tool definition sent to the model.
- **`tool(..., execute=False, wire_input_schema={...})`** lets a manual tool send its own JSON Schema to the model. Keys starting with `~` are stripped and your dict is not modified. `input_schema` still validates the call. `mark_mcp(tool, wire_input_schema=...)` does the same for MCP-wrapped tools.
- **`call_model(..., active_tools=[...])`** sends, and allows execution of, only the named subset of `tools`. Server tools are always kept and unknown names are ignored. If the filter (or an explicitly empty `tools` list) leaves nothing, the `tools` key is left out of the request instead of being sent as `[]`.
- **`next_turn_params` can set `tool_choice`**, so a tool can widen or narrow which tools the model may call next turn while the `tools` array stays identical across turns (this keeps the prompt cache). The function's context now includes the current `tool_choice`, and missing request fields get upstream's defaults (`[]`, `""` or `None`).

### Behavior changes

- **Breaking:** generator tools no longer keep their yields. Preliminary events still stream live as `tool.preliminary_result`, but tool results and `tool.result` / `tool_result` events no longer include `preliminary_results` / `preliminaryResults`. This matches upstream 1.0.0.
- **Security:** approval decisions are de-duplicated, so an ID listed twice cannot run a tool twice. An ID that appears in both `approve_tool_calls` and `reject_tool_calls` raises `ValueError` before anything runs.
- **Security:** only an approve or reject decision releases an approval gate. Resuming an `awaiting_approval` conversation with no decisions, or with decisions for only some of the pending calls, now stays paused and sends no request. Previously it sent a new request and dropped the undecided calls. Results from calls that did get a decision are saved and replayed once the rest are decided. An `awaiting_hitl` conversation still resumes when `input` carries a `function_call_output` for a paused call. An approved HITL call that pauses again stays pending as `awaiting_hitl`. A paused status with no pending calls continues normally.
- **Security:** when a `PreToolUse` hook rewrites the arguments of an already-approved call on resume, those new arguments need their own approval if a `require_approval` predicate (tool-level callable or call-level) could decide differently. A bare `require_approval=True` was already satisfied by the decision, so it is not asked again. A rewrite that fails `input_schema` is rejected ("PreToolUse produced invalid input for ...") instead of pausing for approval.
- On an approval resume, results reach the model in upstream's order: approved calls first (in the order you listed them), then rejected calls. A rejected call now sends the model "Rejected by user" (previously "Tool call rejected by user"). When a call that already went through `PreToolUse` is rejected, denied, or invalidated, the `PostToolUseFailure` hook fires.
- While a resume leaves the conversation paused, `get_response()`, `get_text()`, `get_tool_calls()` and every stream getter raise an error that names the pause, lists up to 10 pending call IDs, and says when the `input` you supplied was dropped. `requires_approval()`, `get_pending_tool_calls()` and `get_state()` keep working.
- **Security:** with `allow_final_response=False`, if a `stop_when` condition is already met on the first response, pausing for an approval-gated call no longer runs its auto-approved sibling calls. They are saved as skipped results ("Tool execution skipped: stop condition met") instead.
- A `PreToolUse` `mutated_input` is now stored and executed raw, the same as upstream. `input_schema` parses it once, when the tool runs. Before this, the parsed value was stored, so validators that transform their input (for example a Pydantic `field_validator`) ran twice on hook-rewritten arguments.
- `from_chat_messages` now turns assistant `tool_calls` (or `toolCalls`) into `function_call` items and passes their already-serialized `arguments` through unchanged. A message with both text and tool calls produces both items, so converted Chat history with tool calls can go straight to `call_model`.
- `next_turn_params` now runs functions in `tools` order, once per call. Keys it does not recognize are skipped with a warning instead of being written into the request, and upstream's camelCase spellings (`toolChoice`, `maxOutputTokens`, `topP`, `topK`) are accepted as aliases. Arguments that are not an object raise a descriptive `TypeError`.

### Compatibility notes

- When `strict` is not set, the key is left out of the wire definition. Upstream sends `strict: null`; both mean "provider default".
- Passing `wire_input_schema` to an executable or HITL tool raises `ValueError`. Upstream rejects this only at type-check time.
- `get_usage()` waits for the whole run, the same as every other getter, because this port drives the tool loop in a single task. Upstream does not advance an approval-resumed run when usage is read before any other getter. Here, reading usage on such a run finishes it the same way `get_response()` would.

### Not yet ported

These upstream 0.9.0–1.3.2 features are not in this package yet:

- async tools: the `run()` tool interface, `background`/`deferred` lifecycles, `resume_tool_results`, the `task` check-in/steer tool, steering, `tool.agent()` subagents, tool concurrency limits, and per-tool and run-level cancellation and timeouts
- doom-loop detection
- tool sets (`create_tool_set`)
- opt-in stream-replay compaction (`stream_replay`)
- upstream's exact rule for relaxing a forced `tool_choice` on follow-up turns
- binding deferred tasks to a tool fingerprint
- MCP integration, including tool annotations (out of scope for this port)

## 0.8.3 — tool execution, schema, and lifecycle-hook hardening

Downstream-only fixes on top of the 0.8.0 port; no new upstream work.

- **Security:** gate tool execution on `completed` response status and clear specific forced `tool_choice` after the first turn (`#46`).
- **Security:** enforce `PreToolUse` (and `PermissionRequest`/`PostToolUse`/`PostToolUseFailure`) on schema-parsed tool arguments with mutation re-validation, and run `UserPromptSubmit` on typed SDK messages and structured content arrays (`#47`).
- **Security:** fail closed when a blocking hook chain (`PreToolUse`, `UserPromptSubmit`) is cancelled or timed out (`#43`).
- **Security:** enforce JSON Schema dict validation for tool `input_schema`/`output_schema` and forward validated HITL tool outputs (`#45`), and validate tool context against its schema before storing it (`#44`).
- **Security:** refuse tool batches and approval resumes containing duplicate call IDs (`#38`), and refuse responses whose streamed tool calls differ from the completed response (`#39`).
- **Security:** pass schema-parsed input to `to_model_output` and `next_turn_params`, send the JSON value returned by `to_model_output` (including for unsent results), run `next_turn_params` only after successful tool execution, run `on_response_received` when resumed history holds typed SDK models, and keep only the final generator yield when `event_schema` is a dict (`#36`, `#37`, `#40`, `#41`, `#42`).

## 0.8.2 — stop-condition approval fix

Downstream-only fix on top of the 0.8.0 port; no new upstream work.

- **Security:** tool calls that run when a `stop_when` condition fires (final-response handling) now go through the same approval check as a normal turn. Calls that require approval, including tools with `require_approval=True`, pause as `awaiting_approval` instead of executing. Before this, they ran with no approval decision.
- `call_model` raises when two client tools share a name (shipped in 0.8.1 but missing from its notes).

## 0.8.1 — approval fix

Downstream-only fix on top of the 0.8.0 port; no new upstream work.

- **Security:** callable `require_approval` predicates and call-level approval checks now see the arguments after `input_schema` parsing (coercions and defaults applied), the same values `execute` receives. Arguments that fail parsing require approval. Before this, a value such as the string `"true"` could pass a strict predicate and then run as boolean `True`.

## 0.8.0 — first PyPI release

First published release. The version is `0.8.0`, not `0.0.1`, because this
package's version tracks the ported `@openrouter/agent` version — so a release
states plainly which upstream version it is a port of. The library surface is the
0.8.0 port described under *Packaged surface* below.

### Packaging

- **The PyPI distribution is `openrouter-agent-sdk`.** The import is unchanged (`from openrouter_agent import ...`). `openrouter-agent` on PyPI belongs to an unrelated third-party project, so it was never available to this package; the rename is what makes publishing possible. A distribution name differing from the import name is normal (`scikit-learn`/`sklearn`).
- **Requires Python 3.10+**, and depends on **`openrouter>=1.1,<2`**. These move together: every `openrouter` 1.x release requires Python 3.10 or newer — the SDK dropped 3.9 at 1.0.0. Python 3.9 reached EOL in October 2025, and as the first published release there is no earlier version to fall back to on 3.9.
- Added repository/issues/changelog URLs and trove classifiers to the package metadata, and stopped shipping the port tooling (`.upstreamer/`, `.github/`, `scripts/upstream`) inside the sdist.

### Packaged surface (the 0.8.0 sync)

- **Lifecycle hooks system** (the headline feature of this release): `HooksManager`, `HookName`, `HookEntry`, and nine built-in lifecycle hooks — `PreToolUse`, `PostToolUse`, `PostToolUseFailure`, `UserPromptSubmit`, `Stop`, `PermissionRequest`, `SessionStart`, `SessionEnd`, and `PostModelCall`. Pass a `HooksManager` instance, or an inline `{hook_name: [HookEntry(...)]}` dict of built-in hooks, via `hooks=` on `call_model`.
  - `PreToolUse` can block a tool call or mutate its input before execution; `PermissionRequest` can pre-empt the approval gate with `allow`/`deny`/`ask_user`; `UserPromptSubmit` can reject or rewrite the user's prompt before the first request goes out; `Stop` can force the loop past a `stop_when` hit (as a zero-cost in-memory retry, no extra model request) and inject a follow-up prompt.
  - `SessionStart`/`SessionEnd` fire exactly once per run, paired even when a no-tools stream raises; `SessionEnd` carries aggregated token/cost usage totals across every model call in the run. `PostModelCall` fires once per model request with a `turn_type` label (`initial`, `resume`, `tool_round`, `final`, `retry`) and per-call usage.
  - A single `HooksManager` instance is safe to share across concurrent `call_model` runs — session identity is threaded per emit rather than stored as shared mutable state.
- **Versioned conversation-state serialization**: `serialize_conversation_state` / `deserialize_conversation_state` / `CONVERSATION_STATE_VERSION` for durable, cross-process state storage. Deserializing a version-less legacy blob normalizes to version 1; a future/unknown version raises `UnsupportedStateVersionError`, and malformed or missing-field JSON raises `InvalidStateError`, instead of a store silently misinterpreting an incompatible shape. The existing `StateAccessor` `load()`/`save()` contract is unchanged — these helpers are opt-in.
- **Unresolved manual tool calls now pause cleanly**: when the model calls a manual tool (`execute=False`, no `on_tool_called`) and there is no way to auto-resolve it, the run now stops with conversation status `"awaiting_client_tools"` and the unresolved calls available via `get_pending_tool_calls()` / `get_state()`, instead of silently dropping the call. This also applies to a mixed round of auto-executable and manual calls: the auto-executable outputs are still persisted before the pause.
- **`allow_final_response` is now on by default**: when a `stop_when` condition halts the loop mid-tool-call, `call_model` now makes one more turn with `tool_choice="none"` by default (tools stay in the request so the prompt-cache prefix survives) instead of requiring the caller to opt in. Bare `True` or omitting the option appends a new default directive (`DEFAULT_FINAL_RESPONSE_DIRECTIVE`) as a user message so models that emit tool-call syntax as text don't leak an unparsed call into the final answer; a non-empty string still overrides the wording, `""` appends nothing, and `False` disables the extra turn entirely.
- **Empty final responses after a completed tool round are now tolerated**: some models intermittently return an empty final turn right after a tool call was effectively the answer. That case is now retried once (forcing `tool_choice="none"`) and, if still empty, accepted rather than raised as an error. Pass `strict_final_response=True` to restore the old strict behavior. A run with no completed tool rounds still raises on an empty/invalid final response as before.
- **MCP-style tool result discrimination**: `mark_mcp()` / `is_mcp_tool()` let a tool be branded as originating from a remote MCP-style server without changing its execution or wire shape; tool results and `tool.result` stream events now carry a `source: "client" | "mcp"` field so consumers can tell precisely-typed local results apart from untyped remote ones.

## Previous Sync (0.7.2)

- Completed the Python port against the current `@openrouter/agent` 0.7.2 surface, keeping the package focused on the Responses API, tool orchestration, streaming, state, approval/HITL, tool context, stop conditions, and Claude/Chat compatibility.
- Strengthened stateful pause/resume behavior so approval and HITL pauses persist the model tool-call turn and resume with `function_call` before `function_call_output`, matching upstream multi-turn semantics.
- Expanded stream parity with turn boundary events, tool result and tool-call-output events, reusable consumers, and streamed function-call argument reconstruction in `ModelResult.get_tool_calls_stream()`.
- Improved generator-tool parity for live preliminary events and Python's final-yield convention, including broad `dict` event/output schema handling.
- Added broader behavioral tests for Responses API use, request options, `allow_final_response`, next-turn params, user-input persistence, hook firing, Claude unsupported-content carriers, image conversion, manual-tool filtering, and approval/HITL resume ordering.
- Compatibility notes: Python typing remains looser than TypeScript tuple/conditional inference by design; `extract_unsupported_content` and Claude reasoning summary conversion are usable but should be tightened in a future parity pass.

## 0.7.2 Python Port

- Refreshed the port against the current `@openrouter/agent` 0.7.2 package snapshot, including the load-bearing tool loop, streaming, HITL, state, context, stop-condition, and Claude/Chat compatibility behavior documented upstream.
- Added the first standalone Python package for the OpenRouter Agent toolkit, aligned with the upstream `@openrouter/agent` 0.7.2 package surface.
- Ported the Responses API orchestration entry point as `call_model(...)` and the `OpenRouter.call_model(...)` convenience method, using `client.beta.responses.send_async` rather than Chat Completions.
- Added Python-native tool definitions for regular, generator, manual, HITL, and OpenRouter server tools, with Pydantic v2 schema validation and JSON Schema generation in place of Zod.
- Added `ModelResult` consumption methods for final text/response, text and reasoning streams, tool streams, tool-call streams, full response events with `turn.start`/`turn.end`, new message/items streams, context updates, pending approvals, and state inspection.
- Added conversation-state helpers, stop conditions, next-turn parameter helpers, SDK hook normalization, request-option passthrough, tool context, tool event broadcasting, reusable stream support, and Claude/OpenAI Chat compatibility helpers.
- Ported deterministic pytest coverage for tool factories, schema sanitization, tool execution, context, state, streaming broadcasters, message-format conversion, hook normalization, generator event streaming, stop-token accounting, and a mocked Responses API tool loop. Live e2e tests skip cleanly unless `OPENROUTER_API_KEY` is set.

### TypeScript to Python Name Mappings

- `callModel` -> `call_model`; `serverTool` -> `server_tool`.
- `getText`, `getResponse`, `getTextStream`, `getReasoningStream`, `getToolStream`, `getToolCallsStream`, `getToolCalls`, `getFullResponsesStream`, `getNewMessagesStream` -> snake_case `ModelResult` methods.
- `stepCountIs`, `hasToolCall`, `maxTokensUsed`, `maxCost`, `finishReasonIs` -> `step_count_is`, `has_tool_call`, `max_tokens_used`, `max_cost`, `finish_reason_is`.
- `fromClaudeMessages`, `toClaudeMessage`, `fromChatMessages`, `toChatMessage` -> `from_claude_messages`, `to_claude_message`, `from_chat_messages`, `to_chat_message`.
- `ToolContextStore`, `ToolEventBroadcaster`, `ToolType`, and `ModelResult` keep their class/enum names.

### Compatibility Notes

- Pydantic v2 replaces Zod. Tool inputs and outputs are validated at execution boundaries and schemas are sanitized before being sent to the Responses API.
- Python async generators cannot return a value the way JavaScript async generators can; generator tools validate yielded values against event/output schemas, emit preliminary events live, and treat the output-shaped final yield as the final result.
- Python static typing cannot exactly reproduce upstream TypeScript tuple/conditional inference for per-tool input/output/context narrowing. Runtime parity is prioritized; exported aliases and `py.typed` provide best-effort type support.
- SDK type re-exports now bind to the real generated Python SDK symbols that appear in the public API, so users can import request/response/item/event/hook types from `openrouter_agent` without object fallbacks.
- The current Python SDK has no `beforeCreateRequest` hook type matching the TypeScript SDK; `BeforeCreateRequestContext` and `BeforeCreateRequestHook` are exposed as structural Protocols until the generated SDK adds native symbols.
