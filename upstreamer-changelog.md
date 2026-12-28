# openrouter-agent-sdk Changelog

## 1.3.2 — parity with `@openrouter/agent` 1.3.2

### New

- **`run` tools with lifecycles.** `tool(run=..., lifecycle="sync" | "background" | "deferred")`. Background tools let the loop continue and deliver their result later; deferred tools pause the conversation (`"awaiting_async_tools"`) until `resolve()`, `fail()`, or `cancel()` is called on the tool, or `resume_tool_results()` is used, possibly from another process.
- **Subagent tools.** `tool.agent(...)` runs a child `call_model` conversation as a background task.
- **Task control.** The model gets a built-in `task` tool to check, steer, fetch, or cancel running work. From code: `get_async_tasks()`, `cancel_task()`, `send_to_task()`, `queue_user_message()`. `async_tools` configures check-ins and what happens when the run ends. The tool name `task` is now reserved.
- **Doom-loop detection.** `doom_loop` catches repeated tool calls, server-tool calls, and text, and observes, steers, escalates to a stronger model or advisor, blocks, or stops. Tools set their identity with `loop_key`. Adds the `DoomLoopDetected` hook, the `"doom_loop"` session-end reason, and `get_doom_loop_verdict()`.
- **Cancellation and limits.** The `signal` option (a `CancelSignal` or `asyncio.Event`) aborts a run, including the request in flight. Tools receive `ctx["signal"]`, `ctx["call_id"]`, and `ctx["conversation_id"]`. Adds `timeout_ms` and `max_concurrency` on tools, and `tool_timeout_ms` and `tool_concurrency` on the request.
- **Tool sets.** `create_tool_set()` activates tools by rule, predicate, or situation; `active_tools` filters tools for one call. `server_tool(config, id=...)` gives a server tool a stable ID.
- **`get_usage()`** totals tokens and cost over every model call of a run, with or without hooks.
- **`stream_replay="active-consumers"`** drops stream events once every attached consumer has read them.
- `next_turn_params` can set `tool_choice`. Tools accept `strict`, and manual tools accept `wire_input_schema`. `mark_mcp()` accepts `loop_key`, `annotations`, and `wire_input_schema`.

### Changed

- **Tools in one round now run in parallel.** Outputs and events keep the call order. Use `tool_concurrency={"round": 1}` for the previous one-at-a-time behavior.
- **`step_count_is(n)` and the other stop conditions count completed tool rounds**, as in the TypeScript package. They previously counted the first response as a step, so `step_count_is(1)` now runs one round before stopping; use `step_count_is(0)` to stop on the first response.
- **The fixed 20-turn limit is gone.** Set `stop_when` to bound a run.
- **Approval is decided before `PreToolUse` runs.** The hook then runs on the approved call; if it changes the input, an input-dependent approval check runs again on the new input.
- **Paused conversations stay paused** when `call_model` is called without a decision. The response getters raise an error listing the pending calls instead of sending a new request. `get_pending_tool_calls()`, `get_state()`, and `requires_approval()` keep working. A call ID in both `approve_tool_calls` and `reject_tool_calls` raises; repeated IDs count once.
- A forced `tool_choice` becomes `"auto"` once it has produced a call, instead of being removed, and is forced again if its resolved value changes.
- `on_turn_start` and `on_turn_end` are called for tool rounds only, not for the first request.
- `ctx["tool_call"]` is the `function_call` item (a dict with JSON `arguments`), not a `ParsedToolCall`.
- `ctx["set_context"]` and `ctx["set_shared_context"]` store only the updated fields, parsed, and do nothing without a schema or a `context` option.
- Generator tool results no longer carry the list of preliminary results; they are still streamed as they happen.
- **Reading does not execute.** `get_tool_calls()` and `get_tool_calls_stream()` return the first response's calls without running tools. On a run resumed from a pause, `get_state()`, `get_pending_tool_calls()`, `requires_approval()`, and `get_usage()` stop after the resume request.
- **`get_items_stream()` and `get_new_messages_stream()` yield cumulative snapshots.** An item is yielded again, with the same `id`, as its content grows. `get_items_stream()` covers every turn and only the item types your tools can produce; `get_new_messages_stream()` covers the first response's messages, then calls, outputs, and the final message.
- Cancelling one consumer (for example with `asyncio.wait_for`) no longer cancels the run for the others. Call `cancel()` to stop the run.
- `to_claude_message` keeps citations and maps web and file search calls to tool-use blocks. `extract_unsupported_content` accepts an `original_type` filter.
- `get_state()` raises when no state accessor was given. `get_text_stream()` yields nothing for a streamed response without text.
- `from_chat_messages` turns assistant tool calls into `function_call` items instead of dropping them, and converted messages no longer carry `type: "message"`.
- `is_claude_style_messages` returns `True` only when a message has Claude-specific content; plain-text conversations return `False`.
- `HooksManager` results are checked strictly: `block`, `reject`, and `force_resume` no longer accept values such as `1` or `"yes"`.

### Fixed

- `UserPromptSubmit` now fires for a message that has only images or files, instead of checking an older message.
- Tool outputs that contain nested Pydantic models, dates, or UUIDs are serialized instead of failing.
- A failed first request is raised by `get_context_updates()` too.
- `http_headers` in the request options no longer removes the `x-openrouter-callmodel` header.
- Saved state with unknown keys in nested records loads; malformed records raise `InvalidStateError`.
- `get_text()` returns the response's `output_text` when set, else its first message's text. It previously joined every message.
- A tool that declares a context schema runs with an empty context when the request has no `context`, instead of failing. This also fixes resuming such a human-in-the-loop tool.
- `PostModelCall` reports `turn_type` `"initial"` for the first request after a client-tool or async-tool pause; `"resume"` is for approval and human-in-the-loop decisions.
- A tool context that fails its schema fires `PostToolUseFailure`.
- Validation of an empty final response says what is missing or empty.

### Compatibility Notes

- Python async generators cannot return a value, so the final yield of a generator `run` is its result. A yield that fits `output_schema` is held until the next one arrives; all others are reported at once.
- A `loop_key` function that returns `None` exempts the call. Python cannot tell this from a missing `return`.
- `ModelResult.cancel()` cancels the run task, so getters raise `asyncio.CancelledError`. A tool that ignores `ctx["signal"]` may keep running.
- `get_tool_stream()` also yields tool results, tool outputs, and turn boundaries, and `turn.start` / `turn.end` are emitted for runs without tools. The TypeScript package yields only argument deltas and preliminary results, and omits the boundaries.
- A response that was not streamed has no events, so the item and text streams yield its finished content instead of nothing.
- `requires_approval()` runs a new conversation to its end or pause before answering, so it also reports a pause that has not happened yet. The TypeScript package only reads the loaded state.
- A timed-out tool's output is `{"error": ..., "code": "tool_timeout"}`. The TypeScript package documents `code` but sends only `error`. In `PostToolUseFailure`, `error` is the message string.
- `to_chat_message` includes `tool_calls`, and `from_claude_messages` carries unknown blocks through. The TypeScript package omits the first and raises on the second.
- Failed and truncated streams raise in every getter. The TypeScript package ends some of them silently.
- String `input` is sent as a one-message list. Encrypted reasoning kept by `to_claude_message` carries the whole item. Of two calls that defer the same task ID in one round, the second is always rejected.
- The TypeScript package's name-correlated event types are aliases of the general ones, and `HooksManagerOptions` is replaced by keyword arguments.
- `deserialize_conversation_state` drops top-level fields this version does not know.
- `to_claude_message` keeps output items it cannot represent in `unsupported_content`; the TypeScript package skips unknown types.
- A response that repeats a `call_id` is still refused before anything runs. This is stricter than the TypeScript package.
- JSON that the model reads or writes (`task` arguments, status views, placeholders, delivered results) keeps the TypeScript package's camelCase keys.
- The TypeScript package's built-in MCP client (`@openrouter/agent/mcp`) is not part of this port.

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
