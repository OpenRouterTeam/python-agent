# openrouter-agent-sdk

`openrouter-agent-sdk` is a Python agent toolkit for OpenRouter. It ports the public behavior of `@openrouter/agent` into an async-first Python package: Responses API calls, client and server tools, streaming consumption, multi-turn state, approval and human-in-the-loop gates, tool context, stop conditions, and Claude/OpenAI Chat format compatibility.

This package builds on the official `openrouter` Python SDK. It does not reimplement HTTP, auth, retries, or model schemas; `call_model` sends requests through `client.beta.responses.send_async`, the same Responses API surface used by the TypeScript package.

> **This package is a port.** `@openrouter/agent` (TypeScript) is the reference
> spec; this repo is kept in sync automatically. See [PORTING.md](PORTING.md).

## Install

```bash
pip install openrouter-agent-sdk
# or
uv add openrouter-agent-sdk
```

The distribution is `openrouter-agent-sdk`; the import is `openrouter_agent`:

```python
from openrouter_agent import call_model, tool
```

Requires Python 3.10+ (the `openrouter` SDK dropped 3.9 at 1.0.0).

## Quick Start

```python
import asyncio
from pydantic import BaseModel
from openrouter_agent import OpenRouter, call_model, tool

class WeatherInput(BaseModel):
    location: str

class WeatherOutput(BaseModel):
    temperature: int
    condition: str
    location: str

async def main() -> None:
    client = OpenRouter(api_key="YOUR_API_KEY")

    weather_tool = tool(
        name="get_weather",
        description="Get the current weather for a location",
        input_schema=WeatherInput,
        output_schema=WeatherOutput,
        execute=lambda params, ctx: WeatherOutput(
            temperature=72,
            condition="sunny",
            location=params.location,
        ),
    )

    result = call_model(
        client,
        {
            "model": "openai/gpt-4o",
            "input": "What is the weather in San Francisco?",
            "tools": [weather_tool],
        },
    )

    print(await result.get_text())

asyncio.run(main())
```

## Streaming

`call_model` returns a `ModelResult`. The result can be consumed multiple ways; every method reads the same run, so concurrent consumers do not steal events from each other. Cancelling one consumer leaves the run going; `result.cancel()` stops it.

```python
result = call_model(client, {"model": model, "input": prompt, "tools": tools})

text = await result.get_text()
response = await result.get_response()

async for delta in result.get_text_stream():
    print(delta, end="")

async for delta in result.get_reasoning_stream():
    print(delta, end="")

async for event in result.get_tool_stream():
    print(event)

# The first response's calls, without executing them
async for call in result.get_tool_calls_stream():
    print(call.name, call.arguments)

# Items repeat, with the same id, as their content grows
async for item in result.get_items_stream():
    render(item)

usage = await result.get_usage()  # totals over every model call, not just the last
```

Late consumers replay the whole run by default. For long runs, `"stream_replay": "active-consumers"` drops events once every attached consumer has read them.

## Tool Variants

Regular tools execute automatically when the model emits a matching `function_call`.

```python
search = tool(
    name="search",
    input_schema=SearchInput,
    output_schema=SearchOutput,
    execute=run_search,
)
```

Generator tools yield progress events and a final output. Python async generators cannot return a final value, so the final yield is treated as the output and earlier yields are preliminary events.

```python
analysis = tool(
    name="analyze",
    input_schema=AnalysisInput,
    event_schema=ProgressEvent,
    output_schema=AnalysisOutput,
    execute=analyze_stream,
)
```

Manual tools are advertised to the model but not auto-executed.

```python
confirm = tool(name="confirm_action", input_schema=ConfirmInput, execute=False)
```

HITL tools use `on_tool_called`; returning a value auto-resolves, returning `None` pauses with pending tool calls in state.

```python
approve_wire = tool(
    name="approve_wire",
    input_schema=WireInput,
    output_schema=WireDecision,
    on_tool_called=ask_human,
)
```

### Background, deferred, and subagent tools

`run` tools take a `lifecycle`. A `"background"` tool does not hold up the loop: work that finishes within `grace_ms` (default 250) behaves like a normal call, otherwise the model gets a placeholder and the result is delivered when it settles.

```python
async def render(params, ctx):
    ctx["on_message"](lambda message: print("steered:", message))
    async for pct in start_render(params.script, cancel=ctx["signal"]):
        yield {"pct": pct}          # task log and preliminary events
    yield {"url": "https://..."}    # the final yield is the result

render_video = tool(
    name="render_video",
    input_schema=RenderInput,
    output_schema=RenderOutput,
    lifecycle="background",
    timeout_ms=300_000,
    run=render,
)
```

A `"deferred"` tool hands the work to an external system. The conversation pauses with status `"awaiting_async_tools"` until you complete the task, from any process that can load the state:

```python
legal_review = tool(
    name="legal_review",
    input_schema=ReviewInput,
    output_schema=ReviewOutput,
    lifecycle="deferred",
    run=lambda params, ctx: ctx["defer"](open_ticket(params)),
)

# In an authenticated webhook handler:
await legal_review.resolve(
    client, state=state, task_id=ticket_id, output={"approved": True}, run={"model": model}
)
```

`tool.agent(...)` makes a tool whose work is a child `call_model` conversation:

```python
researcher = tool.agent(
    name="research",
    input_schema=TopicInput,
    output_schema=TextOutput,  # a model with a `text: str` field
    agent=lambda params, ctx: {"model": model, "input": f"Research: {params.topic}", "tools": [search]},
)
```

When any long-running tool is present, the model also gets one built-in `task` tool to check, steer, fetch, or cancel tasks. From code, use `get_async_tasks()`, `send_to_task()`, `cancel_task()`, and `queue_user_message()`. The `async_tools` option controls what happens to unfinished work when the run ends (`on_run_end`: `"drain"`, `"detach"`, or `"cancel"`).

### Server tools

Server tools pass through to OpenRouter unchanged.

```python
from openrouter_agent import server_tool

web = server_tool({"type": "web_search_2025_08_26", "max_results": 5})
```

## Approval, Context, and State

Use `require_approval` on a tool or `require_approval` on the request to pause sensitive calls before execution. Approval resume requires a state accessor with async `load()` and `save()` methods.

Manual tools (`execute=False`, no `on_tool_called`) pause the loop with status `"awaiting_client_tools"` when the model calls them, instead of silently dropping the call. Read the unresolved calls via `get_pending_tool_calls()` / `get_state()`, execute them yourself, and continue by calling `call_model` again with `function_call_output` items in `input`.

For durable cross-process storage, serialize state with `serialize_conversation_state` / `deserialize_conversation_state` rather than storing raw dataclass fields. The wire format is versioned (`CONVERSATION_STATE_VERSION`); a version mismatch raises `UnsupportedStateVersionError` and malformed JSON raises `InvalidStateError`, so a store can never silently misinterpret a future shape.

Tool context is kept outside the model transcript. Provide a context mapping with per-tool keys and optional `shared` state. Tool execution receives `ctx["local"]`, `ctx["shared"]`, `ctx["set_context"]`, and `ctx["set_shared_context"]`.

```python
result = call_model(
    client,
    {
        "model": model,
        "input": "List all users",
        "tools": [query_db],
        "context": {"query_db": {"connection_string": "postgres://localhost/app"}},
        "stop_when": step_count_is(5),
    },
)
```

Context writes are validated against the tool's `context_schema` (or `shared_context_schema`); without a schema, or without a `context` option, they do nothing.

A paused conversation resumes only with a decision. Calling `call_model` on it without `approve_tool_calls` / `reject_tool_calls` sends nothing, and the response getters raise an error naming the pending calls. A HITL pause also resumes when `input` carries a `function_call_output` for a pending call.

## Cancellation, Timeouts, and Concurrency

```python
from openrouter_agent import CancelSignal

signal = CancelSignal()  # a plain asyncio.Event works too
result = call_model(
    client,
    {
        "model": model,
        "input": prompt,
        "tools": tools,
        "signal": signal,            # aborts the request, tools, and background tasks
        "tool_timeout_ms": 10_000,   # default deadline; a tool's own `timeout_ms` wins
        "tool_concurrency": {"round": 4, "background": 8},
    },
    {"timeout_ms": 60_000},          # per model request
)
```

Tools run in parallel within a round; set `max_concurrency` on a tool to limit it. A deadline bounds how long the round waits, not the tool body: the model gets a `tool_timeout` error, `ctx["signal"]` fires, and a body that ignores it keeps running with its result discarded.

## Doom-Loop Detection

`"doom_loop": True` catches runs that repeat the same call or text without progress, and responds in steps: observe (2 repeats), block (3), stop (6). `steer` and `escalate` rungs are opt-in:

```python
"doom_loop": {
    "ladder": {"observe": 2, "steer": 3, "escalate": 4, "block": 5, "stop": 8},
    "escalation": {"model": "anthropic/claude-opus-4.5", "advisor": True},
}
```

Set `loop_key` on a tool to define what makes two calls identical (`loop_key=["command", "cwd"]` or a function), or `loop_key=False` for tools that legitimately repeat, such as pollers. The `DoomLoopDetected` hook can override each action.

## Tool Sets

`create_tool_set` declares which tools are active, statically or by predicate:

```python
from openrouter_agent import create_tool_set

tool_set = create_tool_set(tools=[list_orders, refund]).activate_when(
    "refund", lambda data: data["context"]["is_admin"]
)
snapshot = tool_set.resolve({"context": {"is_admin": False}})
result = call_model(client, {"model": model, "input": prompt, **snapshot["call_model"]})
```

`active_tools` also works on its own to send a subset of `tools`.

## Lifecycle Hooks

Pass a `HooksManager` (or an inline `{hook_name: [HookEntry(...)]}` dict of built-in hooks) via `hooks=` to observe or intervene in a run: `PreToolUse`, `PostToolUse`, `PostToolUseFailure`, `UserPromptSubmit`, `Stop`, `PermissionRequest`, `SessionStart`, `SessionEnd`, `PostModelCall`, and `DoomLoopDetected`. Handlers receive a validated payload dict and a `LifecycleHookContext` (`session_id`, `hook_name`, `cancel_event`).

```python
from openrouter_agent import HookEntry, HookName, HooksManager

hooks = HooksManager()
hooks.on(HookName.PreToolUse.value, HookEntry(handler=lambda payload, ctx: None, matcher="delete_file"))
hooks.on(HookName.SessionEnd.value, HookEntry(handler=lambda payload, ctx: print(payload["total_usage"])))

result = call_model(client, {"model": model, "input": prompt, "tools": tools, "hooks": hooks})
```

`SessionStart` fires once per run with a config summary; `SessionEnd` fires once with aggregated `total_usage` (summed across every `PostModelCall`) and is guaranteed to fire — and any pending async hook work drained — even when a no-tools stream raises. `PreToolUse` can block a call (`{"block": "reason"}`) or mutate its input (`{"mutated_input": {...}}`); `PermissionRequest` can pre-empt the approval gate with `{"decision": "allow" | "deny" | "ask_user"}`; `Stop` can force the loop to keep going past a `stop_when` hit with `{"force_resume": True, "append_prompt": "..."}`. A `HooksManager` instance is safe to share across concurrent `call_model` runs — session identity is threaded per emit, not stored as manager-level mutable state.

## Stop Conditions

The built-ins mirror the TypeScript package and OR together when provided as a list:

- `step_count_is(n)`
- `has_tool_call(name)`
- `max_tokens_used(n)`
- `max_cost(dollars)`
- `finish_reason_is(reason)`

Conditions are checked against completed tool rounds: `step_count_is(1)` stops after one round has run, and `step_count_is(0)` stops on the first response. Without `stop_when`, the loop runs until the model stops calling tools.

When a stop condition fires while the model is still emitting tool calls, `call_model` makes one more turn with `tool_choice="none"` by default (tools stay in the request so the prompt-cache prefix survives) so the run ends with a natural-language answer. `allow_final_response` tunes this: `True` or omitted appends `DEFAULT_FINAL_RESPONSE_DIRECTIVE` as a user message, a non-empty string replaces the wording, `""` appends nothing, and `False` disables the extra turn entirely.

## Format Compatibility

Use `from_claude_messages` / `to_claude_message` for Anthropic-style messages and `from_chat_messages` / `to_chat_message` for OpenAI Chat-style messages. Content that cannot be represented directly is carried as `unsupported_content` instead of being silently discarded.

## Development

```bash
uv sync --frozen --all-extras

uv run pytest tests/unit -q              # deterministic suite
uv run pytest tests/unit --cov           # with coverage
uv run mypy src tests                    # types, tests included
uv run ruff check . && uv run ruff format --check .
```

`tests/e2e/` runs against the live OpenRouter API and skips cleanly without
`OPENROUTER_API_KEY`:

```bash
OPENROUTER_API_KEY=sk-or-... uv run pytest tests/e2e -q
```

Tests share fixtures from `tests/_fixtures.py` — `make_response`,
`function_call_item`, `text_response`, `tool_call_response`, `QueuedClient`,
`MemoryStateAccessor`. Use them instead of hand-rolling a fake client:
`make_response` populates every field the real Responses API returns, so a stub
cannot be more permissive than production.

CI runs the suite on Python 3.10, 3.11, and 3.13, type-checks `src` and `tests`,
enforces a coverage floor, and verifies the built wheel imports in isolation.
Because this package is a port, tests are held to upstream behavior — see the
Test Parity section of `.upstreamer/upstreamer.md` and [PORTING.md](PORTING.md).

## Parity Notes

This is a faithful Python port of the `@openrouter/agent` public surface, with Python-native names (`call_model`, `server_tool`, `get_text_stream`) and Pydantic v2 schemas in place of Zod. Runtime behavior is preserved where the Python SDK exposes matching Responses API types. Static type inference is necessarily looser than TypeScript conditional types; the package ships `py.typed`, `Protocol`/dataclass aliases, and clear runtime validation rather than pretending to reproduce TypeScript tuple inference exactly.
