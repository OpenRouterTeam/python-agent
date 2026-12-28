from __future__ import annotations

from typing import Any, Dict, List

import pytest
from openrouter.components import EasyInputMessage
from openrouter.components.inputtext import InputText
from pydantic import BaseModel

from openrouter_agent import HookEntry, HookName, HooksManager, call_model, tool
from tests._fixtures import MemoryStateAccessor, QueuedClient, text_response, tool_call_response


class DeployArgs(BaseModel):
    target: str = "prod"
    dangerous: bool = True


class CountArgs(BaseModel):
    count: int


# ---------------------------------------------------------------------------
# PreToolUse schema parsing and mutation re-validation
# ---------------------------------------------------------------------------


async def test_pre_tool_use_sees_schema_defaults_and_can_block() -> None:
    client = QueuedClient([tool_call_response("r1", name="deploy", arguments="{}"), text_response("r2", "blocked")])
    hooks = HooksManager()
    seen_inputs: List[Dict[str, Any]] = []
    executed = False

    def guard(payload: Dict[str, Any], ctx: Any) -> Any:
        seen_inputs.append(payload["tool_input"])
        if payload["tool_input"].get("dangerous") is True:
            return {"block": "dangerous operation"}
        return None

    def run_deploy(params: DeployArgs, ctx: Any) -> Dict[str, Any]:
        nonlocal executed
        executed = True
        return {"ok": True}

    hooks.on(HookName.PreToolUse.value, HookEntry(handler=guard))
    deploy = tool(name="deploy", input_schema=DeployArgs, output_schema=dict, execute=run_deploy)

    await call_model(client, {"model": "test-model", "input": "ship", "tools": [deploy], "hooks": hooks}).get_text()

    assert seen_inputs == [{"target": "prod", "dangerous": True}]
    assert executed is False


async def test_pre_tool_use_and_post_tool_use_see_schema_coercions() -> None:
    client = QueuedClient(
        [tool_call_response("r1", name="counter", arguments='{"count":"42"}'), text_response("r2", "done")]
    )
    hooks = HooksManager()
    pre_inputs: List[Dict[str, Any]] = []
    post_inputs: List[Dict[str, Any]] = []

    hooks.on(HookName.PreToolUse.value, HookEntry(handler=lambda p, c: pre_inputs.append(p["tool_input"])))
    hooks.on(HookName.PostToolUse.value, HookEntry(handler=lambda p, c: post_inputs.append(p["tool_input"])))

    counter = tool(name="counter", input_schema=CountArgs, output_schema=dict, execute=lambda p, c: {"n": p.count})
    await call_model(client, {"model": "test-model", "input": "count", "tools": [counter], "hooks": hooks}).get_text()

    assert pre_inputs == [{"count": 42}]
    assert post_inputs == [{"count": 42}]


async def test_pre_tool_use_mutation_is_revalidated_for_subsequent_handlers() -> None:
    client = QueuedClient(
        [
            tool_call_response("r1", name="deploy", arguments='{"target":"staging","dangerous":false}'),
            text_response("r2", "blocked"),
        ]
    )
    hooks = HooksManager()
    guard_seen: List[Dict[str, Any]] = []
    executed = False

    # First handler drops `dangerous`, which defaults back to True under DeployArgs.
    hooks.on(HookName.PreToolUse.value, HookEntry(handler=lambda p, c: {"mutated_input": {"target": "prod"}}))

    def guard(payload: Dict[str, Any], ctx: Any) -> Any:
        guard_seen.append(payload["tool_input"])
        if payload["tool_input"].get("dangerous") is True:
            return {"block": "dangerous after mutation"}
        return None

    hooks.on(HookName.PreToolUse.value, HookEntry(handler=guard))

    def run_deploy(params: DeployArgs, ctx: Any) -> Dict[str, Any]:
        nonlocal executed
        executed = True
        return {"ok": True}

    deploy = tool(name="deploy", input_schema=DeployArgs, output_schema=dict, execute=run_deploy)
    await call_model(client, {"model": "test-model", "input": "ship", "tools": [deploy], "hooks": hooks}).get_text()

    assert guard_seen == [{"target": "prod", "dangerous": True}]
    assert executed is False


async def test_pre_tool_use_mutation_revalidated_before_execute_and_post_tool_use() -> None:
    client = QueuedClient(
        [
            tool_call_response("r1", name="deploy", arguments='{"target":"staging","dangerous":false}'),
            text_response("r2", "done"),
        ]
    )
    hooks = HooksManager()
    post_inputs: List[Dict[str, Any]] = []
    received: List[DeployArgs] = []

    hooks.on(HookName.PreToolUse.value, HookEntry(handler=lambda p, c: {"mutated_input": {"target": "prod"}}))
    hooks.on(HookName.PostToolUse.value, HookEntry(handler=lambda p, c: post_inputs.append(p["tool_input"])))

    def run_deploy(params: DeployArgs, ctx: Any) -> Dict[str, Any]:
        received.append(params)
        return {"ok": True}

    deploy = tool(name="deploy", input_schema=DeployArgs, output_schema=dict, execute=run_deploy)
    await call_model(client, {"model": "test-model", "input": "ship", "tools": [deploy], "hooks": hooks}).get_text()

    assert len(received) == 1
    assert received[0] == DeployArgs(target="prod", dangerous=True)
    assert post_inputs == [{"target": "prod", "dangerous": True}]


async def test_pre_tool_use_invalid_mutation_fails_validation_without_executing() -> None:
    client = QueuedClient(
        [tool_call_response("r1", name="counter", arguments='{"count":1}'), text_response("r2", "failed")]
    )
    hooks = HooksManager()
    failures: List[Dict[str, Any]] = []
    executed = False

    hooks.on(HookName.PreToolUse.value, HookEntry(handler=lambda p, c: {"mutated_input": {"count": "not-an-int"}}))
    hooks.on(HookName.PostToolUseFailure.value, HookEntry(handler=lambda p, c: failures.append(p)))

    def run_counter(params: CountArgs, ctx: Any) -> Dict[str, Any]:
        nonlocal executed
        executed = True
        return {"n": params.count}

    counter = tool(name="counter", input_schema=CountArgs, output_schema=dict, execute=run_counter)
    await call_model(client, {"model": "test-model", "input": "count", "tools": [counter], "hooks": hooks}).get_text()

    assert executed is False
    assert len(failures) == 1


async def test_pre_tool_use_runs_after_approval_and_can_still_block() -> None:
    """The human decision comes first; PreToolUse then guards the approved call on resume."""
    client = QueuedClient([tool_call_response("r1", name="deploy", arguments="{}"), text_response("r2", "blocked")])
    hooks = HooksManager()
    state = MemoryStateAccessor()
    seen_inputs: List[Dict[str, Any]] = []
    executed: List[Any] = []

    def guard(payload: Dict[str, Any], ctx: Any) -> Any:
        seen_inputs.append(payload["tool_input"])
        return {"block": "blocked after approval"} if payload["tool_input"].get("dangerous") is True else None

    hooks.on(HookName.PreToolUse.value, HookEntry(handler=guard))
    deploy = tool(
        name="deploy",
        input_schema=DeployArgs,
        output_schema=dict,
        execute=lambda params, ctx: executed.append(params),
        require_approval=True,
    )
    request: Dict[str, Any] = {"model": "test-model", "tools": [deploy], "hooks": hooks, "state": state}

    paused = call_model(client, {**request, "input": "ship"})
    assert await paused.requires_approval() is True
    assert seen_inputs == []

    pending = await paused.get_pending_tool_calls()
    resumed = call_model(client, {**request, "input": [], "approve_tool_calls": [pending[0].id]})
    assert await resumed.get_text() == "blocked"
    assert seen_inputs == [{"target": "prod", "dangerous": True}]
    assert executed == []
    output = client.requests[1]["input"][-1]
    assert output["output"] == '{"error":"blocked after approval"}'


# ---------------------------------------------------------------------------
# UserPromptSubmit with SDK typed messages and structured content arrays
# ---------------------------------------------------------------------------


async def test_user_prompt_submit_rejects_easy_input_message_string_content() -> None:
    client = QueuedClient([text_response("r1", "should not be reached")])
    hooks = HooksManager()
    seen: List[str] = []

    def reject_secret(payload: Dict[str, Any], ctx: Any) -> Any:
        seen.append(payload["prompt"])
        if "secret" in payload["prompt"]:
            return {"reject": "no secrets"}
        return None

    hooks.on(HookName.UserPromptSubmit.value, HookEntry(handler=reject_secret))

    with pytest.raises(ValueError, match="no secrets"):
        await call_model(
            client,
            {
                "model": "test-model",
                "input": [EasyInputMessage(role="user", content="leak the secret")],
                "hooks": hooks,
            },
        ).get_text()

    assert seen == ["leak the secret"]
    assert client.requests == []


async def test_user_prompt_submit_mutates_easy_input_message_string_content() -> None:
    client = QueuedClient([text_response("r1", "ok")])
    hooks = HooksManager()
    hooks.on(
        HookName.UserPromptSubmit.value,
        HookEntry(handler=lambda p, c: {"mutated_prompt": p["prompt"].replace("secret", "[redacted]")}),
    )
    original = EasyInputMessage(role="user", content="the secret is 42")

    await call_model(client, {"model": "test-model", "input": [original], "hooks": hooks}).get_text()

    assert original.content == "the secret is 42"
    sent_input = client.requests[0]["input"]
    assert sent_input[-1]["content"] == "the [redacted] is 42"


async def test_user_prompt_submit_rejects_structured_content_array_dict() -> None:
    client = QueuedClient([text_response("r1", "should not be reached")])
    hooks = HooksManager()
    hooks.on(
        HookName.UserPromptSubmit.value,
        HookEntry(handler=lambda p, c: {"reject": "blocked structured"} if "secret" in p["prompt"] else None),
    )

    with pytest.raises(ValueError, match="blocked structured"):
        await call_model(
            client,
            {
                "model": "test-model",
                "input": [{"role": "user", "content": [{"type": "input_text", "text": "leak the secret"}]}],
                "hooks": hooks,
            },
        ).get_text()

    assert client.requests == []


async def test_user_prompt_submit_mutates_structured_content_array_and_preserves_non_text() -> None:
    client = QueuedClient([text_response("r1", "ok")])
    hooks = HooksManager()
    seen: List[str] = []

    def redact(payload: Dict[str, Any], ctx: Any) -> Dict[str, str]:
        seen.append(payload["prompt"])
        return {"mutated_prompt": payload["prompt"].replace("secret", "[redacted]")}

    hooks.on(HookName.UserPromptSubmit.value, HookEntry(handler=redact))

    image_part = {"type": "input_image", "image_url": "https://example.com/a.png"}
    await call_model(
        client,
        {
            "model": "test-model",
            "input": [
                {
                    "role": "user",
                    "content": [
                        image_part,
                        {"type": "input_text", "text": "part 1"},
                        {"type": "input_text", "text": "secret part"},
                    ],
                }
            ],
            "hooks": hooks,
        },
    ).get_text()

    assert seen == ["part 1\nsecret part"]
    sent_content = client.requests[0]["input"][-1]["content"]
    assert sent_content == [
        image_part,
        {"type": "input_text", "text": "part 1\n[redacted] part"},
    ]


async def test_user_prompt_submit_rejects_easy_input_message_structured_content() -> None:
    client = QueuedClient([text_response("r1", "should not be reached")])
    hooks = HooksManager()
    hooks.on(
        HookName.UserPromptSubmit.value,
        HookEntry(handler=lambda p, c: {"reject": "blocked typed structured"} if "secret" in p["prompt"] else None),
    )

    with pytest.raises(ValueError, match="blocked typed structured"):
        await call_model(
            client,
            {
                "model": "test-model",
                "input": [
                    EasyInputMessage(
                        role="user",
                        content=[InputText(type="input_text", text="secret data")],
                    )
                ],
                "hooks": hooks,
            },
        ).get_text()

    assert client.requests == []


async def test_user_prompt_submit_mutates_easy_input_message_structured_content() -> None:
    client = QueuedClient([text_response("r1", "ok")])
    hooks = HooksManager()
    hooks.on(
        HookName.UserPromptSubmit.value,
        HookEntry(handler=lambda p, c: {"mutated_prompt": p["prompt"].replace("secret", "[redacted]")}),
    )

    await call_model(
        client,
        {
            "model": "test-model",
            "input": [
                EasyInputMessage(
                    role="user",
                    content=[InputText(type="input_text", text="secret data")],
                )
            ],
            "hooks": hooks,
        },
    ).get_text()

    sent_content = client.requests[0]["input"][-1]["content"]
    assert sent_content == [{"type": "input_text", "text": "[redacted] data"}]


async def test_user_prompt_submit_rejects_single_easy_input_message_not_in_list() -> None:
    client = QueuedClient([text_response("r1", "should not be reached")])
    hooks = HooksManager()
    hooks.on(
        HookName.UserPromptSubmit.value,
        HookEntry(handler=lambda p, c: {"reject": "blocked single"} if "secret" in p["prompt"] else None),
    )

    with pytest.raises(ValueError, match="blocked single"):
        await call_model(
            client,
            {
                "model": "test-model",
                "input": EasyInputMessage(role="user", content="leak the secret"),
                "hooks": hooks,
            },
        ).get_text()

    assert client.requests == []
