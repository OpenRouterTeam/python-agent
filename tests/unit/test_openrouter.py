"""Port of upstream `openrouter.test.ts`.

User-agent cases live in `test_user_agent.py`. Python has no `_options`: the generated SDK keeps
its settings, hooks included, on `sdk_configuration`.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from openrouter import OpenRouter as SDKOpenRouter
from openrouter._hooks import SDKHooks
from openrouter_agent import ModelResult, OpenRouter

REQUEST = {"model": "openai/gpt-4o", "input": "Hello"}


@pytest.fixture(autouse=True)
def _no_client_finalizer(monkeypatch: pytest.MonkeyPatch) -> None:
    """The SDK closes a collected client with `asyncio.run`, which replaces the current event
    loop whenever the garbage collector happens to run and breaks unrelated async tests."""
    monkeypatch.setattr("openrouter.sdk.close_clients", lambda *args: None)


class BeforeRequest:
    def before_request(self, ctx: Any, request: httpx.Request) -> httpx.Request:
        return request


class AfterSuccess:
    def after_success(self, ctx: Any, response: httpx.Response) -> httpx.Response:
        return response


class Combined(BeforeRequest, AfterSuccess):
    pass


def _active_hooks(client: OpenRouter) -> SDKHooks:
    """The hooks the SDK runs for this client's requests."""
    hooks = client.sdk_configuration.__dict__["_hooks"]
    assert isinstance(hooks, SDKHooks)
    return hooks


def test_instantiates_without_options() -> None:
    assert isinstance(OpenRouter(), SDKOpenRouter)


def test_instantiates_as_the_generated_client() -> None:
    client = OpenRouter(api_key="test-key")
    assert isinstance(client, OpenRouter)
    assert isinstance(client, SDKOpenRouter)
    assert isinstance(client.call_model(REQUEST), ModelResult)


def test_call_model_stays_bound_when_detached() -> None:
    client = OpenRouter(api_key="test-key")
    call_model = client.call_model
    result = call_model(REQUEST)
    assert isinstance(result, ModelResult)
    assert result.options["client"] is client


def test_passes_constructor_options_through() -> None:
    client = OpenRouter(api_key="test-key", server_url="https://custom.endpoint.com")
    assert client.sdk_configuration.server_url == "https://custom.endpoint.com"


async def test_transport_errors_reach_the_caller() -> None:
    """Upstream's user-agent case also pins that the transport's own error surfaces."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise RuntimeError("captured request")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as async_client:
        client = OpenRouter(api_key="test-key", server_url="https://mock.local", async_client=async_client)
        with pytest.raises(RuntimeError, match="captured request"):
            await client.call_model(REQUEST).get_text()


def test_has_sdk_hooks_by_default() -> None:
    assert _active_hooks(OpenRouter(api_key="test-key")).before_request_hooks == []


def test_uses_a_passed_sdk_hooks_instance_as_is() -> None:
    hooks, hook = SDKHooks(), BeforeRequest()
    hooks.register_before_request_hook(hook)
    active = _active_hooks(OpenRouter(api_key="test-key", hooks=hooks))
    assert active is hooks
    assert active.before_request_hooks == [hook]


def test_wraps_a_single_hook_object() -> None:
    hook = BeforeRequest()
    client = OpenRouter(api_key="test-key", user_agent="custom/1.0", hooks=hook)
    assert _active_hooks(client).before_request_hooks == [hook]
    assert client.sdk_configuration.user_agent == "custom/1.0"


def test_wraps_a_list_of_hook_objects() -> None:
    before, after = BeforeRequest(), AfterSuccess()
    active = _active_hooks(OpenRouter(api_key="test-key", hooks=[before, after]))
    assert active.before_request_hooks == [before]
    assert active.after_success_hooks == [after]


def test_registers_a_combined_hook_under_every_matching_slot() -> None:
    combined = Combined()
    active = _active_hooks(OpenRouter(api_key="test-key", hooks=combined))
    assert active.before_request_hooks == [combined]
    assert active.after_success_hooks == [combined]
    assert active.after_error_hooks == []
