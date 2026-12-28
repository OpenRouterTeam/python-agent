"""Port of upstream `assistant-message-images.test.ts`.

These pin the generated SDK's model, which `to_chat_message` callers receive. Upstream's
snake-to-camel case is not ported: the Python SDK uses the wire names as field names.
"""

from __future__ import annotations

from typing import Any, Dict, List

from openrouter.components import ChatAssistantMessage


def _message(*urls: str) -> Dict[str, Any]:
    images: List[Dict[str, Any]] = [{"image_url": {"url": url}} for url in urls]
    return {"role": "assistant", "content": "Here you go", "images": images}


def test_preserves_images_when_parsing() -> None:
    parsed = ChatAssistantMessage.model_validate(_message("https://example.com/a.png"))
    assert parsed.images is not None
    assert [image.image_url.url for image in parsed.images] == ["https://example.com/a.png"]


def test_handles_multiple_images_in_order() -> None:
    parsed = ChatAssistantMessage.model_validate(_message("https://example.com/1.png", "https://example.com/2.png"))
    assert parsed.images is not None
    assert [image.image_url.url for image in parsed.images] == [
        "https://example.com/1.png",
        "https://example.com/2.png",
    ]


def test_handles_a_message_without_images() -> None:
    parsed = ChatAssistantMessage.model_validate({"role": "assistant", "content": "Just text"})
    assert parsed.images is None
    assert "images" not in parsed.model_dump()


def test_serializes_images_with_the_wire_name() -> None:
    message = _message("https://example.com/a.png")
    assert ChatAssistantMessage.model_validate(message).model_dump(by_alias=True)["images"] == message["images"]
