from __future__ import annotations

from typing import Any, Mapping

from .claude_constants import ClaudeContentBlockType, NonClaudeMessageRole

_NON_CLAUDE_ROLES = {role.value for role in NonClaudeMessageRole}


def _is_claude_specific_block(block: Any) -> bool:
    if not isinstance(block, Mapping):
        return False
    block_type = block.get("type")
    if block_type == ClaudeContentBlockType.ToolResult:
        return True
    if block_type == ClaudeContentBlockType.Image:
        return isinstance(block.get("source"), Mapping)
    if block_type == ClaudeContentBlockType.ToolUse:
        return isinstance(block.get("id"), str)
    return False


def is_claude_style_messages(value: Any) -> bool:
    """Detect Claude-format messages by structure.

    True only when a message carries a Claude-specific content block. Plain-text
    conversations are ambiguous between formats, so they return False.
    """
    if not isinstance(value, (list, tuple)):
        return False
    for message in value:
        # Claude messages have a role and no top-level "type".
        if not isinstance(message, Mapping) or "role" not in message or "type" in message:
            continue
        role = message["role"]
        if isinstance(role, str) and role in _NON_CLAUDE_ROLES:
            return False
        content = message.get("content")
        if isinstance(content, (list, tuple)) and any(_is_claude_specific_block(block) for block in content):
            return True
    return False
