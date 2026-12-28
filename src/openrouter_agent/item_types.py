from __future__ import annotations

from typing import Any, Dict

AssistantMessageItem = Dict[str, Any]
CallFileSearchItem = Dict[str, Any]
CallFunctionToolItem = Dict[str, Any]
CallImageGenerationItem = Dict[str, Any]
CallWebSearchItem = Dict[str, Any]
DeveloperMessageItem = Dict[str, Any]
ErrorItem = Dict[str, Any]
FunctionProgressItem = Dict[str, Any]
FunctionResultItem = Dict[str, Any]
Item = Dict[str, Any]
#: Id-less input messages, as built by `from_chat_messages` / `from_claude_messages`.
#: Distinct from `AssistantMessageItem`, which the model produces with an id.
NewAssistantMessageItem = Dict[str, Any]
NewDeveloperMessageItem = Dict[str, Any]
NewSystemMessageItem = Dict[str, Any]
NewUserMessageItem = Dict[str, Any]
ReasoningItem = Dict[str, Any]
SystemMessageItem = Dict[str, Any]
UserMessageItem = Dict[str, Any]
