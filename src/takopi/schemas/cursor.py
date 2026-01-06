"""Msgspec models and decoder for Cursor Agent stream-json output.

Cursor Agent uses a format similar to Claude Code but with additional
event types like tool_call events for tool execution, and some fields
that are optional in cursor but required in claude.
"""

from __future__ import annotations

from typing import Any, Literal, TypeAlias

import msgspec

# Re-export common types from the claude schema that work as-is
from .claude import (
    StreamContentBlock,
    StreamControlCancelRequest,
    StreamControlRequest,
    StreamControlResponse,
    StreamEventMessage,
    StreamSystemMessage,
    StreamTextBlock,
    StreamThinkingBlock,
    StreamToolResultBlock,
    StreamToolUseBlock,
    StreamUserMessage,
    StreamUserMessageBody,
)


# Cursor-specific: assistant message body (model is optional)
class CursorAssistantMessageBody(msgspec.Struct, forbid_unknown_fields=False):
    """Assistant message body with optional model field (cursor-specific)."""

    role: Literal["assistant"]
    content: list[StreamContentBlock]
    model: str | None = None  # Optional in cursor, required in claude
    error: str | None = None


# Cursor-specific: assistant message
class CursorAssistantMessage(
    msgspec.Struct, tag="assistant", tag_field="type", forbid_unknown_fields=False
):
    """Assistant message (cursor-specific with optional model)."""

    message: CursorAssistantMessageBody
    parent_tool_use_id: str | None = None
    uuid: str | None = None
    session_id: str | None = None


# Cursor-specific: result message (num_turns is optional)
class CursorResultMessage(
    msgspec.Struct, tag="result", tag_field="type", forbid_unknown_fields=False
):
    """Result message (cursor-specific with optional num_turns)."""

    subtype: str
    duration_ms: int
    duration_api_ms: int
    is_error: bool
    session_id: str
    num_turns: int | None = None  # Optional in cursor, required in claude
    total_cost_usd: float | None = None
    usage: dict[str, Any] | None = None
    result: str | None = None
    structured_output: Any = None
    request_id: str | None = None


# Re-export with cursor names for compatibility
StreamAssistantMessage = CursorAssistantMessage
StreamAssistantMessageBody = CursorAssistantMessageBody
StreamResultMessage = CursorResultMessage


# Cursor-specific: tool_call events for tool execution
class ToolCallEvent(
    msgspec.Struct,
    tag="tool_call",
    tag_field="type",
    forbid_unknown_fields=False,
):
    """Tool call event (cursor-specific). Subtype indicates started/completed."""

    subtype: str  # "started" or "completed"
    call_id: str
    tool_call: dict[str, Any]
    model_call_id: str | None = None
    session_id: str | None = None
    timestamp_ms: int | None = None


# Cursor-specific: thinking delta events (streaming)
class ThinkingDeltaEvent(
    msgspec.Struct,
    tag="thinking",
    tag_field="type",
    forbid_unknown_fields=False,
):
    """Thinking delta event (cursor-specific streaming thinking)."""

    subtype: str  # "delta" or "completed"
    text: str | None = None
    session_id: str | None = None
    timestamp_ms: int | None = None


# All cursor message types
CursorStreamMessage: TypeAlias = (
    ToolCallEvent
    | ThinkingDeltaEvent
    | StreamUserMessage
    | CursorAssistantMessage
    | StreamSystemMessage
    | CursorResultMessage
    | StreamEventMessage
    | StreamControlRequest
    | StreamControlResponse
    | StreamControlCancelRequest
)

# Single decoder for all cursor events
_DECODER = msgspec.json.Decoder(CursorStreamMessage)


def decode_stream_json_line(line: str | bytes) -> CursorStreamMessage:
    """Decode a cursor agent stream-json line."""
    return _DECODER.decode(line)


# Aliases for backwards compatibility with test code
ToolCallStarted = ToolCallEvent
ToolCallCompleted = ToolCallEvent
ThinkingDelta = ThinkingDeltaEvent


__all__ = [
    "CursorAssistantMessage",
    "CursorAssistantMessageBody",
    "CursorResultMessage",
    "CursorStreamMessage",
    "StreamAssistantMessage",
    "StreamAssistantMessageBody",
    "StreamContentBlock",
    "StreamControlCancelRequest",
    "StreamControlRequest",
    "StreamControlResponse",
    "StreamEventMessage",
    "StreamResultMessage",
    "StreamSystemMessage",
    "StreamTextBlock",
    "StreamThinkingBlock",
    "StreamToolResultBlock",
    "StreamToolUseBlock",
    "StreamUserMessage",
    "StreamUserMessageBody",
    "ThinkingDelta",
    "ThinkingDeltaEvent",
    "ToolCallCompleted",
    "ToolCallEvent",
    "ToolCallStarted",
    "decode_stream_json_line",
]
