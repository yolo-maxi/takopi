"""Tests for the Cursor Agent schema."""

from __future__ import annotations

from pathlib import Path

import pytest

from takopi.schemas import cursor as cursor_schema


def _fixture_path(name: str) -> Path:
    return Path(__file__).parent / "fixtures" / name


def _decode_fixture(name: str) -> list[str]:
    """Decode all lines in a fixture and return any errors."""
    path = _fixture_path(name)
    errors: list[str] = []

    for lineno, line in enumerate(path.read_bytes().splitlines(), 1):
        if not line.strip():
            continue
        try:
            decoded = cursor_schema.decode_stream_json_line(line)
        except Exception as exc:
            errors.append(f"line {lineno}: {exc.__class__.__name__}: {exc}")
            continue

        _ = decoded

    return errors


@pytest.mark.parametrize(
    "fixture",
    [
        "cursor_stream_json_session.jsonl",
    ],
)
def test_cursor_schema_parses_fixture(fixture: str) -> None:
    """Test that the cursor schema can parse the fixture file."""
    errors = _decode_fixture(fixture)

    assert not errors, f"{fixture} had {len(errors)} errors: " + "; ".join(errors[:5])


def test_cursor_schema_decodes_system_init() -> None:
    """Test decoding system init event."""
    line = b'{"type":"system","subtype":"init","session_id":"test-123","model":"test-model","cwd":"/test","apiKeySource":"login"}'
    event = cursor_schema.decode_stream_json_line(line)

    assert isinstance(event, cursor_schema.StreamSystemMessage)
    assert event.subtype == "init"
    assert event.session_id == "test-123"
    assert event.model == "test-model"


def test_cursor_schema_decodes_tool_call_started() -> None:
    """Test decoding tool_call started event."""
    line = b'{"type":"tool_call","subtype":"started","call_id":"tool-1","tool_call":{"bashToolCall":{"args":{"command":"ls"}}}}'
    event = cursor_schema.decode_stream_json_line(line)

    assert isinstance(event, cursor_schema.ToolCallEvent)
    assert event.subtype == "started"
    assert event.call_id == "tool-1"
    assert "bashToolCall" in event.tool_call


def test_cursor_schema_decodes_tool_call_completed() -> None:
    """Test decoding tool_call completed event."""
    line = b'{"type":"tool_call","subtype":"completed","call_id":"tool-1","tool_call":{"bashToolCall":{"args":{"command":"ls"},"result":{"success":"file1\\nfile2"}}}}'
    event = cursor_schema.decode_stream_json_line(line)

    assert isinstance(event, cursor_schema.ToolCallEvent)
    assert event.subtype == "completed"
    assert event.call_id == "tool-1"


def test_cursor_schema_decodes_thinking_delta() -> None:
    """Test decoding thinking delta event."""
    line = b'{"type":"thinking","subtype":"delta","text":"thinking about...","session_id":"test"}'
    event = cursor_schema.decode_stream_json_line(line)

    assert isinstance(event, cursor_schema.ThinkingDeltaEvent)
    assert event.subtype == "delta"
    assert event.text == "thinking about..."


def test_cursor_schema_decodes_thinking_completed() -> None:
    """Test decoding thinking completed event."""
    line = b'{"type":"thinking","subtype":"completed","session_id":"test"}'
    event = cursor_schema.decode_stream_json_line(line)

    assert isinstance(event, cursor_schema.ThinkingDeltaEvent)
    assert event.subtype == "completed"


def test_cursor_schema_decodes_result() -> None:
    """Test decoding result event."""
    line = b'{"type":"result","subtype":"success","session_id":"test-123","duration_ms":1000,"duration_api_ms":1000,"is_error":false,"num_turns":1,"result":"Done!"}'
    event = cursor_schema.decode_stream_json_line(line)

    assert isinstance(event, cursor_schema.StreamResultMessage)
    assert event.subtype == "success"
    assert event.is_error is False
    assert event.result == "Done!"


def test_cursor_schema_decodes_assistant_message() -> None:
    """Test decoding assistant message event."""
    line = b'{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"Hello!"}],"model":"test"},"session_id":"test"}'
    event = cursor_schema.decode_stream_json_line(line)

    assert isinstance(event, cursor_schema.StreamAssistantMessage)
    assert event.message.role == "assistant"
    assert len(event.message.content) == 1
