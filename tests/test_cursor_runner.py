"""Tests for the Cursor Agent runner."""

from pathlib import Path

import pytest

from takopi.model import ActionEvent, CompletedEvent, ResumeToken, StartedEvent
from takopi.runners.cursor import (
    CursorRunner,
    CursorStreamState,
    ENGINE,
    translate_cursor_event,
)
from takopi.schemas import cursor as cursor_schema


def _load_fixture(
    name: str, *, session_id: str | None = None
) -> list[cursor_schema.CursorStreamMessage]:
    """Load and decode a JSONL fixture file."""
    path = Path(__file__).parent / "fixtures" / name
    events = []
    for line in path.read_bytes().splitlines():
        if not line.strip():
            continue
        try:
            event = cursor_schema.decode_stream_json_line(line)
            events.append(event)
        except Exception:
            # Skip lines that don't decode (e.g., non-JSON)
            continue

    if session_id is None:
        return events
    return [
        event for event in events if getattr(event, "session_id", None) == session_id
    ]


def test_cursor_resume_format_and_extract() -> None:
    """Test resume token formatting and extraction."""
    runner = CursorRunner(cursor_cmd="cursor-agent")
    token = ResumeToken(engine=ENGINE, value="test-session-id")

    # Test format_resume produces expected output
    assert runner.format_resume(token) == "`cursor-agent --resume test-session-id`"

    # Test extract_resume can parse it back
    assert runner.extract_resume("`cursor-agent --resume test-session-id`") == token

    # Test it handles various formats
    assert runner.extract_resume("cursor-agent --resume other-id") == ResumeToken(
        engine=ENGINE, value="other-id"
    )

    # Test it ignores other engines' resume lines
    assert runner.extract_resume("`claude --resume sid`") is None
    assert runner.extract_resume("`codex resume sid`") is None


def test_cursor_is_resume_line() -> None:
    """Test resume line detection."""
    runner = CursorRunner(cursor_cmd="cursor-agent")

    # Should match cursor-agent resume lines
    assert runner.is_resume_line("`cursor-agent --resume abc123`")
    assert runner.is_resume_line("cursor-agent --resume abc123")
    assert runner.is_resume_line("  cursor-agent --resume abc123  ")

    # Should not match other formats
    assert not runner.is_resume_line("`claude --resume abc123`")
    assert not runner.is_resume_line("`codex resume abc123`")
    assert not runner.is_resume_line("random text")


def test_translate_cursor_fixture() -> None:
    """Test translation of cursor agent events from fixture."""
    state = CursorStreamState()
    events: list = []

    for event in _load_fixture("cursor_stream_json_session.jsonl"):
        translated = translate_cursor_event(
            event,
            title="cursor",
            state=state,
            factory=state.factory,
        )
        events.extend(translated)

    # Should have a StartedEvent
    started_events = [evt for evt in events if isinstance(evt, StartedEvent)]
    assert len(started_events) == 1
    started = started_events[0]
    assert started.engine == ENGINE

    # Should have action events for tool calls
    action_events = [evt for evt in events if isinstance(evt, ActionEvent)]
    assert len(action_events) >= 1  # At least the ls tool call

    # Check for ls tool action
    ls_actions = [
        evt for evt in action_events
        if "ls" in evt.action.title.lower() or evt.action.detail.get("tool") == "ls"
    ]
    assert len(ls_actions) >= 1

    # Should have a CompletedEvent at the end
    completed_events = [evt for evt in events if isinstance(evt, CompletedEvent)]
    assert len(completed_events) == 1
    completed = completed_events[0]
    assert completed.ok is True
    assert completed.engine == ENGINE

    # Resume tokens should match
    assert completed.resume is not None
    assert completed.resume.engine == ENGINE
    assert completed.resume == started.resume


def test_translate_system_init_event() -> None:
    """Test that system init events produce StartedEvent."""
    state = CursorStreamState()

    # Simulate a system init event
    init_line = b'{"type":"system","subtype":"init","session_id":"test-123","model":"test-model","cwd":"/test"}'
    event = cursor_schema.decode_stream_json_line(init_line)

    translated = translate_cursor_event(
        event,
        title="cursor",
        state=state,
        factory=state.factory,
    )

    assert len(translated) == 1
    assert isinstance(translated[0], StartedEvent)
    assert translated[0].resume.engine == ENGINE
    assert translated[0].resume.value == "test-123"


def test_translate_result_event() -> None:
    """Test that result events produce CompletedEvent."""
    state = CursorStreamState()

    # First emit a system init to set up session
    init_line = b'{"type":"system","subtype":"init","session_id":"test-123","model":"test-model"}'
    init_event = cursor_schema.decode_stream_json_line(init_line)
    translate_cursor_event(
        init_event,
        title="cursor",
        state=state,
        factory=state.factory,
    )

    # Now test result event
    result_line = b'{"type":"result","subtype":"success","session_id":"test-123","duration_ms":1000,"duration_api_ms":1000,"is_error":false,"num_turns":1,"result":"Test completed"}'
    event = cursor_schema.decode_stream_json_line(result_line)

    translated = translate_cursor_event(
        event,
        title="cursor",
        state=state,
        factory=state.factory,
    )

    assert len(translated) == 1
    assert isinstance(translated[0], CompletedEvent)
    assert translated[0].ok is True
    assert translated[0].answer == "Test completed"
    assert translated[0].resume.engine == ENGINE


def test_translate_tool_call_events() -> None:
    """Test that tool_call events produce ActionEvents."""
    state = CursorStreamState()

    # Tool call started
    started_line = b'{"type":"tool_call","subtype":"started","call_id":"tool-1","tool_call":{"bashToolCall":{"args":{"command":"echo hello"}}},"session_id":"test"}'
    started_event = cursor_schema.decode_stream_json_line(started_line)

    translated = translate_cursor_event(
        started_event,
        title="cursor",
        state=state,
        factory=state.factory,
    )

    assert len(translated) == 1
    assert isinstance(translated[0], ActionEvent)
    assert translated[0].phase == "started"
    assert translated[0].action.kind == "command"
    assert "echo hello" in translated[0].action.title

    # Tool call completed
    completed_line = b'{"type":"tool_call","subtype":"completed","call_id":"tool-1","tool_call":{"bashToolCall":{"args":{"command":"echo hello"},"result":{"success":"hello"}}},"session_id":"test"}'
    completed_event = cursor_schema.decode_stream_json_line(completed_line)

    translated = translate_cursor_event(
        completed_event,
        title="cursor",
        state=state,
        factory=state.factory,
    )

    assert len(translated) == 1
    assert isinstance(translated[0], ActionEvent)
    assert translated[0].phase == "completed"
    assert translated[0].ok is True


def test_thinking_delta_events_ignored() -> None:
    """Test that thinking delta events are silently ignored."""
    state = CursorStreamState()

    # Thinking delta
    delta_line = b'{"type":"thinking","subtype":"delta","text":"thinking...","session_id":"test"}'
    event = cursor_schema.decode_stream_json_line(delta_line)

    translated = translate_cursor_event(
        event,
        title="cursor",
        state=state,
        factory=state.factory,
    )

    assert translated == []

    # Thinking completed
    completed_line = b'{"type":"thinking","subtype":"completed","session_id":"test"}'
    event = cursor_schema.decode_stream_json_line(completed_line)

    translated = translate_cursor_event(
        event,
        title="cursor",
        state=state,
        factory=state.factory,
    )

    assert translated == []


def test_cursor_runner_build_args() -> None:
    """Test command line argument building."""
    runner = CursorRunner(
        cursor_cmd="cursor-agent",
        model="test-model",
        force_allow=True,
        sandbox_disabled=True,
        approve_mcps=True,
    )

    args = runner._build_args("test prompt", None)

    assert "--print" in args
    assert "--output-format" in args
    assert "stream-json" in args
    assert "--model" in args
    assert "test-model" in args
    assert "--force" in args
    assert "--sandbox" in args
    assert "disabled" in args
    assert "--approve-mcps" in args
    assert "test prompt" in args


def test_cursor_runner_build_args_with_resume() -> None:
    """Test command line argument building with resume token."""
    runner = CursorRunner(cursor_cmd="cursor-agent")
    token = ResumeToken(engine=ENGINE, value="session-123")

    args = runner._build_args("test prompt", token)

    assert "--resume" in args
    assert "session-123" in args
