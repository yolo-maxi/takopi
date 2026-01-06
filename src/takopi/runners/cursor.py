"""Cursor Agent runner for Takopi.

Cursor Agent (cursor-agent) uses a format similar to Claude Code with some
additional event types for tool calls and thinking deltas.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import msgspec

from ..backends import EngineBackend, EngineConfig
from ..events import EventFactory
from ..logging import get_logger
from ..model import Action, ActionKind, EngineId, ResumeToken, TakopiEvent
from ..runner import JsonlSubprocessRunner, ResumeTokenMixin, Runner
from ..schemas import cursor as cursor_schema

logger = get_logger(__name__)

ENGINE: EngineId = EngineId("cursor")

# Cursor Agent resume format: `cursor-agent --resume <session_id>`
_RESUME_RE = re.compile(
    r"(?im)^\s*`?cursor-agent\s+--resume\s+(?P<token>[^`\s]+)`?\s*$"
)


@dataclass(slots=True)
class CursorStreamState:
    """Stream state for Cursor Agent runs."""

    factory: EventFactory = field(default_factory=lambda: EventFactory(ENGINE))
    pending_actions: dict[str, Action] = field(default_factory=dict)
    last_assistant_text: str | None = None
    note_seq: int = 0


def _extract_tool_info(tool_call: dict[str, Any]) -> tuple[ActionKind, str, dict[str, Any]]:
    """Extract tool kind, title, and detail from cursor's tool_call structure."""
    # Cursor uses camelCase tool names like lsToolCall, bashToolCall, etc.
    for key, value in tool_call.items():
        if key.endswith("ToolCall") and isinstance(value, dict):
            tool_name = key.replace("ToolCall", "")
            args = value.get("args", {})
            result = value.get("result")

            # Map tool names to kinds
            kind: ActionKind = "tool"
            title = tool_name

            if tool_name.lower() in ("bash", "shell"):
                kind = "command"
                command = args.get("command", "")
                title = command[:80] if command else tool_name
            elif tool_name.lower() in ("edit", "write", "multiedit"):
                kind = "file_change"
                path = args.get("path", args.get("file_path", ""))
                title = path if path else tool_name
            elif tool_name.lower() == "read":
                path = args.get("path", args.get("file_path", ""))
                title = f"read: {path}" if path else "read"
            elif tool_name.lower() == "ls":
                path = args.get("path", "")
                title = f"ls: {path}" if path else "ls"
            elif tool_name.lower() in ("glob", "grep"):
                pattern = args.get("pattern", "")
                title = f"{tool_name}: {pattern}" if pattern else tool_name
            elif tool_name.lower() in ("websearch", "webfetch"):
                kind = "web_search"
                query = args.get("query", args.get("url", ""))
                title = query if query else tool_name

            detail: dict[str, Any] = {"tool": tool_name, "args": args}
            if result is not None:
                detail["result"] = result

            return kind, title, detail

    # Fallback for unknown structure
    return "tool", "tool", {"raw": tool_call}


def translate_cursor_event(
    event: cursor_schema.CursorStreamMessage,
    *,
    title: str,
    state: CursorStreamState,
    factory: EventFactory,
) -> list[TakopiEvent]:
    """Translate Cursor Agent events to Takopi events."""

    # Handle all event types
    match event:
        # Cursor-specific: tool call events
        case cursor_schema.ToolCallEvent(
            subtype="started",
            call_id=call_id,
            tool_call=tool_call,
        ):
            kind, tool_title, detail = _extract_tool_info(tool_call)
            action = Action(
                id=call_id,
                kind=kind,
                title=tool_title,
                detail=detail,
            )
            state.pending_actions[call_id] = action
            return [
                factory.action_started(
                    action_id=call_id,
                    kind=kind,
                    title=tool_title,
                    detail=detail,
                )
            ]

        case cursor_schema.ToolCallEvent(
            subtype="completed",
            call_id=call_id,
            tool_call=tool_call,
        ):
            action = state.pending_actions.pop(call_id, None)
            kind, tool_title, detail = _extract_tool_info(tool_call)

            if action is not None:
                # Use stored action info but update with result
                kind = action.kind
                tool_title = action.title
                detail = {**action.detail, **detail}

            # Check if there was an error in the result
            ok = True
            tool_keys = list(tool_call.keys())
            if tool_keys:
                result = tool_call.get(tool_keys[0], {}).get("result", {})
                if isinstance(result, dict):
                    ok = "error" not in result and "failure" not in result

            return [
                factory.action_completed(
                    action_id=call_id,
                    kind=kind,
                    title=tool_title,
                    ok=ok,
                    detail=detail,
                )
            ]

        # Cursor-specific: thinking delta events (ignore streaming)
        case cursor_schema.ThinkingDeltaEvent():
            return []

        # System init event - handle directly to get correct engine ID
        case cursor_schema.StreamSystemMessage(subtype="init", session_id=session_id):
            if not session_id:
                return []
            model = getattr(event, "model", None)
            event_title = str(model) if isinstance(model, str) and model else title
            token = ResumeToken(engine=ENGINE, value=session_id)

            meta: dict[str, Any] = {}
            for key in ("cwd", "tools", "permissionMode", "apiKeySource", "mcp_servers"):
                value = getattr(event, key, None)
                if value is not None:
                    meta[key] = value

            return [factory.started(token, title=event_title, meta=meta or None)]

        # Result event - handle directly to get correct engine ID
        case cursor_schema.CursorResultMessage(
            session_id=session_id,
            is_error=is_error,
            result=result_text,
        ):
            ok = not is_error
            answer = result_text or ""
            if ok and not answer and state.last_assistant_text:
                answer = state.last_assistant_text

            resume = ResumeToken(engine=ENGINE, value=session_id) if session_id else None

            error = None
            if is_error:
                subtype = getattr(event, "subtype", None)
                if isinstance(result_text, str) and result_text:
                    error = result_text
                elif subtype:
                    error = f"cursor-agent failed ({subtype})"
                else:
                    error = "cursor-agent failed"

            usage: dict[str, Any] = {}
            for key in ("total_cost_usd", "duration_ms", "duration_api_ms", "num_turns"):
                value = getattr(event, key, None)
                if value is not None:
                    usage[key] = value
            if hasattr(event, "usage") and event.usage is not None:
                usage["usage"] = event.usage

            return [
                factory.completed(
                    ok=ok,
                    answer=answer,
                    resume=resume,
                    error=error,
                    usage=usage or None,
                )
            ]

        # Assistant message - extract text for final answer
        case cursor_schema.CursorAssistantMessage(message=message):
            if message and hasattr(message, "content"):
                for content in message.content:
                    if isinstance(content, cursor_schema.StreamTextBlock) and content.text:
                        state.last_assistant_text = content.text
            return []

        # User message - ignore (tool results handled via tool_call events)
        case cursor_schema.StreamUserMessage():
            return []

        case _:
            return []


@dataclass
class CursorRunner(ResumeTokenMixin, JsonlSubprocessRunner):
    """Runner for Cursor Agent CLI."""

    engine: EngineId = ENGINE
    resume_re: re.Pattern[str] = _RESUME_RE

    cursor_cmd: str = "cursor-agent"
    model: str | None = None
    force_allow: bool = False
    sandbox_disabled: bool = False
    approve_mcps: bool = False
    session_title: str = "cursor"
    logger = logger

    def format_resume(self, token: ResumeToken) -> str:
        if token.engine != ENGINE:
            raise RuntimeError(f"resume token is for engine {token.engine!r}")
        return f"`cursor-agent --resume {token.value}`"

    def _build_args(self, prompt: str, resume: ResumeToken | None) -> list[str]:
        # cursor-agent --print --output-format stream-json [options] [prompt]
        args: list[str] = ["--print", "--output-format", "stream-json"]

        if resume is not None:
            args.extend(["--resume", resume.value])

        if self.model is not None:
            args.extend(["--model", str(self.model)])

        if self.force_allow is True:
            args.append("--force")

        if self.sandbox_disabled is True:
            args.extend(["--sandbox", "disabled"])

        if self.approve_mcps is True:
            args.append("--approve-mcps")

        # Prompt is passed as positional argument
        args.append("--")
        args.append(prompt)

        return args

    def command(self) -> str:
        return self.cursor_cmd

    def build_args(
        self,
        prompt: str,
        resume: ResumeToken | None,
        *,
        state: Any,
    ) -> list[str]:
        _ = state
        return self._build_args(prompt, resume)

    def stdin_payload(
        self,
        prompt: str,
        resume: ResumeToken | None,
        *,
        state: Any,
    ) -> bytes | None:
        # Cursor Agent takes prompt as argument, not stdin
        _ = prompt, resume, state
        return None

    def env(self, *, state: Any) -> dict[str, str] | None:
        _ = state
        # Pass through environment, cursor-agent handles its own auth
        return None

    def new_state(self, prompt: str, resume: ResumeToken | None) -> CursorStreamState:
        _ = prompt, resume
        return CursorStreamState()

    def start_run(
        self,
        prompt: str,
        resume: ResumeToken | None,
        *,
        state: CursorStreamState,
    ) -> None:
        _ = state, prompt, resume

    def decode_jsonl(
        self,
        *,
        line: bytes,
    ) -> cursor_schema.StreamJsonMessage:
        return cursor_schema.decode_stream_json_line(line)

    def decode_error_events(
        self,
        *,
        raw: str,
        line: str,
        error: Exception,
        state: CursorStreamState,
    ) -> list[TakopiEvent]:
        _ = raw, line, state
        if isinstance(error, msgspec.DecodeError):
            self.get_logger().warning(
                "jsonl.msgspec.invalid",
                tag=self.tag(),
                error=str(error),
                error_type=error.__class__.__name__,
            )
            return []
        return super().decode_error_events(
            raw=raw,
            line=line,
            error=error,
            state=state,
        )

    def invalid_json_events(
        self,
        *,
        raw: str,
        line: str,
        state: CursorStreamState,
    ) -> list[TakopiEvent]:
        _ = raw, line, state
        return []

    def translate(
        self,
        data: cursor_schema.StreamJsonMessage,
        *,
        state: CursorStreamState,
        resume: ResumeToken | None,
        found_session: ResumeToken | None,
    ) -> list[TakopiEvent]:
        _ = resume, found_session
        return translate_cursor_event(
            data,
            title=self.session_title,
            state=state,
            factory=state.factory,
        )

    def process_error_events(
        self,
        rc: int,
        *,
        resume: ResumeToken | None,
        found_session: ResumeToken | None,
        state: CursorStreamState,
    ) -> list[TakopiEvent]:
        message = f"cursor-agent failed (rc={rc})."
        resume_for_completed = found_session or resume
        return [
            self.note_event(message, state=state, ok=False),
            state.factory.completed_error(
                error=message,
                resume=resume_for_completed,
            ),
        ]

    def stream_end_events(
        self,
        *,
        resume: ResumeToken | None,
        found_session: ResumeToken | None,
        state: CursorStreamState,
    ) -> list[TakopiEvent]:
        if not found_session:
            message = "cursor-agent finished but no session_id was captured"
            resume_for_completed = resume
            return [
                state.factory.completed_error(
                    error=message,
                    resume=resume_for_completed,
                )
            ]

        message = "cursor-agent finished without a result event"
        return [
            state.factory.completed_error(
                error=message,
                answer=state.last_assistant_text or "",
                resume=found_session,
            )
        ]


def build_runner(config: EngineConfig, _config_path: Path) -> Runner:
    """Build a CursorRunner from config."""
    cursor_cmd = "cursor-agent"

    model = config.get("model")
    force_allow = config.get("force_allow") is True
    sandbox_disabled = config.get("sandbox_disabled") is True
    approve_mcps = config.get("approve_mcps") is True

    title = str(model) if model is not None else "cursor"

    return CursorRunner(
        cursor_cmd=cursor_cmd,
        model=model,
        force_allow=force_allow,
        sandbox_disabled=sandbox_disabled,
        approve_mcps=approve_mcps,
        session_title=title,
    )


BACKEND = EngineBackend(
    id="cursor",
    build_runner=build_runner,
    install_cmd="curl -fsSL https://cursor.com/install-agent.sh | bash",
    cli_cmd="cursor-agent",
)
