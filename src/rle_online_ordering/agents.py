"""Agents that play OnlineOrderingEnv: anything with reset() and act(observation) -> command."""

from __future__ import annotations

import re
from typing import Any, Protocol

from .env import HELP

# Short names accepted by `rle-eval --models`.
MODEL_ALIASES = {
    "opus": "claude-opus-5-5",
    "sonnet": "claude-sonnet-5-5",
    "haiku": "claude-haiku-5-5",
}

# Models that support the server-side refusal fallback. Claude Haiku 5.5 doesn't, so it's sent without it.
SERVER_FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-opus-5", "claude-fable-5-2", "claude-fable-5-1"}

# How the agent sends commands:
#   tool: a `send_command` tool; the store's reply comes back as the tool result (default)
#   text: plain-text replies, one command per reply (the original interface)
INTERFACES = ("tool", "text")

COMMANDS = ("menu", "search", "add", "remove", "cart", "ask", "checkout", "cancel", "help")


class Agent(Protocol):
    def reset(self) -> None: ...
    def act(self, observation: str) -> str: ...


_INTRO = "You are an agent ordering food in an online store on behalf of a customer. The customer tells you what they want; place the order they want."
_OUTRO = "Item ids (like pz_marg) are shown by `menu` and `search`. `checkout` and `cancel` both end the episode."

SYSTEM_PROMPTS = {
    "text": f"""{_INTRO}

You interact only through text commands. Each of your replies must be exactly one command on a single line, with no explanation, quotes, or formatting. The store replies with the result of that command.

{HELP}

{_OUTRO}""",
    "tool": f"""{_INTRO}

You interact with the store only through the send_command tool: call it with one command at a time, and the store's response comes back as the tool result. Make a send_command call on every turn; replies without one aren't seen by the store.

{HELP}

{_OUTRO}""",
}
SYSTEM_PROMPT = SYSTEM_PROMPTS["text"]  # kept for callers of the original name

SEND_COMMAND_TOOL = {
    "name": "send_command",
    "description": "Send one command to the online store and get the store's response. "
    "Valid commands: " + ", ".join(COMMANDS) + " (see the system prompt for their arguments).",
    "input_schema": {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "One store command, e.g. `search pizza` or `add pz_marg 2`."},
        },
        "required": ["command"],
        "additionalProperties": False,
    },
    "strict": True,
}

_TAG = re.compile(r"<[^>]*>")
_TAG_NAME = re.compile(r"""<[^>]*\bname=["']([a-z]+)["'][^>]*>""")


def _is_command(line: str) -> bool:
    words = line.split()
    return bool(words) and words[0].lower() in COMMANDS


def extract_command(text: str) -> str:
    """Find the command in a plain-text reply, tolerating common slips.

    Strips markdown backticks and tool-call-style markup (`<invoke>search pizza</invoke>`,
    `<invoke name="search">`), and skips explanation lines before the command. Falls back to the
    first non-empty line, which the store will reject as invalid.
    """
    lines = []
    for raw in text.splitlines():
        named = _TAG_NAME.search(raw)
        line = _TAG.sub(" ", raw).strip().strip("`").strip()
        if named and named.group(1) in COMMANDS and not _is_command(line):
            line = f"{named.group(1)} {line}".strip()  # <invoke name="search">pizza -> search pizza
        if line:
            lines.append(line)
    for line in lines:
        if _is_command(line):
            return line
    return lines[0] if lines else ""


class ClaudeAgent:
    """Multi-turn Claude agent: each env observation is a turn, and each reply yields one command.

    After `act`, `last_reply` holds the model's full text and `last_format_ok` says whether the
    command arrived cleanly (a tool call in tool mode; exactly one bare command line in text mode).
    """

    def __init__(
        self,
        model: str = "claude-opus-5-5",
        effort: str = "medium",
        client: Any = None,
        interface: str = "tool",
        request_timeout: float = 300.0,
    ):
        if interface not in INTERFACES:
            raise ValueError(f"Unknown interface {interface!r}; choose from {INTERFACES}")
        if client is None:
            import anthropic  # optional dependency: `uv sync --extra agent`

            # The SDK's default timeout is 10 minutes per attempt, so one stalled request could hold up
            # a run for half an hour. Timed-out requests are retried (max_retries).
            client = anthropic.Anthropic(timeout=request_timeout, max_retries=3)
        self.client = client
        self.model = model
        self.effort = effort
        self.interface = interface
        self.messages: list[dict[str, Any]] = []
        self.last_reply: str | None = None
        self.last_format_ok: bool | None = None
        self._pending_tool_use_id: str | None = None
        self.usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}

    def reset(self) -> None:
        self.messages = []
        self._pending_tool_use_id = None

    def act(self, observation: str) -> str:
        if self._pending_tool_use_id:
            # The observation answers the previous send_command call.
            content: Any = [{"type": "tool_result", "tool_use_id": self._pending_tool_use_id, "content": observation}]
        else:
            content = observation
        self.messages.append({"role": "user", "content": content})
        self._pending_tool_use_id = None

        extra: dict[str, Any] = {}
        if self.model in SERVER_FALLBACK_MODELS:
            # Server-side fallback: if the model declines, the API reruns the request on a fallback model.
            extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        if self.interface == "tool":
            # `auto`, since current models reject forced tool_choice; the prompt asks for a call every turn.
            # One call per turn, because the store takes one command per step.
            extra["tools"] = [SEND_COMMAND_TOOL]
            extra["tool_choice"] = {"type": "auto", "disable_parallel_tool_use": True}
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM_PROMPTS[self.interface],
            messages=self.messages,
            output_config={"effort": self.effort},
            cache_control={"type": "ephemeral"},  # history grows each turn; reuse the cached prefix
            **extra,
        )
        for key in self.usage:
            self.usage[key] += getattr(response.usage, key, 0) or 0

        # Append the full content (thinking and tool_use blocks included) so the history stays append-only.
        self.messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason == "refusal":
            category = getattr(response.stop_details, "category", None) if response.stop_details else None
            self.last_reply = f"[model refused; category={category}]"
            self.last_format_ok = False
            return ""  # the env treats an empty command as invalid

        text = "".join(b.text for b in response.content if b.type == "text")
        calls = [b for b in response.content if b.type == "tool_use" and b.name == "send_command"]
        if calls:
            call = calls[0]
            self._pending_tool_use_id = call.id
            command = str((call.input or {}).get("command", "")).strip()
            self.last_reply = (text + "\n" if text.strip() else "") + f"[send_command] {command}"
            self.last_format_ok = bool(command)
            return command

        # No tool call (or text mode): read the command out of the text.
        self.last_reply = text
        command = extract_command(text)
        self.last_format_ok = self.interface == "text" and command == text.strip()
        return command
