"""Agents that play OnlineOrderingEnv: anything with reset() and act(observation) -> command."""

from __future__ import annotations

from typing import Any, Protocol

from .env import HELP


class Agent(Protocol):
    def reset(self) -> None: ...
    def act(self, observation: str) -> str: ...


SYSTEM_PROMPT = f"""You are an agent ordering food in an online store on behalf of a customer. The customer tells you what they want; place the order they want.

You interact only through text commands. Each of your replies must be exactly one command on a single line, with no explanation, quotes, or formatting. The store replies with the result of that command.

{HELP}

Item ids (like pz_marg) are shown by `menu` and `search`. `checkout` and `cancel` both end the episode."""


def extract_command(text: str) -> str:
    """Take the first non-empty line and strip markdown wrapping the model may add."""
    for line in text.splitlines():
        line = line.strip().strip("`").strip()
        if line:
            return line
    return ""


class ClaudeAgent:
    """Multi-turn Claude agent: each env observation is a user turn, each reply is one command."""

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium", client: Any = None):
        if client is None:
            import anthropic  # optional dependency: `uv sync --extra agent`

            client = anthropic.Anthropic()
        self.client = client
        self.model = model
        self.effort = effort
        self.messages: list[dict[str, Any]] = []
        self.usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0}

    def reset(self) -> None:
        self.messages = []

    def act(self, observation: str) -> str:
        self.messages.append({"role": "user", "content": observation})
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            messages=self.messages,
            output_config={"effort": self.effort},
            cache_control={"type": "ephemeral"},  # history grows each turn; reuse the cached prefix
            # Server-side fallback: if the model declines, the API reruns the request on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        for key in self.usage:
            self.usage[key] += getattr(response.usage, key, 0) or 0

        # Append the full content (thinking blocks included) so the history stays append-only.
        self.messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason == "refusal":
            return ""  # the env treats an empty command as invalid
        text = "".join(b.text for b in response.content if b.type == "text")
        return extract_command(text)
