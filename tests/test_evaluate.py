from types import SimpleNamespace

from rle_online_ordering.agents import ClaudeAgent, extract_command
from rle_online_ordering.env import OnlineOrderingEnv
from rle_online_ordering.evaluate import run_episode


class FakeClient:
    """Stands in for anthropic.Anthropic(); replies with scripted commands."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        text = self.replies.pop(0)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=10, output_tokens=2, cache_read_input_tokens=0),
        )


def test_extract_command_strips_formatting():
    assert extract_command("\n`add dr_cola 2`\nbecause...") == "add dr_cola 2"
    assert extract_command("") == ""


def test_claude_agent_plays_full_episode():
    env = OnlineOrderingEnv()
    env.reset(seed=0)
    target = env.task.target
    replies = [f"add {item} {qty}" for item, qty in target.items()] + ["checkout"]
    client = FakeClient(replies)
    agent = ClaudeAgent(client=client)

    result = run_episode(env, agent, seed=0)

    assert result["success"] and result["invalid_actions"] == 0
    assert result["steps"] == len(replies)
    # Each request carries the full, alternating conversation so far.
    last = client.calls[-1]["messages"]
    assert [m["role"] for m in last] == ["user", "assistant"] * (len(replies) - 1) + ["user"]
    assert agent.usage["input_tokens"] == 10 * len(replies)
