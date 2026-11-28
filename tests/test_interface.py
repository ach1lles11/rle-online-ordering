from types import SimpleNamespace

import pytest

from rle_online_ordering import OnlineOrderingEnv
from rle_online_ordering.agents import SEND_COMMAND_TOOL, ClaudeAgent, extract_command
from rle_online_ordering.evaluate import run_episode


def text_block(text):
    return SimpleNamespace(type="text", text=text)


def tool_block(command, n):
    return SimpleNamespace(type="tool_use", name="send_command", id=f"tu_{n}", input={"command": command})


class FakeClient:
    """Replies with scripted content blocks: a str becomes a text reply, ("tool", cmd) a send_command call."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        reply = self.replies.pop(0)
        n = len(self.calls)
        if isinstance(reply, tuple):
            content = [b if not isinstance(b, str) else text_block(b) for b in reply[1:]] + [tool_block(reply[0], n)]
        else:
            content = [text_block(reply)]
        return SimpleNamespace(
            content=content,
            stop_reason="tool_use" if isinstance(reply, tuple) else "end_turn",
            usage=SimpleNamespace(input_tokens=1, output_tokens=1, cache_read_input_tokens=0, cache_creation_input_tokens=0),
        )


# Real slips from the first three-model run (env version 1).
@pytest.mark.parametrize("reply, command", [
    ("<invoke>search</invoke>", "search"),
    ("<invoke>search pizza</invoke>", "search pizza"),
    ('<invoke name="search">', "search"),
    ('<invoke name="search">pizza</invoke>', "search pizza"),
    ("<invoke_placeholder>\n</invoke_placeholder>\n\nask Would you like 3 x Hot Chicken Wings?",
     "ask Would you like 3 x Hot Chicken Wings?"),
    ("The customer wants the one with heat, so the Spicy Chicken Taco.\nadd tc_chk_spicy 2", "add tc_chk_spicy 2"),
    ("`add pz_marg 2`", "add pz_marg 2"),
    ("add dr_cola 2\nbecause they asked for two", "add dr_cola 2"),
    ("I'm not sure what to do.", "I'm not sure what to do."),  # no command: passed through, store rejects it
    ("", ""),
])
def test_extract_command_tolerates_common_slips(reply, command):
    assert extract_command(reply) == command


def test_tool_definition_is_strict():
    schema = SEND_COMMAND_TOOL["input_schema"]
    assert SEND_COMMAND_TOOL["strict"] is True
    assert schema["additionalProperties"] is False and schema["required"] == ["command"]


def test_tool_interface_sends_results_back_as_tool_results():
    client = FakeClient([("menu",), ("add dr_cola 2", "Adding the cola."), ("checkout",)])
    agent = ClaudeAgent(client=client, interface="tool")
    assert agent.act("CUSTOMER: 2 cola") == "menu" and agent.last_format_ok
    assert agent.act("the menu") == "add dr_cola 2" and agent.last_format_ok  # text beside a tool call is fine
    assert "Adding the cola." in agent.last_reply and "[send_command] add dr_cola 2" in agent.last_reply
    agent.act("Added 2 x Cola.")

    first, second, third = client.calls
    assert first["tools"] == [SEND_COMMAND_TOOL]
    assert first["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert first["messages"][0] == {"role": "user", "content": "CUSTOMER: 2 cola"}
    # Each later observation answers the previous call.
    assert second["messages"][-1]["content"] == [{"type": "tool_result", "tool_use_id": "tu_1", "content": "the menu"}]
    assert third["messages"][-1]["content"][0]["tool_use_id"] == "tu_2"


def test_tool_interface_falls_back_to_text_and_counts_a_slip():
    client = FakeClient(["<invoke>search pizza</invoke>", ("checkout",)])
    agent = ClaudeAgent(client=client, interface="tool")
    assert agent.act("start") == "search pizza"
    assert agent.last_format_ok is False  # recovered, but it didn't use the tool
    agent.act("pizzas")
    assert client.calls[1]["messages"][-1] == {"role": "user", "content": "pizzas"}  # plain text: nothing to answer


def test_text_interface_has_no_tools_and_flags_messy_replies():
    client = FakeClient(["menu", "Let me add it.\nadd dr_cola"])
    agent = ClaudeAgent(client=client, interface="text")
    assert agent.act("start") == "menu" and agent.last_format_ok
    assert "tools" not in client.calls[0]
    assert agent.act("the menu") == "add dr_cola" and agent.last_format_ok is False


def test_reset_drops_pending_tool_call():
    client = FakeClient([("checkout",), ("menu",)])
    agent = ClaudeAgent(client=client)
    agent.act("episode 1")
    agent.reset()
    agent.act("episode 2")
    assert client.calls[1]["messages"] == [{"role": "user", "content": "episode 2"}]


def test_unknown_interface_rejected():
    with pytest.raises(ValueError):
        ClaudeAgent(client=FakeClient([]), interface="smoke-signals")


def test_format_slips_are_counted_per_episode_without_changing_the_verdict():
    env = OnlineOrderingEnv()
    env.reset(seed=1)  # 1 x Cheeseburger and 1 x Cola
    client = FakeClient([("add bg_cheese 1",), "<invoke>add dr_cola 1</invoke>", ("checkout",)])
    r = run_episode(env, ClaudeAgent(client=client), seed=1)
    assert r["success"] and r["invalid_actions"] == 0
    assert r["format_slips"] == 1
    assert [t["format_ok"] for t in r["transcript"][1:]] == [True, False, True]
