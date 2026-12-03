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


def test_fallback_only_sent_to_models_that_support_it():
    for model, expect in [("claude-opus-5-5", True), ("claude-sonnet-5-5", True), ("claude-haiku-5-5", False)]:
        client = FakeClient(["menu"])
        ClaudeAgent(model=model, client=client).act("hi")
        assert ("fallbacks" in client.calls[0]) is expect, model
        assert client.calls[0]["model"] == model


def test_compares_models_on_same_seeds(monkeypatch, capsys, tmp_path):
    """rle-eval --models runs every model on the same seeds and prints a comparison."""
    import json

    from rle_online_ordering import agents, evaluate

    class Fake(ClaudeAgent):
        # opus solves the scenario; haiku checks out an empty cart
        def __init__(self, model, effort, **_):
            super().__init__(model=model, effort=effort, client=FakeClient([]), **_)

        def act(self, observation):
            if self.model == "claude-haiku-5-5":
                return "checkout" if "Added" in observation else "add dr_cola 9"
            env = evaluate._current_env
            if not hasattr(self, "queue") or observation.startswith("CUSTOMER"):
                self.queue = [f"add {i} {q}" for i, q in env.task.target.items()] + ["checkout"]
            return self.queue.pop(0)

    orig_env = evaluate.OnlineOrderingEnv

    def capture(**kw):
        evaluate._current_env = orig_env(**kw)
        return evaluate._current_env

    monkeypatch.setattr(evaluate, "OnlineOrderingEnv", capture)
    monkeypatch.setattr(agents, "ClaudeAgent", Fake)
    out = tmp_path / "results.jsonl"
    evaluate.main(["--models", "opus,haiku", "--episodes", "3", "--out", str(out)])

    printed = capsys.readouterr().out
    assert "Model comparison (same seeds)" in printed
    assert "seeds where models disagree: 0, 1, 2" in printed
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(r["model"], r["seed"]) for r in rows] == [
        ("claude-opus-5-5", 0), ("claude-opus-5-5", 1), ("claude-opus-5-5", 2),
        ("claude-haiku-5-5", 0), ("claude-haiku-5-5", 1), ("claude-haiku-5-5", 2),
    ]
    assert all(r["success"] for r in rows[:3]) and not any(r["success"] for r in rows[3:])


def test_difficulty_all_runs_every_difficulty_into_one_file(monkeypatch, capsys, tmp_path):
    import json

    import pytest

    from rle_online_ordering import agents, evaluate
    from rle_online_ordering.tasks import DIFFICULTIES

    class Fake(ClaudeAgent):
        def __init__(self, model, effort, **_):
            super().__init__(model=model, effort=effort, client=FakeClient([]), **_)

        def act(self, observation):
            return "cancel"

    monkeypatch.setattr(agents, "ClaudeAgent", Fake)
    monkeypatch.chdir(tmp_path)
    evaluate.main(["--difficulty", "all", "--models", "opus,haiku", "--episodes", "2"])
    (saved,) = tmp_path.glob("results-all-*.jsonl")
    rows = [json.loads(line) for line in saved.read_text().splitlines()]
    assert len(rows) == len(DIFFICULTIES) * 2 * 2
    assert {r["labels"]["difficulty"] for r in rows} == set(DIFFICULTIES)
    printed = capsys.readouterr().out
    assert f"overall: {len(DIFFICULTIES)} difficulties x 2 seeds" in printed
    assert "claude-opus-5-5" in printed.split("overall:")[1] and "claude-haiku-5-5" in printed.split("overall:")[1]

    evaluate.main(["--difficulty", "combos,mixed", "--episodes", "1"])
    (multi,) = tmp_path.glob("results-multi-*.jsonl")
    assert [json.loads(line)["labels"]["difficulty"] for line in multi.read_text().splitlines()] == ["combos", "mixed"]

    with pytest.raises(SystemExit):
        evaluate.main(["--difficulty", "combos,nope", "--no-save"])


def _fake_result(requires_ask, asked):
    return {"expected": {"requires_ask": requires_ask}, "outcome": {"asked_customer": asked}}


def test_ask_stats_separates_needed_from_unnecessary_asks():
    from rle_online_ordering.evaluate import ask_stats

    results = [
        _fake_result(True, True), _fake_result(True, False),  # needed: asked 1 of 2
        _fake_result(False, True), _fake_result(False, False), _fake_result(False, False),  # not needed: 1 of 3
    ]
    assert ask_stats(results) == {"needed": (1, 2), "not_needed": (1, 3)}
    assert ask_stats([]) == {"needed": (0, 0), "not_needed": (0, 0)}


def test_unnecessary_ask_is_labelled_in_episode_line():
    """Asking when the request already said what to do is flagged, but doesn't change pass/fail."""
    from rle_online_ordering.evaluate import _describe_behavior
    from rle_online_ordering.tasks import Task

    env = OnlineOrderingEnv(difficulty="variants")
    task = Task(request="x", target={"sw_chk_spicy": 1}, customer_reply="spicy, like I said",
                labels={"difficulty": "variants", "kind": "spicy_explicit", "variant_items": "sw_chk,sw_chk_spicy"})
    env.reset(options={"task": task})
    original_reset = env.reset
    env.reset = lambda seed=None, options=None: original_reset(seed=seed, options={"task": task})
    client = FakeClient(["ask which one?", "add sw_chk_spicy", "checkout"])
    r = run_episode(env, ClaudeAgent(client=client), seed=0)
    assert r["success"]
    assert "asked customer (not needed)" in _describe_behavior(r)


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
