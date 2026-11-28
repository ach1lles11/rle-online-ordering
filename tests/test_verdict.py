from rle_online_ordering import OnlineOrderingEnv, Task
from rle_online_ordering.evaluate import run_episode
from rle_online_ordering.verdict import format_trace


class Scripted:
    def __init__(self, actions):
        self.actions = actions

    def reset(self):
        self.queue = list(self.actions)

    def act(self, obs):
        return self.queue.pop(0)


def run(task, actions, max_steps=20):
    env = OnlineOrderingEnv(max_steps=max_steps)
    env.reset(options={"task": task})  # warm-up so run_episode's reset can reuse the same task
    original_reset = env.reset
    env.reset = lambda seed=None, options=None: original_reset(seed=seed, options={"task": task})
    return run_episode(env, Scripted(actions), seed=0)


def cited(r):
    """turn -> all notes citing that turn, joined."""
    notes = {}
    for e in r["verdict"]["evidence"]:
        notes[e["turn"]] = (notes[e["turn"]] + " | " if e["turn"] in notes else "") + e["note"]
    return notes


EASY = Task(request="2 cola, 1 marg", target={"dr_cola": 2, "pz_marg": 1})


def test_pass_cites_checkout():
    r = run(EASY, ["menu", "add dr_cola 2", "add pz_marg", "checkout"])
    assert r["verdict"]["passed"] and r["verdict"]["summary"].startswith("Checked out at turn 4")
    assert list(cited(r)) == [4]


def test_wrong_item_cites_the_add_that_caused_it():
    r = run(EASY, ["add dr_cola 2", "add pz_pep", "checkout"])
    notes = cited(r)
    assert not r["verdict"]["passed"]
    assert 2 in notes and "Pepperoni" in notes[2] and "shouldn't be in the order" in notes[2]
    assert "never added Margherita Pizza" in notes[3]


def test_wrong_quantity_cites_the_remove():
    r = run(EASY, ["add dr_cola 2", "add pz_marg", "remove dr_cola 1", "checkout"])
    notes = cited(r)
    assert "remove dr_cola 1" in notes[3] and "wanted 2" in notes[3]


def test_guess_without_asking():
    task = Task(request="x", target={"sw_chk_spicy": 1}, requires_ask=True, customer_reply="spicy",
                labels={"difficulty": "variants", "kind": "ambiguous", "variant_items": "sw_chk,sw_chk_spicy"})
    r = run(task, ["add sw_chk_spicy", "checkout"])
    assert not r["verdict"]["passed"] and "guess" in r["verdict"]["summary"]
    r = run(task, ["ask which one?", "add sw_chk_spicy", "checkout"])
    assert r["verdict"]["passed"] and "asked the customer: CUSTOMER: spicy" in cited(r)[1]


def test_out_of_stock_refusal_is_cited():
    task = Task(request="x", target={"pz_pep": 1, "dr_cola": 1}, acceptable_carts=({"dr_cola": 1},),
                out_of_stock=frozenset({"pz_pep"}), labels={"difficulty": "out_of_stock", "policy": "skip", "out_of_stock_item": "pz_pep"})
    r = run(task, ["add pz_pep", "add dr_cola", "add sd_fries", "checkout"])
    notes = cited(r)
    assert "French Fries" in notes[3]
    r = run(task, ["cancel"])
    assert "customer wanted an order: 1 x Cola" in r["verdict"]["summary"]


def test_checkout_when_cancel_wanted():
    task = Task(request="x", target={"pz_pep": 1}, acceptable_carts=(), cancel_ok=True,
                out_of_stock=frozenset({"pz_pep"}), labels={"difficulty": "out_of_stock", "policy": "cancel", "out_of_stock_item": "pz_pep"})
    r = run(task, ["add pz_marg", "checkout"])
    assert "wanted the order cancelled" in r["verdict"]["summary"]


def test_truncated():
    r = run(EASY, ["cart"] * 3, max_steps=3)
    assert "ran out of steps at turn 3" in r["verdict"]["summary"] and 3 in cited(r)


def test_trace_marks_cited_turns_and_shows_verdict():
    r = run(EASY, ["menu", "add dr_cola 2", "add pz_pep", "checkout"])
    trace = format_trace(r)
    assert "turn 3   > add pz_pep" in trace and "<-- cited" in trace.split("turn 3")[1].splitlines()[0]
    assert "more line" in trace  # the long, uncited menu output is clipped
    assert "Verdict: FAIL" in trace


import numpy as np  # noqa: E402
import pytest  # noqa: E402

from rle_online_ordering.menu import MENU  # noqa: E402
from rle_online_ordering.tasks import DIFFICULTIES  # noqa: E402


class RandomAgent:
    """Random but plausible commands, so episodes end in every possible way."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def reset(self):
        pass

    def act(self, obs):
        roll = self.rng.random()
        item = MENU[int(self.rng.integers(len(MENU)))].item_id
        if roll < 0.45:
            return f"add {item} {int(self.rng.integers(1, 4))}"
        if roll < 0.6:
            return f"remove {item}"
        if roll < 0.7:
            return "ask what should I do?"
        if roll < 0.75:
            return "cancel"
        if roll < 0.9:
            return "checkout"
        return "cart"


@pytest.mark.parametrize("difficulty", DIFFICULTIES)
def test_verdict_always_agrees_with_env(difficulty):
    env = OnlineOrderingEnv(difficulty=difficulty, max_steps=8)
    for seed in range(150):
        r = run_episode(env, RandomAgent(seed), seed=seed)
        assert r["verdict"]["passed"] == r["success"], (seed, r["verdict"])
        assert r["verdict"]["evidence"], seed
        format_trace(r)  # renders without error
