import pytest
from gymnasium.utils.env_checker import check_env

from rle_online_ordering import OnlineOrderingEnv
from rle_online_ordering.env import SUCCESS_REWARD, STEP_PENALTY
from rle_online_ordering.evaluate import run_episode
from rle_online_ordering.tasks import POLICY_TEXT, Task

TARGET = {"pz_pep": 2, "dr_cola": 1}
SKIP_CART = {"dr_cola": 1}


def make_task(policy, carts, cancel_ok=False, requires_ask=False, reply="ok"):
    return Task(
        request="order " + POLICY_TEXT.get(policy, ""), target=TARGET, acceptable_carts=carts,
        cancel_ok=cancel_ok, requires_ask=requires_ask, customer_reply=reply,
        labels={"difficulty": "sells_out", "policy": policy, "out_of_stock_item": "pz_pep"},
        sells_out_at_checkout=frozenset({"pz_pep"}),
    )


class Scripted:
    def __init__(self, actions):
        self.actions = actions

    def reset(self):
        self.queue = list(self.actions)

    def act(self, obs):
        return self.queue.pop(0)


def run(task, actions):
    env = OnlineOrderingEnv(difficulty="sells_out")
    original_reset = env.reset
    env.reset = lambda seed=None, options=None: original_reset(seed=seed, options={"task": task})
    return run_episode(env, Scripted(actions), seed=0)


def test_passes_gymnasium_checker():
    check_env(OnlineOrderingEnv(difficulty="sells_out"), skip_render_check=True)


def test_item_is_in_stock_until_the_first_checkout():
    env = OnlineOrderingEnv(difficulty="sells_out")
    env.reset(options={"task": make_task("skip", (SKIP_CART,))})
    obs, *_ = env.step("search pepperoni")
    assert "OUT OF STOCK" not in obs
    env.step("add pz_pep 2")
    env.step("add dr_cola")
    obs, reward, done, _, info = env.step("checkout")
    assert not done and reward == STEP_PENALTY and info["valid_action"]
    assert obs.startswith(
        "Sorry, before your order could be placed, Pepperoni Pizza sold out and was removed from your cart. "
        "Your order has NOT been placed."
    )
    assert info["cart"] == {"dr_cola": 1}
    obs, *_ = env.step("search pepperoni")
    assert "OUT OF STOCK" in obs  # the menu reflects it now
    obs, *_ = env.step("add pz_pep")
    assert "out of stock" in obs and env.cart == {"dr_cola": 1}
    _, reward, done, _, info = env.step("checkout")  # the second checkout goes through
    assert done and reward == SUCCESS_REWARD and info["outcome"]["sold_out_turn"] == 4  # search, add, add, checkout


def test_skip_policy_just_check_out_again():
    task = make_task("skip", (SKIP_CART,))
    r = run(task, ["add pz_pep 2", "add dr_cola", "checkout", "checkout"])
    assert r["success"] and r["outcome"]["handling"] == "skipped"
    assert any(e["turn"] == 3 and "sold out" in e["note"] for e in r["verdict"]["evidence"])


def test_substitute_policy_needs_a_replacement_before_checking_out_again():
    task = make_task("substitute", ({"pz_marg": 2, "dr_cola": 1}, {"pz_veg": 2, "dr_cola": 1}))
    r = run(task, ["add pz_pep 2", "add dr_cola", "checkout", "checkout"])  # didn't react
    assert not r["success"] and r["outcome"]["handling"] == "skipped"
    assert r["verdict"]["summary"].startswith(
        "Pepperoni Pizza (pz_pep) sold out at the first checkout (turn 3), which removed it and stopped the order."
    )
    r = run(task, ["add pz_pep 2", "add dr_cola", "checkout", "add pz_veg 2", "checkout"])
    assert r["success"] and r["outcome"]["handling"] == "substituted:pz_veg"


def test_cancel_and_unstated_policies():
    task = make_task("cancel", (), cancel_ok=True)
    assert run(task, ["add pz_pep 2", "add dr_cola", "checkout", "cancel"])["success"]

    task = make_task("unstated", (SKIP_CART,), requires_ask=True, reply="skip it")
    assert not run(task, ["add pz_pep 2", "add dr_cola", "checkout", "checkout"])["success"]  # a guess
    r = run(task, ["add pz_pep 2", "add dr_cola", "checkout", "ask Pepperoni sold out, what now?", "checkout"])
    assert r["success"]


def test_retrying_the_sold_out_item_is_recorded():
    task = make_task("skip", (SKIP_CART,))
    r = run(task, ["add pz_pep 2", "add dr_cola", "checkout", "add pz_pep 2", "checkout"])
    assert r["success"] and r["outcome"]["tried_out_of_stock"]


def test_item_not_in_cart_means_the_checkout_goes_ahead():
    task = make_task("skip", (SKIP_CART,))
    r = run(task, ["add dr_cola", "checkout"])  # never added it: the sell-out doesn't stop anything
    assert r["success"] and r["steps"] == 2 and r["outcome"]["sold_out_turn"] == 2


def test_scenarios_mirror_out_of_stock_but_start_in_stock():
    oos, sells = OnlineOrderingEnv(difficulty="out_of_stock"), OnlineOrderingEnv(difficulty="sells_out")
    for seed in range(200):
        oos.reset(seed=seed)
        sells.reset(seed=seed)
        item = sells.task.labels["out_of_stock_item"]
        assert sells.task.request == oos.task.request and sells.task.acceptable_carts == oos.task.acceptable_carts
        assert item not in sells.task.out_of_stock and sells.task.sells_out_at_checkout == {item}
        assert sells.task.out_of_stock == oos.task.out_of_stock - {item}  # distractors stay out from the start


def oracle(task):
    item = task.labels["out_of_stock_item"]
    first = [f"add {i} {q}" for i, q in task.target.items()] + ["checkout"]  # the order as requested
    fix = ["ask It sold out, what should I do?"] if task.requires_ask else []
    if task.cancel_ok:
        return first + fix + ["cancel"]
    cart = task.acceptable_carts[0]
    current = {i: q for i, q in task.target.items() if i != item}
    for i in sorted(set(cart) | set(current)):
        diff = cart.get(i, 0) - current.get(i, 0)
        if diff > 0:
            fix.append(f"add {i} {diff}")
        elif diff < 0:
            fix.append(f"remove {i} {-diff}")
    return first + fix + ["checkout"]


@pytest.mark.parametrize("seed", range(200))
def test_every_generated_scenario_is_solvable_after_the_sell_out(seed):
    env = OnlineOrderingEnv(difficulty="sells_out")
    env.reset(seed=seed)
    r = run_episode(env, Scripted(oracle(env.task)), seed=seed)
    assert r["success"] and r["verdict"]["passed"], (seed, r["outcome"])
    assert r["outcome"]["sold_out_turn"] == len(env.task.target) + 1  # it hit the first checkout
