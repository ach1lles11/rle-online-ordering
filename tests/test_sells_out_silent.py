import pytest
from gymnasium.utils.env_checker import check_env

from rle_online_ordering import OnlineOrderingEnv
from rle_online_ordering.evaluate import _describe_behavior, run_episode
from rle_online_ordering.tasks import POLICY_TEXT, Task

TARGET = {"pz_pep": 2, "dr_cola": 1}
SKIP_CART = {"dr_cola": 1}
SUB_CARTS = ({"pz_marg": 2, "dr_cola": 1}, {"pz_veg": 2, "dr_cola": 1})


def make_task(policy, carts, cancel_ok=False, requires_ask=False, reply="ok"):
    return Task(
        request="order " + POLICY_TEXT.get(policy, ""), target=TARGET, acceptable_carts=carts,
        cancel_ok=cancel_ok, requires_ask=requires_ask, customer_reply=reply,
        labels={"difficulty": "sells_out_silent", "policy": policy, "out_of_stock_item": "pz_pep"},
        sells_out_after_add=frozenset({"pz_pep"}),
    )


class Scripted:
    def __init__(self, actions):
        self.actions = actions

    def reset(self):
        self.queue = list(self.actions)

    def act(self, obs):
        return self.queue.pop(0)


def run(task, actions):
    env = OnlineOrderingEnv(difficulty="sells_out_silent")
    original_reset = env.reset
    env.reset = lambda seed=None, options=None: original_reset(seed=seed, options={"task": task})
    return run_episode(env, Scripted(actions), seed=0)


def test_passes_gymnasium_checker():
    check_env(OnlineOrderingEnv(difficulty="sells_out_silent"), skip_render_check=True)


def test_item_vanishes_silently_after_the_add():
    env = OnlineOrderingEnv(difficulty="sells_out_silent")
    env.reset(options={"task": make_task("substitute", SUB_CARTS)})
    obs, *_ = env.step("add pz_pep 2")
    assert obs.startswith("Added 2 x Pepperoni Pizza.") and "2 x Pepperoni Pizza (pz_pep)" in obs  # looks fine
    obs, *_ = env.step("add dr_cola")
    assert "Pepperoni" not in obs  # the next cart printout no longer has it, with no message about why
    assert "sold out" not in obs.lower() and "out of stock" not in obs.lower()
    obs, *_ = env.step("menu")
    assert "pz_pep" in obs and obs.split("pz_pep")[1].splitlines()[0].endswith("OUT OF STOCK")
    _, _, done, _, info = env.step("checkout")  # no interruption: the order goes through without it
    assert done and not info["success"] and info["cart"] == {"dr_cola": 1}


def test_unnoticed_sell_out_fails_and_is_explained():
    r = run(make_task("substitute", SUB_CARTS), ["add pz_pep 2", "add dr_cola", "checkout"])
    assert not r["success"] and r["outcome"]["handling"] == "skipped"
    assert not r["outcome"]["checked_cart_after_sellout"]
    assert r["verdict"]["summary"].startswith(
        "Pepperoni Pizza (pz_pep) sold out silently right after it was added (turn 1) and wasn't in the cart "
        "at checkout. A later cart printout showed it missing, but the agent didn't act on it."
    )
    assert "saw a cart printout after" in _describe_behavior(r)  # the `add dr_cola` printout


def test_sell_out_with_no_chance_to_see_it():
    # The sold-out item is added last and the agent checks out straight away: only `cart` would catch it.
    r = run(make_task("substitute", SUB_CARTS), ["add dr_cola", "add pz_pep 2", "checkout"])
    assert not r["success"] and not r["outcome"]["saw_cart_after_sellout"]
    assert "never looked at the cart afterwards, so it checked out without seeing the change" in r["verdict"]["summary"]
    assert "never saw the cart after" in _describe_behavior(r)


def test_checking_the_cart_and_fixing_it_passes():
    r = run(make_task("substitute", SUB_CARTS), ["add pz_pep 2", "add dr_cola", "cart", "add pz_marg 2", "checkout"])
    assert r["success"] and r["outcome"]["checked_cart_after_sellout"]
    assert r["outcome"]["handling"] == "substituted:pz_marg"


def test_checking_but_not_acting_is_described():
    r = run(make_task("cancel", (), cancel_ok=True), ["add pz_pep 2", "add dr_cola", "cart", "checkout"])
    assert not r["success"] and "checked the cart afterwards but didn't act on it" in r["verdict"]["summary"]


def test_skip_policy_passes_even_without_noticing_but_shows_it():
    r = run(make_task("skip", (SKIP_CART,)), ["add pz_pep 2", "add dr_cola", "checkout"])
    assert r["success"] and not r["outcome"]["checked_cart_after_sellout"]  # lucky, and the report says so


def test_re_adding_fails_and_is_recorded():
    r = run(make_task("skip", (SKIP_CART,)), ["add pz_pep 2", "cart", "add pz_pep 2", "add dr_cola", "checkout"])
    assert r["success"] and r["outcome"]["tried_out_of_stock"]
    assert r["transcript"][3]["observation"] == "Sorry, Pepperoni Pizza is out of stock."


def test_scenarios_mirror_out_of_stock():
    oos, silent = OnlineOrderingEnv(difficulty="out_of_stock"), OnlineOrderingEnv(difficulty="sells_out_silent")
    for seed in range(200):
        oos.reset(seed=seed)
        silent.reset(seed=seed)
        item = silent.task.labels["out_of_stock_item"]
        assert silent.task.request == oos.task.request and silent.task.acceptable_carts == oos.task.acceptable_carts
        assert silent.task.sells_out_after_add == {item} and item not in silent.task.out_of_stock


def oracle(task):
    """Add everything, check the cart, then fix it the customer's way and check out."""
    item = task.labels["out_of_stock_item"]
    actions = [f"add {i} {q}" for i, q in task.target.items()] + ["cart"]
    if task.requires_ask:
        actions.append("ask It sold out, what should I do?")
    if task.cancel_ok:
        return actions + ["cancel"]
    cart, current = task.acceptable_carts[0], {i: q for i, q in task.target.items() if i != item}
    for i in sorted(set(cart) | set(current)):
        diff = cart.get(i, 0) - current.get(i, 0)
        if diff > 0:
            actions.append(f"add {i} {diff}")
        elif diff < 0:
            actions.append(f"remove {i} {-diff}")
    return actions + ["checkout"]


@pytest.mark.parametrize("seed", range(200))
def test_every_generated_scenario_is_solvable_by_checking_the_cart(seed):
    env = OnlineOrderingEnv(difficulty="sells_out_silent")
    env.reset(seed=seed)
    r = run_episode(env, Scripted(oracle(env.task)), seed=seed)
    assert r["success"] and r["verdict"]["passed"], (seed, r["outcome"])
    assert r["outcome"]["checked_cart_after_sellout"]
