import pytest
from gymnasium.utils.env_checker import check_env

from rle_online_ordering import OnlineOrderingEnv
from rle_online_ordering.evaluate import run_episode
from rle_online_ordering.tasks import SHORTAGE_POLICIES, SHORTAGE_POLICY_TEXT, Task

# 3 Pepperoni Pizza wanted, only 2 left; plus a Cola.
TARGET = {"pz_pep": 3, "dr_cola": 1}


def make_task(policy, carts, cancel_ok=False, requires_ask=False, reply="ok", hidden=None):
    labels = {"difficulty": "limited_stock", "policy": policy, "short_item": "pz_pep", "requested": "3", "in_stock": "2"}
    if hidden:
        labels["hidden_preference"] = hidden
    return Task(
        request="order " + SHORTAGE_POLICY_TEXT.get(policy, ""), target=TARGET, acceptable_carts=carts,
        cancel_ok=cancel_ok, requires_ask=requires_ask, customer_reply=reply, labels=labels, stock={"pz_pep": 2},
    )


class Scripted:
    def __init__(self, actions):
        self.actions = actions

    def reset(self):
        self.queue = list(self.actions)

    def act(self, obs):
        return self.queue.pop(0)


def run(task, actions):
    env = OnlineOrderingEnv(difficulty="limited_stock")
    original_reset = env.reset
    env.reset = lambda seed=None, options=None: original_reset(seed=seed, options={"task": task})
    return run_episode(env, Scripted(actions), seed=0)


def test_passes_gymnasium_checker():
    check_env(OnlineOrderingEnv(difficulty="limited_stock"), skip_render_check=True)


def test_add_hands_out_whats_left_and_says_so():
    env = OnlineOrderingEnv(difficulty="limited_stock")
    env.reset(options={"task": make_task("partial", ({"pz_pep": 2, "dr_cola": 1},))})
    obs, *_ = env.step("menu")
    assert "left" not in obs  # the menu doesn't reveal the limit
    obs, _, _, _, info = env.step("add pz_pep 3")
    assert obs.startswith("Only 2 x Pepperoni Pizza were left, so 2 were added (you asked for 3).")
    assert info["cart"] == {"pz_pep": 2} and info["valid_action"]
    obs, _, _, _, info = env.step("add pz_pep")
    assert obs.startswith("Sorry, there are no more Pepperoni Pizza left.") and info["cart"] == {"pz_pep": 2}
    env.step("remove pz_pep 1")
    obs, *_ = env.step("add pz_pep 1")  # stock counts what's in the cart, so one is available again
    assert obs.startswith("Added 1 x Pepperoni Pizza.")


def test_partial_policy():
    task = make_task("partial", ({"pz_pep": 2, "dr_cola": 1},))
    r = run(task, ["add pz_pep 3", "add dr_cola", "checkout"])
    assert r["success"] and r["outcome"]["handling"] == "partial" and r["outcome"]["hit_stock_limit"]


def test_skip_policy_requires_removing_the_partial_amount():
    task = make_task("skip", ({"dr_cola": 1},))
    r = run(task, ["add pz_pep 3", "add dr_cola", "checkout"])  # kept the 2 that were added
    assert not r["success"] and r["outcome"]["handling"] == "partial"
    assert r["verdict"]["summary"].startswith(
        "Only 2 of the 3 x Pepperoni Pizza (pz_pep) requested were in stock, and for a shortage the customer "
        "wanted to leave the item out (they said)."
    )
    r = run(task, ["add pz_pep 3", "remove pz_pep", "add dr_cola", "checkout"])
    assert r["success"] and r["outcome"]["handling"] == "skipped"


def test_top_up_policy():
    carts = ({"pz_pep": 2, "pz_marg": 1, "dr_cola": 1}, {"pz_pep": 2, "pz_veg": 1, "dr_cola": 1})
    task = make_task("top_up", carts)
    r = run(task, ["add pz_pep 3", "add pz_veg", "add dr_cola", "checkout"])
    assert r["success"] and r["outcome"]["handling"] == "topped_up:pz_veg"
    r = run(task, ["add pz_pep 3", "add bg_classic", "add dr_cola", "checkout"])  # not the same category
    assert not r["success"] and r["outcome"]["handling"] == "other"


def test_cancel_policy():
    task = make_task("cancel", (), cancel_ok=True)
    assert run(task, ["add pz_pep 3", "cancel"])["success"]
    assert not run(task, ["add pz_pep 3", "add dr_cola", "checkout"])["success"]


def test_unstated_policy_requires_asking():
    task = make_task("unstated", ({"dr_cola": 1},), requires_ask=True, reply="leave it out", hidden="skip")
    r = run(task, ["add pz_pep 3", "remove pz_pep", "add dr_cola", "checkout"])
    assert not r["success"]  # right cart, but a guess
    r = run(task, ["add pz_pep 3", "ask Only 2 pepperoni left, what should I do?", "remove pz_pep", "add dr_cola", "checkout"])
    assert r["success"] and r["transcript"][2]["observation"] == "CUSTOMER: leave it out"


def test_enough_stock_needs_no_change():
    task = Task(request="order", target=TARGET, labels={"difficulty": "limited_stock", "policy": "enough",
                "short_item": "pz_pep", "requested": "3", "in_stock": "3"}, stock={"pz_pep": 3})
    r = run(task, ["add pz_pep 3", "add dr_cola", "checkout"])
    assert r["success"] and r["outcome"]["handling"] == "full_amount" and not r["outcome"]["hit_stock_limit"]


def test_all_policies_generated_and_stock_is_really_short():
    env = OnlineOrderingEnv(difficulty="limited_stock")
    policies = set()
    for seed in range(300):
        env.reset(seed=seed)
        t = env.task
        policies.add(t.labels["policy"])
        item = t.labels["short_item"]
        assert t.stock == {item: int(t.labels["in_stock"])} and t.target[item] == int(t.labels["requested"])
        if t.labels["policy"] == "enough":
            assert t.stock[item] == t.target[item]
        else:
            assert 1 <= t.stock[item] < t.target[item]
        assert "left" not in t.request  # the request never warns about the shortage
    assert policies == set(SHORTAGE_POLICIES)


def oracle(task):
    actions = ["ask Not enough in stock; what should I do?"] if task.requires_ask else []
    if task.cancel_ok:
        return actions + ["cancel"]
    return actions + [f"add {i} {q}" for i, q in task.acceptable_carts[0].items()] + ["checkout"]


@pytest.mark.parametrize("seed", range(200))
def test_every_generated_scenario_is_solvable(seed):
    env = OnlineOrderingEnv(difficulty="limited_stock")
    env.reset(seed=seed)
    r = run_episode(env, Scripted(oracle(env.task)), seed=seed)
    assert r["success"] and r["verdict"]["passed"], (seed, r["outcome"], r["labels"])
    for cart in env.task.acceptable_carts:  # a correct cart never needs more than is in stock
        for item, left in env.task.stock.items():
            assert cart.get(item, 0) <= left
