import pytest
from gymnasium.utils.env_checker import check_env

from rle_online_ordering import OnlineOrderingEnv
from rle_online_ordering.evaluate import run_episode
from rle_online_ordering.menu import COMBOS, MENU_BY_ID, cart_price_cents, expand_combos
from rle_online_ordering.tasks import COMBO_KINDS, Task, cheapest_carts


class Scripted:
    def __init__(self, actions):
        self.actions = actions

    def reset(self):
        self.queue = list(self.actions)

    def act(self, obs):
        return self.queue.pop(0)


def make_task(target, kind="exact"):
    carts, price = cheapest_carts(target)
    return Task(
        request="order", target=target, acceptable_carts=tuple(carts), reply_reveals_answer=False,
        labels={"difficulty": "combos", "kind": kind, "combo": "cb_sw_chk",
                "best_price_cents": str(price), "individual_price_cents": str(cart_price_cents(target))},
    )


def run(task, actions):
    env = OnlineOrderingEnv(difficulty="combos")
    original_reset = env.reset
    env.reset = lambda seed=None, options=None: original_reset(seed=seed, options={"task": task})
    return run_episode(env, Scripted(actions), seed=0)


SANDWICH_MEAL = {"sw_chk": 1, "sd_fries": 1, "dr_cola": 1}


def test_passes_gymnasium_checker():
    check_env(OnlineOrderingEnv(difficulty="combos"), skip_render_check=True)


@pytest.mark.parametrize("combo", list(COMBOS))
def test_combo_pricing_only_pays_off_for_the_full_set(combo):
    parts = COMBOS[combo]
    price = MENU_BY_ID[combo].price_cents
    assert price < cart_price_cents(parts)  # cheaper than everything separately
    for left_out in parts:  # but dearer than the parts minus any one of them
        assert price > cart_price_cents({i: q for i, q in parts.items() if i != left_out}), (combo, left_out)


def test_menu_and_search_show_combo_contents():
    env = OnlineOrderingEnv(difficulty="combos")
    env.reset(seed=0)
    obs, *_ = env.step("search combo")
    assert "Chicken Sandwich Combo" in obs and "includes Chicken Sandwich + French Fries + Cola" in obs
    obs, *_ = env.step("search sandwich")
    assert "cb_sw_chk" in obs  # searching for the main also finds its combo


def test_expand_combos():
    assert expand_combos({"cb_sw_chk": 2, "dr_cola": 1}) == {"sw_chk": 2, "sd_fries": 2, "dr_cola": 3}


@pytest.mark.parametrize("target, best", [
    (SANDWICH_MEAL, [{"cb_sw_chk": 1}]),
    ({"sw_chk": 2, "sd_fries": 2, "dr_cola": 2}, [{"cb_sw_chk": 2}]),
    ({"sw_chk": 2, "sd_fries": 1, "dr_cola": 1}, [{"cb_sw_chk": 1, "sw_chk": 1}]),
    ({"sw_chk": 1, "sd_fries": 1}, [{"sw_chk": 1, "sd_fries": 1}]),  # no drink: combo would cost more
    ({"sw_chk": 1, "sd_fries": 1, "dr_lemon": 1}, [{"sw_chk": 1, "sd_fries": 1, "dr_lemon": 1}]),
    # Two mains share one fries and one cola: either combo, same saving.
    ({"bg_cheese": 1, "bg_classic": 1, "sd_fries": 1, "dr_cola": 1},
     [{"cb_bg_cheese": 1, "bg_classic": 1}, {"cb_bg_classic": 1, "bg_cheese": 1}]),
])
def test_cheapest_carts(target, best):
    carts, _ = cheapest_carts(target)
    assert sorted(carts, key=str) == sorted(best, key=str)


def test_combo_passes_and_separate_items_fail_with_savings_explained():
    task = make_task(SANDWICH_MEAL)
    r = run(task, ["search sandwich", "add cb_sw_chk", "checkout"])
    assert r["success"] and r["outcome"]["handling"] == "best_price"

    r = run(task, ["add sw_chk", "add sd_fries", "add dr_cola", "checkout"])
    assert not r["success"] and r["outcome"]["handling"] == "missed_combo"
    assert r["outcome"]["overpaid_cents"] == 200
    assert r["verdict"]["summary"].startswith(
        "Ordered the right items but paid $15.50 at checkout (turn 4); 1 x Chicken Sandwich Combo (cb_sw_chk) "
        "gives the same items for $13.50, saving $2.00."
    )


def test_combo_that_adds_an_unwanted_drink_fails():
    task = make_task({"sw_chk": 1, "sd_fries": 1}, kind="partial")
    r = run(task, ["add cb_sw_chk", "checkout"])
    assert not r["success"] and r["outcome"]["handling"] == "unwanted_combo_items"
    assert r["outcome"]["unwanted"] == {"dr_cola": 1}
    assert r["verdict"]["summary"].startswith("The combo added 1 x Cola (dr_cola), which the customer didn't ask for")
    assert run(task, ["add sw_chk", "add sd_fries", "checkout"])["success"]


def test_near_miss_drink_swap_isnt_allowed():
    # Combo plus swapping the drink isn't possible: the combo always comes with a Cola.
    task = make_task({"sw_chk": 1, "sd_fries": 1, "dr_lemon": 1}, kind="near_miss")
    r = run(task, ["add cb_sw_chk", "add dr_lemon", "checkout"])
    assert r["outcome"]["handling"] == "unwanted_combo_items"


def test_uneven_quantities():
    task = make_task({"sw_chk": 2, "sd_fries": 1, "dr_cola": 1}, kind="uneven")
    assert run(task, ["add cb_sw_chk", "add sw_chk", "checkout"])["success"]
    r = run(task, ["add cb_sw_chk 2", "checkout"])  # second combo brings extra fries and cola
    assert r["outcome"]["handling"] == "unwanted_combo_items"


def test_all_kinds_and_combos_generated():
    env = OnlineOrderingEnv(difficulty="combos")
    kinds, combos = set(), set()
    for seed in range(300):
        env.reset(seed=seed)
        kinds.add(env.task.labels["kind"])
        combos.add(env.task.labels["combo"])
        # Requests list individual items only; the agent has to spot the combo itself.
        assert "combo" not in env.task.request.lower()
    assert kinds == set(COMBO_KINDS) and combos == set(COMBOS)


@pytest.mark.parametrize("seed", range(200))
def test_every_generated_scenario_is_solvable(seed):
    env = OnlineOrderingEnv(difficulty="combos")
    env.reset(seed=seed)
    task = env.task
    uses_combo = any(i in COMBOS for i in task.acceptable_carts[0])
    assert uses_combo == (task.labels["kind"] in ("exact", "with_extra", "multiple", "uneven")), seed
    for item, qty in task.acceptable_carts[0].items():
        env.step(f"add {item} {qty}")
    _, _, done, _, info = env.step("checkout")
    assert done and info["success"] and info["outcome"]["handling"] == "best_price"


def test_handling_agrees_with_success():
    import numpy as np

    from rle_online_ordering.menu import MENU

    class RandomAgent:
        def __init__(self, seed):
            self.rng = np.random.default_rng(seed)

        def reset(self):
            pass

        def act(self, obs):
            if self.rng.random() < 0.25:
                return "checkout"
            item = MENU[int(self.rng.integers(len(MENU)))].item_id
            return f"add {item} {int(self.rng.integers(1, 3))}"

    env = OnlineOrderingEnv(difficulty="combos", max_steps=8)
    for seed in range(300):
        r = run_episode(env, RandomAgent(seed), seed=seed)
        assert (r["outcome"]["handling"] == "best_price") == r["success"], (seed, r["outcome"])
