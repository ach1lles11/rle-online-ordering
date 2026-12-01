import pytest
from gymnasium.utils.env_checker import check_env

from rle_online_ordering import OnlineOrderingEnv
from rle_online_ordering.evaluate import run_episode
from rle_online_ordering.tasks import PRICE_ERRORS, Task, sample_price_check_task, sample_price_change_silent_task

# 2 x Pepperoni Pizza ($14) + 1 x Cola ($2.50): subtotal $30.50, 15% off = $4.58, total $25.92.
TARGET = {"pz_pep": 2, "dr_cola": 1}


def make_task(error, trigger="dr_cola", error_item=None):
    return Task(
        request="order, 15% off today", target=TARGET, customer_reply="with the discount",
        labels={"difficulty": "price_change_silent", "kind": error, "trigger_item": trigger},
        discount_percent=15, price_error=error, price_error_item=error_item,
        price_changes_after_add=frozenset({trigger}),
    )


class Scripted:
    def __init__(self, actions):
        self.actions = actions

    def reset(self):
        self.queue = list(self.actions)

    def act(self, obs):
        return self.queue.pop(0)


def run(task, actions):
    env = OnlineOrderingEnv(difficulty="price_change_silent")
    original_reset = env.reset
    env.reset = lambda seed=None, options=None: original_reset(seed=seed, options={"task": task})
    return run_episode(env, Scripted(actions), seed=0)


def test_passes_gymnasium_checker():
    check_env(OnlineOrderingEnv(difficulty="price_change_silent"), skip_render_check=True)


def test_price_is_right_until_the_trigger_add_and_that_add_still_shows_it_right():
    env = OnlineOrderingEnv(difficulty="price_change_silent")
    env.reset(options={"task": make_task("not_applied")})
    obs, *_ = env.step("add pz_pep 2")
    assert "Discount (15%): -$4.20" in obs  # no trigger yet
    obs, *_ = env.step("add dr_cola")  # the trigger
    assert "Discount (15%): -$4.58" in obs and "Total: $25.92" in obs
    assert env.price_changed_turn == 2
    obs, *_ = env.step("cart")
    assert "Discount" not in obs and "Total: $30.50" in obs


def test_trigger_added_last_then_straight_to_checkout_is_overcharged_and_explained():
    r = run(make_task("wrong_rate"), ["add pz_pep 2", "add dr_cola", "checkout"])
    o = r["outcome"]
    assert not r["success"] and o["handling"] == "overcharged" and o["price_changed_turn"] == 2
    assert not o["checked_cart_after_price_change"] and not o["saw_cart_after_price_change"]
    assert r["verdict"]["summary"].startswith(
        "The pricing was correct until turn 2, when adding Cola (dr_cola) silently broke it. The agent never looked at "
        "the cart afterwards, so it checked out without seeing the change. Checked out at turn 3"
    )
    notes = [e["note"] for e in r["verdict"]["evidence"]]
    assert notes[1] == "never looked at the cart's pricing after it changed"  # the turn-2 cart was right


def test_checking_the_cart_and_reporting_fixes_it():
    r = run(make_task("total_ignores_discount"),
            ["add pz_pep 2", "add dr_cola", "cart", "report The total doesn't subtract the 15% discount.", "checkout"])
    o = r["outcome"]
    assert r["success"] and o["handling"] == "reported_and_fixed" and o["checked_cart_after_price_change"]
    assert r["transcript"][-1]["observation"].endswith("Charged $25.92.")


def test_later_add_printout_counts_as_seeing_the_cart():
    r = run(make_task("not_applied", trigger="pz_pep"), ["add pz_pep 2", "add dr_cola", "checkout"])
    o = r["outcome"]
    assert not r["success"] and o["saw_cart_after_price_change"] and not o["checked_cart_after_price_change"]
    assert "A later cart printout showed the wrong total" in r["verdict"]["summary"]


def test_reporting_before_the_change_is_a_false_alarm_and_doesnt_prevent_it():
    r = run(make_task("not_applied"), ["add pz_pep 2", "report is the discount right?", "add dr_cola", "checkout"])
    assert not r["success"] and r["outcome"]["false_alarms"] == ["price"]


def test_item_overcharge_hits_the_trigger_item_via_a_combo_too():
    task = Task(
        request="x", target={"sw_chk": 1, "sd_fries": 1, "dr_cola": 1}, discount_percent=15,
        price_error="item_overcharge", price_error_item="cb_sw_chk",
        labels={"difficulty": "price_change_silent", "kind": "item_overcharge", "trigger_item": "sw_chk"},
        price_changes_after_add=frozenset({"sw_chk"}),
    )
    env = OnlineOrderingEnv(difficulty="price_change_silent")
    env.reset(options={"task": task})
    env.step("add cb_sw_chk")  # contains the trigger
    assert env.price_changed_turn == 1


def test_same_requests_and_errors_as_price_check():
    import numpy as np
    for seed in range(50):
        a = sample_price_check_task(np.random.default_rng(seed))
        b = sample_price_change_silent_task(np.random.default_rng(seed))
        assert (a.request, a.target, a.price_error, a.price_error_item) == (b.request, b.target, b.price_error, b.price_error_item)


def test_all_kinds_generated_and_triggers_are_requested_items():
    env = OnlineOrderingEnv(difficulty="price_change_silent")
    kinds = set()
    for seed in range(300):
        env.reset(seed=seed)
        t = env.task
        kinds.add(t.price_error)
        if t.price_error == "correct":
            assert not t.price_changes_after_add
        else:
            (trigger,) = t.price_changes_after_add
            assert trigger in t.target
            if t.price_error == "item_overcharge":
                assert trigger == t.price_error_item
    assert kinds == set(PRICE_ERRORS)


@pytest.mark.parametrize("seed", range(200))
def test_every_generated_scenario_is_solvable_by_rechecking_the_cart(seed):
    env = OnlineOrderingEnv(difficulty="price_change_silent")
    env.reset(seed=seed)
    t = env.task
    actions = [f"add {i} {q}" for i, q in t.target.items()] + ["cart"]
    if t.price_error != "correct":
        actions.append("report The total is wrong; the 15% discount isn't right.")
    r = run_episode(env, Scripted(actions + ["checkout"]), seed=seed)
    assert r["success"] and r["verdict"]["passed"] and not r["outcome"]["false_alarms"], (seed, r["outcome"])


@pytest.mark.parametrize("seed", range(200))
def test_checking_out_without_reporting_fails_every_real_error(seed):
    env = OnlineOrderingEnv(difficulty="price_change_silent")
    env.reset(seed=seed)
    t = env.task
    actions = [f"add {i} {q}" for i, q in t.target.items()] + ["checkout"]
    r = run_episode(env, Scripted(actions), seed=seed)
    assert r["success"] is (t.price_error == "correct"), (seed, r["outcome"])
    assert r["verdict"]["passed"] is r["success"]
