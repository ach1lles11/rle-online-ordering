"""Combos in every difficulty: an equivalent combo counts as correct, and combos obey their parts' stock."""

from rle_online_ordering import OnlineOrderingEnv, Task
from rle_online_ordering.evaluate import run_episode

MEAL = {"sw_chk": 1, "sd_fries": 1, "dr_cola": 1}  # = cb_sw_chk


class Scripted:
    def __init__(self, actions):
        self.actions = actions

    def reset(self):
        self.queue = list(self.actions)

    def act(self, obs):
        return self.queue.pop(0)


def run(task, actions, difficulty="easy"):
    env = OnlineOrderingEnv(difficulty=difficulty)
    original_reset = env.reset
    env.reset = lambda seed=None, options=None: original_reset(seed=seed, options={"task": task})
    return run_episode(env, Scripted(actions), seed=0)


def test_the_order_sonnet_was_failed_for_now_passes():
    """price_check seed 5: 2 x Margherita Pizza, 1 x Side Salad, 3 x Lemonade. Sonnet used the pizza combo."""
    env = OnlineOrderingEnv(difficulty="price_check")
    env.reset(seed=5)
    assert env.task.target == {"pz_marg": 2, "sd_salad": 1, "dr_lemon": 3} and env.task.price_error == "correct"
    r = run_episode(env, Scripted(["add cb_pz_marg", "add pz_marg", "add dr_lemon 2", "checkout"]), seed=5)
    assert r["success"] and r["outcome"]["handling"] == "paid_correct_price"
    assert r["outcome"]["charged_cents"] == 3060  # $1.70 less than the items separately ($32.30)


def test_equivalent_combo_passes_but_extra_items_dont():
    task = Task(request="x", target=MEAL)
    assert run(task, ["add cb_sw_chk", "checkout"])["success"]
    task = Task(request="x", target={"sw_chk": 1, "sd_fries": 1})  # no drink wanted
    assert not run(task, ["add cb_sw_chk", "checkout"])["success"]  # the combo's Cola wasn't asked for


def test_combo_is_unavailable_when_a_part_is_out_of_stock():
    task = Task(request="x", target={"sw_chk": 1, "sd_fries": 1}, out_of_stock=frozenset({"dr_cola"}))
    env = OnlineOrderingEnv()
    env.reset(options={"task": task})
    obs, _, _, _, info = env.step("add cb_sw_chk")
    assert obs == "Sorry, the Chicken Sandwich Combo is unavailable: Cola is out of stock." and info["cart"] == {}


def test_combos_use_up_limited_stock():
    task = Task(request="x", target={"sd_fries": 3}, stock={"sd_fries": 2})
    env = OnlineOrderingEnv()
    env.reset(options={"task": task})
    env.step("add cb_sw_chk")  # uses one of the two fries
    obs, *_ = env.step("add sd_fries 3")
    assert obs.startswith("Only 1 x French Fries was left, so 1 was added (you asked for 3).")
    obs, *_ = env.step("add cb_bg_cheese")
    assert obs.startswith("Sorry, there are no more Cheeseburger Combo left.")


def test_sell_out_at_checkout_removes_a_combo_with_the_item():
    task = Task(request="x", target=MEAL, acceptable_carts=({"sw_chk": 1, "sd_fries": 1},),
                sells_out_at_checkout=frozenset({"dr_cola"}),
                labels={"difficulty": "sells_out", "policy": "skip", "out_of_stock_item": "dr_cola"})
    env = OnlineOrderingEnv(difficulty="sells_out")
    env.reset(options={"task": task})
    env.step("add cb_sw_chk")
    obs, _, done, _, info = env.step("checkout")
    assert not done and "Chicken Sandwich Combo sold out" in obs and info["cart"] == {}


def test_silent_sell_out_hits_a_combo_with_the_item():
    task = Task(request="x", target=MEAL, sells_out_after_add=frozenset({"dr_cola"}),
                labels={"difficulty": "sells_out_silent", "policy": "skip", "out_of_stock_item": "dr_cola"})
    env = OnlineOrderingEnv(difficulty="sells_out_silent")
    env.reset(options={"task": task})
    obs, *_ = env.step("add cb_sw_chk")
    assert obs.startswith("Added 1 x Chicken Sandwich Combo.")
    assert env.cart == {} and "dr_cola" in env.out_of_stock
    obs, *_ = env.step("add cb_bg_cheese")  # another combo with Cola: now unavailable too
    assert "unavailable: Cola is out of stock" in obs


def test_classifiers_see_the_items_inside_a_combo():
    task = Task(request="x", target=MEAL,
                labels={"difficulty": "variants", "kind": "regular_plain", "variant_items": "sw_chk,sw_chk_spicy"})
    r = run(task, ["add cb_sw_chk", "checkout"], difficulty="variants")
    assert r["success"] and r["outcome"]["handling"] == "correct_variant"
    assert r["final_cart"] == {"cb_sw_chk": 1}  # the record still shows what was really ordered
