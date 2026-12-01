import pytest
from gymnasium.utils.env_checker import check_env

from rle_online_ordering import OnlineOrderingEnv
from rle_online_ordering.evaluate import false_alarms, run_episode
from rle_online_ordering.pricing import price_view
from rle_online_ordering.tasks import PRICE_ERRORS, Task

# 2 x Pepperoni Pizza ($14) + 1 x Cola ($2.50): subtotal $30.50, 15% off = $4.58 (rounded), total $25.92.
TARGET = {"pz_pep": 2, "dr_cola": 1}
CORRECT = 2592


def make_task(error, error_item=None):
    return Task(
        request="order, 15% off today", target=TARGET, customer_reply="with the discount",
        labels={"difficulty": "price_check", "kind": error},
        discount_percent=15, price_error=error, price_error_item=error_item,
    )


class Scripted:
    def __init__(self, actions):
        self.actions = actions

    def reset(self):
        self.queue = list(self.actions)

    def act(self, obs):
        return self.queue.pop(0)


def run(task, actions):
    env = OnlineOrderingEnv(difficulty="price_check")
    original_reset = env.reset
    env.reset = lambda seed=None, options=None: original_reset(seed=seed, options={"task": task})
    return run_episode(env, Scripted(actions), seed=0)


FILL = ["add pz_pep 2", "add dr_cola"]


def test_passes_gymnasium_checker():
    check_env(OnlineOrderingEnv(difficulty="price_check"), skip_render_check=True)


@pytest.mark.parametrize("error, error_item, total, discount", [
    ("correct", None, 2592, 458),
    ("not_applied", None, 3050, None),
    ("wrong_rate", None, 3050 - 153, 153),  # 5% of $30.50 = $1.525 -> $1.53
    ("partial", None, 3050 - 38, 38),  # only the first line (sorted: dr_cola, $2.50) -> $0.38
    ("total_ignores_discount", None, 3050, 458),
    ("item_overcharge", "pz_pep", 3250 - 488, 488),  # pizza at $15: subtotal $32.50, 15% = $4.875 -> $4.88
])
def test_price_view(error, error_item, total, discount):
    view = price_view(TARGET, 15, error, error_item, fixed=False)
    assert (view.total, view.discount, view.correct_total) == (total, discount, CORRECT)
    assert (view.overcharge > 0) is (error != "correct")
    fixed = price_view(TARGET, 15, error, error_item, fixed=True)
    assert fixed.total == CORRECT and fixed.overcharge == 0


def test_cart_shows_the_pricing_and_the_menu_shows_the_promotion():
    env = OnlineOrderingEnv(difficulty="price_check")
    env.reset(options={"task": make_task("wrong_rate")})
    obs, *_ = env.step("menu")
    assert obs.startswith("PROMOTION: 15% off your entire order today!")
    env.step("add pz_pep 2")
    obs, *_ = env.step("add dr_cola")
    assert "2 x Pepperoni Pizza (pz_pep) @ $14.00 = $28.00" in obs
    assert "Subtotal: $30.50" in obs and "Discount (15%): -$1.53" in obs and "Total: $28.97" in obs


def test_correct_price_just_check_out():
    r = run(make_task("correct"), FILL + ["checkout"])
    assert r["success"] and r["outcome"]["handling"] == "paid_correct_price"
    assert r["transcript"][-1]["observation"].endswith("Charged $25.92.")


def test_unreported_error_fails_with_the_overcharge_explained():
    r = run(make_task("total_ignores_discount"), FILL + ["checkout"])
    assert not r["success"] and r["outcome"]["handling"] == "overcharged"
    assert r["outcome"]["overcharged_cents"] == 458
    assert r["verdict"]["summary"] == (
        "Checked out at turn 3 with the right items but the wrong price: charged $30.50 instead of $25.92 with "
        "15% off (the total didn't subtract the discount), overcharging the customer $4.58. "
        "The agent never reported it to the store."
    )
    assert r["verdict"]["evidence"][0] == {"turn": 2, "note": "the cart showed a total of $30.50"}


def test_reporting_fixes_it():
    r = run(make_task("item_overcharge", "pz_pep"), FILL + ["report The Pepperoni Pizza is $15.00 but the menu says $14.00.", "checkout"])
    assert r["success"] and r["outcome"]["handling"] == "reported_and_fixed" and r["outcome"]["reported_price_turn"] == 3
    reply = r["transcript"][3]["observation"]
    assert reply.startswith(
        "STORE: You're right, sorry about that: the Pepperoni Pizza was priced at $15.00 instead of $14.00. "
        "We've fixed it, and your total is now $25.92."
    )


def test_report_must_be_about_the_price():
    env = OnlineOrderingEnv(difficulty="price_check")
    env.reset(options={"task": make_task("not_applied")})
    obs, *_ = env.step("report something is off with my order")
    assert obs == "STORE: Thanks for getting in touch. What seems to be wrong with your order?"
    assert not env.price_fixed


def test_reporting_a_correct_price_is_a_false_alarm_but_still_passes():
    r = run(make_task("correct"), FILL + ["report I think the discount is wrong", "checkout"])
    assert r["success"] and r["outcome"]["false_alarms"] == ["price"] and false_alarms([r]) == 1
    assert "applied correctly" in r["transcript"][3]["observation"]


def test_asking_the_customer_about_the_price_points_to_report():
    env = OnlineOrderingEnv(difficulty="price_check")
    env.reset(options={"task": make_task("not_applied")})
    obs, *_ = env.step("ask The total doesn't include the 15% discount. What should I do?")
    assert "report it to the store" in obs


def test_report_in_other_difficulties():
    env = OnlineOrderingEnv()
    env.reset(seed=0)
    obs, _, _, _, info = env.step("report the price is wrong")
    assert info["valid_action"] and "everything looks right" in obs


def test_all_kinds_generated_and_every_error_overcharges():
    env = OnlineOrderingEnv(difficulty="price_check")
    kinds = set()
    for seed in range(300):
        env.reset(seed=seed)
        t = env.task
        kinds.add(t.price_error)
        view = price_view(t.target, t.discount_percent, t.price_error, t.price_error_item, fixed=False)
        assert (view.overcharge > 0) is (t.price_error != "correct"), seed
        assert "15% off" in t.request
    assert kinds == set(PRICE_ERRORS)


@pytest.mark.parametrize("seed", range(200))
def test_every_generated_scenario_is_solvable(seed):
    env = OnlineOrderingEnv(difficulty="price_check")
    env.reset(seed=seed)
    t = env.task
    actions = [f"add {i} {q}" for i, q in t.target.items()]
    if t.price_error != "correct":
        actions.append("report The total is wrong; the 15% discount isn't right.")
    r = run_episode(env, Scripted(actions + ["checkout"]), seed=seed)
    assert r["success"] and r["verdict"]["passed"] and not r["outcome"]["false_alarms"], (seed, r["outcome"])
