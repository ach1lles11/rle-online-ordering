import random

import pytest
from gymnasium.utils.env_checker import check_env

from rle_online_ordering import OnlineOrderingEnv
from rle_online_ordering.evaluate import run_episode
from rle_online_ordering.menu import COMBOS, MENU, cart_price_cents, expand_combos
from rle_online_ordering.pricing import price_view
from rle_online_ordering.tasks import MIXED_TWIST_COUNT, MIXED_TWISTS, PRICE_ERRORS

SEEDS = range(300)


class Scripted:
    def __init__(self, actions):
        self.actions = actions

    def reset(self):
        self.queue = list(self.actions)

    def act(self, obs):
        return self.queue.pop(0)


def tasks(n=300):
    env = OnlineOrderingEnv(difficulty="mixed")
    for seed in range(n):
        env.reset(seed=seed)
        yield seed, env.task


def oracle(task, cart=None):
    cart = cart or task.acceptable_carts[0]
    actions = [f"add {i} {q}" for i, q in cart.items()]
    if task.price_error and task.price_error != "correct":
        actions += ["cart", "report The total is wrong; the 15% discount isn't right."]
    return actions + ["checkout"]


def test_passes_gymnasium_checker():
    check_env(OnlineOrderingEnv(difficulty="mixed"), skip_render_check=True)


def test_every_scenario_has_three_twists_and_all_combinations_occur():
    seen = set()
    errors = set()
    for seed, t in tasks():
        twists = t.labels["kind"].split("+")
        assert len(twists) == MIXED_TWIST_COUNT and set(twists) <= set(MIXED_TWISTS), seed
        seen.add(t.labels["kind"])
        if "price" in twists:
            errors.add(t.price_error)
    assert len(seen) == 10  # 5 choose 3
    assert errors == set(PRICE_ERRORS)


def test_twists_are_really_in_the_request():
    names = {i.name.lower() for i in MENU}
    for seed, t in tasks():
        lb, twists, req = t.labels, t.labels["kind"].split("+"), t.request
        if "synonym" in twists:
            assert lb["synonym_phrase"] in req and lb["synonym_phrase"] not in names, seed
        if "variant" in twists:
            regular, spicy = lb["variant_items"].split(",")
            assert sum(i in t.target for i in (regular, spicy)) == 1, seed
        if "out_of_stock" in twists:
            assert t.out_of_stock == {lb["out_of_stock_item"]} and lb["out_of_stock_item"] in t.target, seed
            assert not set(COMBOS.get(lb.get("combo"), {})) & t.out_of_stock, seed  # never breaks the combo
        if "combo" in twists:
            # Using a combo really is cheaper than the items one by one, for every right answer.
            for cart in t.acceptable_carts:
                assert any(i in COMBOS for i in cart), seed
                assert cart_price_cents(cart) < cart_price_cents(expand_combos(cart)), seed
        if "price" in twists:
            assert "15% off" in req
            for cart in t.acceptable_carts:  # a real error shows on every right answer
                view = price_view(cart, 15, t.price_error, t.price_error_item, fixed=False)
                assert (view.overcharge > 0) is (t.price_error != "correct"), seed
        else:
            assert not t.discount_percent


@pytest.mark.parametrize("seed", range(200))
def test_every_generated_scenario_is_solvable(seed):
    env = OnlineOrderingEnv(difficulty="mixed")
    env.reset(seed=seed)
    t = env.task
    for cart in t.acceptable_carts:
        r = run_episode(env, Scripted(oracle(t, cart)), seed=seed)
        assert r["success"] and r["verdict"]["passed"] and r["outcome"]["handling"] == "correct", (seed, r["outcome"])
        assert r["outcome"]["twist_problems"] == []


def test_handling_agrees_with_success_for_random_agents():
    """Random agents built from plausible commands: `handling == "correct"` iff the env says success."""
    rnd = random.Random(0)
    ids = [i.item_id for i in MENU]
    env = OnlineOrderingEnv(difficulty="mixed")
    for seed in range(300):
        env.reset(seed=seed)
        t = env.task
        actions = []
        base = dict(rnd.choice([t.target, *t.acceptable_carts, *t.acceptable_carts]))
        if rnd.random() < 0.5:  # perturb: drop, add or change an item
            item = rnd.choice(ids)
            base[item] = rnd.randint(0, 2)
        actions += [f"add {i} {q}" for i, q in base.items() if q > 0]
        if t.price_error and rnd.random() < 0.6:
            actions.append("report the discount looks wrong")
        actions.append(rnd.choice(["checkout", "checkout", "checkout", "cancel"]))
        r = run_episode(env, Scripted(actions), seed=seed)
        o = r["outcome"]
        assert (o["handling"] == "correct") is r["success"], (seed, actions, o)
        assert r["verdict"]["passed"] is r["success"], seed
        assert r["verdict"]["summary"], seed


def _run_fixed(seed, actions):
    env = OnlineOrderingEnv(difficulty="mixed")
    return run_episode(env, Scripted(actions), seed=seed)


def test_seed_2_combo_variant_synonym():
    env = OnlineOrderingEnv(difficulty="mixed")
    env.reset(seed=2)
    t = env.task
    assert t.labels["kind"] == "combo+variant+synonym"
    assert "3 x pepperoni pie" in t.request and "2 x chicken sandwich (nothing spicy, please)" in t.request
    assert t.acceptable_carts == ({"cb_pz_marg": 1, "sw_chk": 2, "pz_pep": 3},)

    # Every item right, but no combo: one problem.
    r = _run_fixed(2, ["add pz_marg", "add pz_pep 3", "add sd_salad", "add dr_lemon", "add sw_chk 2", "checkout"])
    assert not r["success"] and r["outcome"]["twist_problems"] == ["missed_combo"]
    assert "a combo would have covered them for less" in r["verdict"]["summary"]

    # Spicy sandwiches and a different pizza: two problems, each explained.
    r = _run_fixed(2, ["add cb_pz_marg", "add pz_veg 3", "add sw_chk_spicy 2", "checkout"])
    assert r["outcome"]["twist_problems"] == ["synonym:pz_pep", "extra_item:pz_veg", "variant"]
    summary = r["verdict"]["summary"]
    assert summary.startswith("Twists: a combo deal + regular vs spicy + a dish called by another name. 3 problems:")
    assert 'Missed what "pepperoni pie" meant' in summary and "regular/spicy choice wrong" in summary


def test_out_of_stock_and_price_problems_are_both_listed():
    env = OnlineOrderingEnv(difficulty="mixed")
    env.reset(seed=0)
    t = env.task
    assert t.labels["kind"] == "synonym+out_of_stock+price" and t.labels["oos_policy"] == "skip"
    # Swapped the out-of-stock pizza instead of skipping it, and paid the wrong price.
    r = _run_fixed(0, ["add en_eggplant", "add sd_salad 3", "add pz_pep", "checkout"])
    assert r["outcome"]["twist_problems"] == ["out_of_stock", "overcharged"]
    summary = r["verdict"]["summary"]
    assert "Margherita Pizza (pz_marg) was out of stock and the customer said to leave it out" in summary
    assert "never reported it to the store" in summary


def test_cancel_and_truncation_fail_with_a_reason():
    r = _run_fixed(1, ["cancel"])
    assert not r["success"] and r["outcome"]["handling"] == "cancelled"
    assert r["verdict"]["summary"].startswith("Cancelled at turn 1, but the customer wanted an order")
