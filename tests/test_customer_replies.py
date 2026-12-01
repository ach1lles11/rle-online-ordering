"""The customer's answer to `ask` must spell out the correct outcome with exact menu names.

The simulated customer doesn't read the agent's question, so its reply has to work as an answer to
anything, including a yes/no confirmation like "Hot Chicken Wings, right?".
"""

import pytest

from rle_online_ordering import OnlineOrderingEnv
from rle_online_ordering.menu import MENU_BY_ID
from rle_online_ordering.tasks import DIFFICULTIES


def tasks(difficulty, n=200):
    env = OnlineOrderingEnv(difficulty=difficulty)
    for seed in range(n):
        env.reset(seed=seed)
        yield seed, env.task


@pytest.mark.parametrize("difficulty", DIFFICULTIES)
def test_reply_states_the_correct_outcome(difficulty):
    for seed, task in tasks(difficulty):
        reply = task.customer_reply
        if not task.reply_reveals_answer:
            # The answer would give the solution away (combos to order, what contains gluten), so the
            # reply restates the request instead: every requested item, by exact name.
            for item, qty in task.target.items():
                assert f"{qty} x {MENU_BY_ID[item].name}" in reply, (seed, item, reply)
            continue
        if task.cancel_ok:
            assert "cancel" in reply.lower(), (seed, reply)
            continue
        if len(task.acceptable_carts) == 1:
            # One right answer: every item and quantity is named exactly.
            for item, qty in task.acceptable_carts[0].items():
                assert f"{qty} x {MENU_BY_ID[item].name}" in reply, (seed, item, reply)
        else:
            # Substitute policy: every acceptable substitute is named, and so is the rest of the order.
            # Out-of-stock / limited-stock: the item being replaced
            oos_item = task.labels.get("out_of_stock_item") or task.labels["short_item"]
            for cart in task.acceptable_carts:
                for item in cart:
                    assert MENU_BY_ID[item].name in reply, (seed, item, reply)
            for item, qty in task.target.items():
                if item != oos_item:
                    assert f"{qty} x {MENU_BY_ID[item].name}" in reply, (seed, item, reply)


def test_reply_never_names_an_out_of_stock_item_as_the_answer():
    for seed, task in tasks("out_of_stock"):
        for item in task.out_of_stock:
            name = MENU_BY_ID[item].name
            # It may mention the missing item ("Instead of the Cola..."), but never ask for a quantity of it.
            assert f"x {name}" not in task.customer_reply, (seed, task.customer_reply)


def test_the_case_sonnet_failed_now_gets_a_usable_answer():
    """Variants seed 18: '3 x spicy chicken wings' when the menu says 'Hot Chicken Wings'."""
    env = OnlineOrderingEnv(difficulty="variants")
    obs, _ = env.reset(seed=18)
    assert "3 x spicy chicken wings" in obs
    obs, *_ = env.step("ask Should I order 3 x Hot Chicken Wings, yes or no?")
    assert obs == "CUSTOMER: To be clear, I'd like 3 x Hot Chicken Wings."
