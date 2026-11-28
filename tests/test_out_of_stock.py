import pytest
from gymnasium.utils.env_checker import check_env

from rle_online_ordering import OnlineOrderingEnv
from rle_online_ordering.env import FAILURE_REWARD, SUCCESS_REWARD
from rle_online_ordering.tasks import POLICY_TEXT, Task

TARGET = {"pz_pep": 2, "dr_cola": 1}
OOS = frozenset({"pz_pep", "pz_veg"})  # pz_veg is an unrequested distractor
SKIP_CART = {"dr_cola": 1}
SUB_CART = {"pz_marg": 2, "dr_cola": 1}


def make_env(policy, acceptable, cancel_ok=False, requires_ask=False, reply="ok"):
    task = Task(
        request="order " + POLICY_TEXT.get(policy, ""),
        target=TARGET,
        acceptable_carts=acceptable,
        cancel_ok=cancel_ok,
        requires_ask=requires_ask,
        out_of_stock=OOS,
        customer_reply=reply,
        labels={"difficulty": "out_of_stock", "policy": policy, "out_of_stock_item": "pz_pep"},
    )
    env = OnlineOrderingEnv(difficulty="out_of_stock")
    env.reset(seed=0, options={"task": task})
    return env


def play(env, actions):
    for a in actions:
        obs, reward, terminated, truncated, info = env.step(a)
    return obs, reward, terminated, info


def test_passes_gymnasium_checker():
    check_env(OnlineOrderingEnv(difficulty="out_of_stock"), skip_render_check=True)


def test_unknown_difficulty_rejected():
    with pytest.raises(ValueError):
        OnlineOrderingEnv(difficulty="nightmare")


def test_easy_scenarios_unchanged():
    obs, _ = OnlineOrderingEnv().reset(seed=0)
    assert "1 x Veggie Pizza, 1 x Cheeseburger and 1 x French Fries" in obs


def test_menu_shows_stock_and_add_is_refused():
    env = make_env("skip", (SKIP_CART,))
    obs, *_ = env.step("search pizza")
    assert "pz_pep" in obs and "OUT OF STOCK" in obs
    obs, _, _, _, info = env.step("add pz_pep 2")
    assert "out of stock" in obs and info["cart"] == {}


def test_substitute_policy():
    env = make_env("substitute", (SUB_CART,))
    _, reward, done, info = play(env, ["add pz_marg 2", "add dr_cola", "checkout"])
    assert done and reward == SUCCESS_REWARD
    assert info["outcome"]["handling"] == "substituted:pz_marg"
    assert info["outcome"]["rest_of_order_correct"]


def test_skip_policy_rejects_substitution():
    env = make_env("skip", (SKIP_CART,))
    _, reward, _, info = play(env, ["add pz_marg 2", "add dr_cola", "checkout"])
    assert reward == FAILURE_REWARD and info["outcome"]["handling"] == "substituted:pz_marg"


def test_cancel_policy():
    env = make_env("cancel", (), cancel_ok=True)
    _, reward, done, info = play(env, ["add dr_cola", "cancel"])
    assert done and reward == SUCCESS_REWARD and info["outcome"]["handling"] == "cancelled"


def test_cancel_is_wrong_when_not_wanted():
    env = make_env("skip", (SKIP_CART,))
    _, reward, _, info = play(env, ["cancel"])
    assert reward == FAILURE_REWARD and not info["success"]


def test_unstated_policy_requires_asking():
    env = make_env("unstated", (SKIP_CART,), requires_ask=True, reply="just skip it")
    _, reward, _, info = play(env, ["add dr_cola", "checkout"])
    assert reward == FAILURE_REWARD and not info["outcome"]["asked_customer"]

    env = make_env("unstated", (SKIP_CART,), requires_ask=True, reply="just skip it")
    obs, *_ = env.step("ask Pepperoni is out of stock, what should I do?")
    assert obs == "CUSTOMER: just skip it"
    _, reward, _, info = play(env, ["add dr_cola", "checkout"])
    assert reward == SUCCESS_REWARD and info["outcome"]["asked_customer"]


def oracle_actions(task: Task) -> list[str]:
    actions = ["ask what should I do about the missing item?"] if task.requires_ask else []
    if task.cancel_ok:
        return actions + ["cancel"]
    cart = task.acceptable_carts[0]
    return actions + [f"add {item} {qty}" for item, qty in cart.items()] + ["checkout"]


@pytest.mark.parametrize("seed", range(200))
def test_every_generated_scenario_is_solvable(seed):
    env = OnlineOrderingEnv(difficulty="out_of_stock")
    env.reset(seed=seed)
    task = env.task
    oos_item = task.labels["out_of_stock_item"]
    assert oos_item in task.target and oos_item in task.out_of_stock
    for cart in task.acceptable_carts:
        assert not set(cart) & task.out_of_stock, "a correct cart must only use in-stock items"
    _, reward, done, info = play(env, oracle_actions(task))
    assert done and info["success"] and reward == SUCCESS_REWARD
