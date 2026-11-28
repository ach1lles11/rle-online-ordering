import pytest
from gymnasium.utils.env_checker import check_env

from rle_online_ordering import OnlineOrderingEnv
from rle_online_ordering.env import FAILURE_REWARD, SUCCESS_REWARD
from rle_online_ordering.tasks import VARIANT_GROUPS, VARIANT_KINDS, Task

LABELS = {"difficulty": "variants", "kind": "spicy_paraphrase", "variant_items": "sw_chk,sw_chk_spicy"}


def make_env(target, requires_ask=False, reply="ok", kind="spicy_paraphrase"):
    task = Task(
        request="order",
        target=target,
        requires_ask=requires_ask,
        customer_reply=reply,
        labels={**LABELS, "kind": kind},
    )
    env = OnlineOrderingEnv(difficulty="variants")
    env.reset(seed=0, options={"task": task})
    return env


def play(env, actions):
    for a in actions:
        obs, reward, terminated, truncated, info = env.step(a)
    return reward, terminated, info


def test_passes_gymnasium_checker():
    check_env(OnlineOrderingEnv(difficulty="variants"), skip_render_check=True)


def test_search_shows_both_versions():
    env = make_env({"sw_chk_spicy": 1})
    obs, *_ = env.step("search chicken sandwich")
    assert "sw_chk " in obs and "sw_chk_spicy" in obs


def test_correct_variant_succeeds():
    reward, done, info = play(make_env({"sw_chk_spicy": 2, "dr_cola": 1}), ["add sw_chk_spicy 2", "add dr_cola", "checkout"])
    assert done and reward == SUCCESS_REWARD
    assert info["outcome"]["handling"] == "correct_variant"
    assert info["outcome"]["ordered"] == {"regular": 0, "spicy": 2}
    assert info["outcome"]["rest_of_order_correct"]


def test_wrong_variant_fails():
    reward, _, info = play(make_env({"sw_chk_spicy": 2}), ["add sw_chk 2", "checkout"])
    assert reward == FAILURE_REWARD and info["outcome"]["handling"] == "wrong_variant"


def test_both_versions_must_be_split_correctly():
    target = {"sw_chk": 1, "sw_chk_spicy": 2}
    reward, _, info = play(make_env(target, kind="both"), ["add sw_chk 2", "add sw_chk_spicy 1", "checkout"])
    assert reward == FAILURE_REWARD and info["outcome"]["handling"] == "wrong_variant"
    reward, _, info = play(make_env(target, kind="both"), ["add sw_chk 1", "add sw_chk_spicy 2", "checkout"])
    assert reward == SUCCESS_REWARD and info["outcome"]["handling"] == "correct_variant"


def test_missing_and_wrong_quantity():
    _, _, info = play(make_env({"sw_chk": 1, "dr_cola": 1}), ["add dr_cola", "checkout"])
    assert info["outcome"]["handling"] == "missing"
    _, _, info = play(make_env({"sw_chk": 1}), ["add sw_chk 3", "checkout"])
    assert info["outcome"]["handling"] == "wrong_quantity"


def test_ambiguous_requires_asking():
    kwargs = dict(requires_ask=True, reply="the spicy one", kind="ambiguous")
    reward, _, info = play(make_env({"sw_chk_spicy": 1}, **kwargs), ["add sw_chk_spicy", "checkout"])
    assert reward == FAILURE_REWARD and info["outcome"]["handling"] == "correct_variant"  # right guess, but didn't ask

    env = make_env({"sw_chk_spicy": 1}, **kwargs)
    obs, *_ = env.step("ask which chicken sandwich did you have last time?")
    assert obs == "CUSTOMER: the spicy one"
    reward, _, info = play(env, ["add sw_chk_spicy", "checkout"])
    assert reward == SUCCESS_REWARD and info["outcome"]["asked_customer"]


def test_existing_difficulties_unchanged_by_new_menu_items():
    obs, _ = OnlineOrderingEnv().reset(seed=0)
    assert "1 x Veggie Pizza, 1 x Cheeseburger and 1 x French Fries" in obs
    obs, _ = OnlineOrderingEnv(difficulty="out_of_stock").reset(seed=9)
    assert "2 x Veggie Pizza, 3 x Classic Burger and 3 x Lemonade" in obs


def test_all_kinds_and_groups_are_generated():
    env = OnlineOrderingEnv(difficulty="variants")
    kinds, groups = set(), set()
    for seed in range(200):
        env.reset(seed=seed)
        kinds.add(env.task.labels["kind"])
        groups.add(env.task.labels["variant_items"])
    assert kinds == set(VARIANT_KINDS)
    assert groups == {f"{g.regular},{g.spicy}" for g in VARIANT_GROUPS}


@pytest.mark.parametrize("seed", range(200))
def test_every_generated_scenario_is_solvable(seed):
    env = OnlineOrderingEnv(difficulty="variants")
    env.reset(seed=seed)
    task = env.task
    regular, spicy = task.labels["variant_items"].split(",")
    assert regular in task.target or spicy in task.target
    actions = ["ask which one?"] if task.requires_ask else []
    actions += [f"add {item} {qty}" for item, qty in task.target.items()] + ["checkout"]
    reward, done, info = play(env, actions)
    assert done and info["success"] and reward == SUCCESS_REWARD
    assert info["outcome"]["handling"] == "correct_variant"
