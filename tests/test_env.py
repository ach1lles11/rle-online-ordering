import gymnasium as gym
import pytest
from gymnasium.utils.env_checker import check_env

import rle_online_ordering
from rle_online_ordering import OnlineOrderingEnv, Task
from rle_online_ordering.env import FAILURE_REWARD, INVALID_PENALTY, STEP_PENALTY, SUCCESS_REWARD

TASK = Task(request="2 Cola and 1 Margherita Pizza", target={"dr_cola": 2, "pz_marg": 1})


@pytest.fixture
def env():
    env = OnlineOrderingEnv(max_steps=10)
    env.reset(seed=0, options={"task": TASK})
    return env


def test_passes_gymnasium_checker():
    check_env(OnlineOrderingEnv(), skip_render_check=True)


def test_registered_with_gymnasium():
    env = gym.make(rle_online_ordering.ENV_ID)
    obs, _ = env.reset(seed=1)
    assert obs.startswith("CUSTOMER:")


def test_seeding_is_deterministic():
    a, _ = OnlineOrderingEnv().reset(seed=42)
    b, _ = OnlineOrderingEnv().reset(seed=42)
    assert a == b


def test_correct_order_succeeds(env):
    for action in ["add dr_cola 2", "add pz_marg"]:
        _, reward, terminated, _, info = env.step(action)
        assert reward == STEP_PENALTY and not terminated and info["valid_action"]
    _, reward, terminated, truncated, info = env.step("checkout")
    assert (reward, terminated, truncated, info["success"]) == (SUCCESS_REWARD, True, False, True)


def test_wrong_order_fails(env):
    env.step("add dr_cola 1")
    _, reward, terminated, _, info = env.step("checkout")
    assert (reward, terminated, info["success"]) == (FAILURE_REWARD, True, False)


def test_remove_adjusts_cart(env):
    env.step("add dr_cola 3")
    _, _, _, _, info = env.step("remove dr_cola 1")
    assert info["cart"] == {"dr_cola": 2}
    _, _, _, _, info = env.step("remove dr_cola")
    assert info["cart"] == {}


@pytest.mark.parametrize("action", ["", "dance", "add nope", "add dr_cola 0", "remove dr_cola", "checkout", "search"])
def test_invalid_actions_are_penalized(env, action):
    _, reward, terminated, _, info = env.step(action)
    assert reward == INVALID_PENALTY and not terminated and not info["valid_action"]


def test_truncates_after_max_steps(env):
    for _ in range(9):
        _, _, _, truncated, _ = env.step("cart")
        assert not truncated
    _, _, terminated, truncated, _ = env.step("cart")
    assert truncated and not terminated
