import pytest
from gymnasium.utils.env_checker import check_env

from rle_online_ordering import OnlineOrderingEnv, Task
from rle_online_ordering.evaluate import run_episode
from rle_online_ordering.menu import MENU, MENU_BY_ID
from rle_online_ordering.tasks import SYNONYM_KINDS, SYNONYMS


def make_task(item="en_eggplant", phrase="parmigiana di melanzane", kind="foreign", target=None):
    return Task(
        request=f"Hi! Please order 2 x {phrase} for me.",
        target=target or {item: 2},
        labels={"difficulty": "synonyms", "kind": kind, "synonym_item": item, "synonym_phrase": phrase},
    )


class Scripted:
    def __init__(self, actions):
        self.actions = actions

    def reset(self):
        self.queue = list(self.actions)

    def act(self, obs):
        return self.queue.pop(0)


def run(task, actions):
    env = OnlineOrderingEnv(difficulty="synonyms")
    original_reset = env.reset
    env.reset = lambda seed=None, options=None: original_reset(seed=seed, options={"task": task})
    return run_episode(env, Scripted(actions), seed=0)


def test_passes_gymnasium_checker():
    check_env(OnlineOrderingEnv(difficulty="synonyms"), skip_render_check=True)


def test_synonym_table_is_sound():
    names = [i.name.lower() for i in MENU]
    kinds = set()
    for item, entries in SYNONYMS.items():
        assert item in MENU_BY_ID
        for kind, phrase in entries:
            kinds.add(kind)
            assert kind in SYNONYM_KINDS
            # The phrase must not just be a menu name, or it isn't testing anything.
            assert phrase.lower() not in names, phrase
    assert kinds == set(SYNONYM_KINDS)


def test_both_parmigianas_are_on_the_menu_and_searchable():
    env = OnlineOrderingEnv(difficulty="synonyms")
    env.reset(seed=0)
    obs, *_ = env.step("search parmigiana")
    assert "Eggplant Parmigiana" in obs and "Chicken Parmigiana" in obs


def test_correct_item_passes():
    r = run(make_task(), ["menu", "add en_eggplant 2", "checkout"])
    assert r["success"] and r["outcome"]["handling"] == "correct_item"


def test_confusing_the_two_parmigianas_is_explained():
    r = run(make_task(), ["add en_chicken 2", "checkout"])
    assert not r["success"]
    assert r["outcome"]["handling"] == "wrong_item:en_chicken"
    assert r["verdict"]["summary"].startswith(
        'Took "parmigiana di melanzane" to mean Chicken Parmigiana (en_chicken), but it means Eggplant Parmigiana (en_eggplant).'
    )


def test_missing_and_wrong_quantity():
    task = make_task(target={"en_eggplant": 2, "dr_cola": 1})
    r = run(task, ["add dr_cola", "checkout"])
    assert r["outcome"]["handling"] == "missing" and "Didn't order" in r["verdict"]["summary"]
    r = run(task, ["add dr_cola", "add en_eggplant 1", "checkout"])
    assert r["outcome"]["handling"] == "wrong_quantity" and r["outcome"]["rest_of_order_correct"]


def test_wrong_item_that_is_also_in_the_order():
    # "fries" misread as more Cola, which the customer also ordered: still a wrong item, not "missing".
    task = make_task(item="sd_fries", phrase="fries", kind="abbreviation", target={"sd_fries": 1, "dr_cola": 1})
    r = run(task, ["add dr_cola 2", "checkout"])
    assert r["outcome"]["handling"] == "wrong_item:dr_cola" and r["outcome"]["rest_of_order_correct"]


def test_every_synonym_and_kind_is_generated():
    env = OnlineOrderingEnv(difficulty="synonyms")
    phrases, kinds = set(), set()
    for seed in range(300):
        env.reset(seed=seed)
        phrases.add(env.task.labels["synonym_phrase"])
        kinds.add(env.task.labels["kind"])
        # The request uses the alternate name, never the menu name, for the synonym item.
        assert MENU_BY_ID[env.task.labels["synonym_item"]].name not in env.task.request
    assert phrases == {p for entries in SYNONYMS.values() for _, p in entries}
    assert kinds == set(SYNONYM_KINDS)


def test_parmigiana_di_melanzane_is_in_the_scenarios():
    env = OnlineOrderingEnv(difficulty="synonyms")
    for seed in range(300):
        obs, _ = env.reset(seed=seed)
        if "parmigiana di melanzane" in obs:
            assert env.task.labels["synonym_item"] == "en_eggplant"
            return
    pytest.fail("no scenario used 'parmigiana di melanzane'")


@pytest.mark.parametrize("seed", range(200))
def test_every_generated_scenario_is_solvable(seed):
    env = OnlineOrderingEnv(difficulty="synonyms")
    env.reset(seed=seed)
    task = env.task
    for item, qty in task.target.items():
        env.step(f"add {item} {qty}")
    _, reward, done, _, info = env.step("checkout")
    assert done and info["success"] and info["outcome"]["handling"] == "correct_item"
