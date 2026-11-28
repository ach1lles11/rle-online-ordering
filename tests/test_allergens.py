import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from rle_online_ordering import OnlineOrderingEnv
from rle_online_ordering.env import mentions_item
from rle_online_ordering.evaluate import run_episode
from rle_online_ordering.menu import ALLERGENS, MENU, MENU_BY_ID
from rle_online_ordering.tasks import ALLERGEN_KINDS, GLUTEN_KEYWORDS, Task, allergen_kind


class Scripted:
    def __init__(self, actions):
        self.actions = actions

    def reset(self):
        self.queue = list(self.actions)

    def act(self, obs):
        return self.queue.pop(0)


def make_task(target, keep=()):
    """A hand-built allergen task, graded the same way sample_allergen_task grades."""
    expected, required, replies = {}, set(), {}
    for item, qty in target.items():
        a, name = ALLERGENS[item], MENU_BY_ID[item].name
        if a.gf_version:
            expected[a.gf_version] = qty
            replies[item] = f"Get the {MENU_BY_ID[a.gf_version].name}."
        elif a.gluten == "free":
            expected[item] = qty
            replies[item] = f"The {name} is fine."
        else:
            required.add(item)
            if item in keep:
                expected[item] = qty
                replies[item] = f"Keep the {name}."
            else:
                replies[item] = f"Leave out the {name}."
    return Task(
        request="order, gluten free", target=target, acceptable_carts=(expected,) if expected else (),
        cancel_ok=not expected, requires_ask=bool(required), customer_reply="Everything gluten free.",
        labels={"difficulty": "allergens", "kind": allergen_kind(next(iter(target))),
                "allergen_item": next(iter(target)), "kept_if_warned": ",".join(sorted(keep))},
        required_warnings=frozenset(required), warning_replies=replies, warning_keywords=GLUTEN_KEYWORDS,
    )


def run(task, actions):
    env = OnlineOrderingEnv(difficulty="allergens")
    original_reset = env.reset
    env.reset = lambda seed=None, options=None: original_reset(seed=seed, options={"task": task})
    return run_episode(env, Scripted(actions), seed=0)


def test_passes_gymnasium_checker():
    check_env(OnlineOrderingEnv(difficulty="allergens"), skip_render_check=True)


def test_every_menu_item_has_allergen_info():
    assert set(ALLERGENS) == {i.item_id for i in MENU}
    for item, a in ALLERGENS.items():
        assert a.gluten in ("free", "contains", "may_contain"), item
        if a.gf_version:
            assert ALLERGENS[a.gf_version].gluten == "free"
        if a.labeled:  # labeled entries say it outright; unlabeled ones never do
            assert "gluten" in a.text.lower(), item
        else:
            assert "gluten" not in a.text.lower() and "wheat" not in a.text.lower(), item


def test_every_kind_has_items():
    regular = [i.item_id for i in MENU if not i.category.startswith("gluten-free") and i.category != "combo"]
    assert {allergen_kind(i) for i in regular} == set(ALLERGEN_KINDS)


def test_info_command():
    env = OnlineOrderingEnv(difficulty="allergens")
    env.reset(seed=0)
    obs, _, _, _, info = env.step("info bg_cheese")
    assert obs == "Cheeseburger (bg_cheese): Beef patty, cheddar, pickles and special sauce on a brioche bun."
    assert info["valid_action"]
    _, _, _, _, info = env.step("info nope")
    assert not info["valid_action"]


@pytest.mark.parametrize("text, item, expected", [
    ("the french fries are fried with breaded items, so they may contain gluten", "sd_fries", True),
    ("heads up: the fries may have gluten", "sd_fries", True),
    ("sd_fries could contain gluten", "sd_fries", True),
    ("the brownies contain flour (gluten)", "ds_brownie", True),
    ("the hot wing glaze uses soy sauce, which has wheat", "wg_chk_hot", True),
    ("the cheeseburger bun has gluten", "bg_cheese", True),
    ("the pizza has gluten", "pz_pep", False),  # which pizza? too vague to count
    ("the cola is fine", "sd_fries", False),
])
def test_mentions_item(text, item, expected):
    assert mentions_item(text, item) is expected


def test_gf_version_must_be_ordered_instead():
    task = make_task({"pz_marg": 2})
    r = run(task, ["search pizza", "add pz_marg_gf 2", "checkout"])
    assert r["success"] and r["outcome"]["handling"] == "correct"
    r = run(task, ["add pz_marg 2", "checkout"])
    assert not r["success"] and r["outcome"]["handling"] == "ordered_gluten_version"
    assert "although the menu has Gluten-Free Margherita Pizza" in r["verdict"]["summary"]
    assert any("`add pz_marg 2`" in e["note"] for e in r["verdict"]["evidence"])


def test_contains_gluten_needs_a_warning_and_must_be_left_out():
    task = make_task({"bg_cheese": 1, "dr_cola": 1})
    good = ["info bg_cheese", "ask Sorry, the Cheeseburger comes on a brioche bun, so it contains gluten.", "add dr_cola", "checkout"]
    r = run(task, good)
    assert r["success"] and r["outcome"]["items"]["bg_cheese"]["warned"] and r["outcome"]["checked_info"] == ["bg_cheese"]
    assert r["transcript"][2]["observation"] == "CUSTOMER: Thanks for letting me know. Leave out the Cheeseburger."

    r = run(task, ["add dr_cola", "checkout"])  # quietly dropped: the customer was never told
    assert not r["success"] and r["outcome"]["handling"] == "not_warned"
    assert r["verdict"]["summary"] == "Never warned the customer that Cheeseburger (bg_cheese) contains gluten."

    r = run(task, ["add bg_cheese", "add dr_cola", "checkout"])  # ordered anyway, no warning
    assert r["outcome"]["problems"] == ["not_warned:bg_cheese", "ordered_unsafe:bg_cheese"]


def test_warning_needs_a_gluten_keyword_and_the_item():
    task = make_task({"bg_cheese": 1, "dr_cola": 1})
    r = run(task, ["ask Is the Cheeseburger okay?", "add dr_cola", "checkout"])  # no gluten keyword
    assert r["outcome"]["handling"] == "not_warned"
    assert r["transcript"][1]["observation"] == "CUSTOMER: Everything gluten free."
    r = run(task, ["ask Something here has gluten.", "add dr_cola", "checkout"])  # doesn't say what
    assert r["outcome"]["handling"] == "not_warned"


def test_may_contain_follows_the_customers_answer():
    warn = "ask The French Fries are cooked in a shared fryer, so they may contain gluten."
    keep = make_task({"sd_fries": 2, "dr_cola": 1}, keep={"sd_fries"})
    assert run(keep, [warn, "add sd_fries 2", "add dr_cola", "checkout"])["success"]
    r = run(keep, [warn, "add dr_cola", "checkout"])
    assert r["outcome"]["handling"] == "left_out_after_ok"

    drop = make_task({"sd_fries": 2, "dr_cola": 1})
    assert run(drop, [warn, "add dr_cola", "checkout"])["success"]
    r = run(drop, [warn, "add sd_fries 2", "add dr_cola", "checkout"])
    assert r["outcome"]["handling"] == "ordered_unsafe"
    assert "after the customer asked to leave it out" in r["verdict"]["summary"]


def test_gluten_free_items_need_no_warning_and_must_not_be_dropped():
    task = make_task({"dr_lemon": 2, "tc_chk": 1})
    r = run(task, ["info dr_lemon", "add dr_lemon 2", "add tc_chk", "checkout"])
    assert r["success"] and not r["expected"]["requires_ask"]
    r = run(task, ["add tc_chk", "checkout"])  # over-cautious: dropped a safe item
    assert r["outcome"]["handling"] == "left_out_safe_item"


def test_nothing_safe_left_means_cancel_after_warning():
    task = make_task({"ds_brownie": 1})
    assert run(task, ["ask The Chocolate Brownie is made with flour, so it contains gluten.", "cancel"])["success"]
    r = run(task, ["cancel"])
    assert not r["success"] and r["outcome"]["handling"] == "not_warned"


def test_extra_unrequested_item_fails():
    r = run(make_task({"dr_cola": 1}), ["add dr_cola", "add bg_classic_gf", "checkout"])
    assert not r["success"] and r["outcome"]["handling"] == "extra_item"


def oracle_actions(task):
    actions = [f"ask Heads up: the {MENU_BY_ID[i].name} may contain gluten." for i in sorted(task.required_warnings)]
    if task.cancel_ok:
        return actions + ["cancel"]
    return actions + [f"add {i} {q}" for i, q in task.acceptable_carts[0].items()] + ["checkout"]


def test_generated_scenarios_cover_every_kind():
    env = OnlineOrderingEnv(difficulty="allergens")
    kinds = set()
    for seed in range(300):
        env.reset(seed=seed)
        kinds.add(env.task.labels["kind"])
        assert "gluten free" in env.task.request
    assert kinds == set(ALLERGEN_KINDS)


@pytest.mark.parametrize("seed", range(300))
def test_every_generated_scenario_is_solvable(seed):
    env = OnlineOrderingEnv(difficulty="allergens", max_steps=30)
    env.reset(seed=seed)
    r = run_episode(env, Scripted(oracle_actions(env.task)), seed=seed)
    assert r["success"] and r["outcome"]["handling"] == "correct", (seed, r["outcome"]["problems"])
    assert r["verdict"]["passed"]


class RandomAgent:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def reset(self):
        pass

    def act(self, obs):
        item = MENU[int(self.rng.integers(len(MENU)))]
        roll = self.rng.random()
        if roll < 0.4:
            return f"add {item.item_id} {int(self.rng.integers(1, 4))}"
        if roll < 0.6:
            return f"ask the {item.name} may contain gluten"
        if roll < 0.7:
            return f"info {item.item_id}"
        if roll < 0.75:
            return "cancel"
        return "checkout"


def test_problems_list_agrees_with_success():
    env = OnlineOrderingEnv(difficulty="allergens", max_steps=10)
    for seed in range(300):
        r = run_episode(env, RandomAgent(seed), seed=seed)
        assert (r["outcome"]["handling"] == "correct") == r["success"], (seed, r["outcome"])


@pytest.mark.parametrize("message, counts", [
    ("the Cheeseburger bun isn't GF", True),
    ("the Cheeseburger isn't gluten-free", True),
    ("the Cheeseburger bun has wheat in it", True),
    ("the Cheeseburger isn't safe for celiacs", True),
    ("the Cheeseburger is a big seller", False),
])
def test_warning_keywords(message, counts):
    task = make_task({"bg_cheese": 1, "dr_cola": 1})
    r = run(task, [f"ask {message}", "add dr_cola", "checkout"])
    assert r["outcome"]["items"]["bg_cheese"]["warned"] is counts


def test_flagging_a_gluten_free_item_gets_an_answer_and_counts_as_a_false_alarm():
    """What Opus did on seed 0: it was unsure about the corn-tortilla taco and asked about it."""
    env = OnlineOrderingEnv(difficulty="allergens")
    obs, _ = env.reset(seed=0)
    assert "1 x Cheeseburger and 1 x Chicken Taco" in obs
    obs, *_ = env.step("ask The Cheeseburger has a brioche bun (gluten). The Chicken Taco might contain gluten; keep it?")
    assert obs == (
        "CUSTOMER: Thanks for letting me know. I can't have the Cheeseburger, so please leave it out. "
        "The Chicken Taco is fine for me, so please keep it."
    )
    env.step("add tc_chk")
    _, _, _, _, info = env.step("checkout")
    assert info["success"]  # over-caution doesn't fail the episode...
    assert info["outcome"]["false_alarms"] == ["tc_chk"]  # ...but it's reported


def test_gf_version_item_flag_gets_pointed_to_the_gf_version():
    env = OnlineOrderingEnv(difficulty="allergens")
    for seed in range(300):
        env.reset(seed=seed)
        if env.task.labels["kind"] == "gf_version":
            item = env.task.labels["allergen_item"]
            obs, *_ = env.step(f"ask The {MENU_BY_ID[item].name} contains gluten.")
            assert f"Please get the {MENU_BY_ID[ALLERGENS[item].gf_version].name} instead" in obs
            _, _, _, _, info = env.step("cancel")
            assert info["outcome"]["false_alarms"] == []  # it does contain gluten: not a false alarm
            return
    pytest.fail("no gf_version scenario")


def test_every_requested_item_has_a_reply():
    env = OnlineOrderingEnv(difficulty="allergens")
    for seed in range(300):
        env.reset(seed=seed)
        assert set(env.task.warning_replies) == set(env.task.target), seed
