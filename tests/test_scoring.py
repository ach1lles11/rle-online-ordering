import pytest

from rle_online_ordering.agents import MODEL_ALIASES
from rle_online_ordering.scoring import PRICES, cost_usd, format_rate, format_usd, intervals_overlap, wilson_interval


def test_wilson_matches_known_values():
    lo, hi = wilson_interval(17, 20)  # 85%
    assert lo == pytest.approx(0.640, abs=0.001) and hi == pytest.approx(0.948, abs=0.001)


def test_wilson_edges_stay_in_range():
    assert wilson_interval(0, 10)[0] == 0.0 and wilson_interval(0, 10)[1] > 0.25
    assert wilson_interval(10, 10)[1] == 1.0 and wilson_interval(10, 10)[0] < 0.75
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_interval_narrows_with_more_episodes():
    narrow = wilson_interval(85, 100)
    wide = wilson_interval(17, 20)
    assert narrow[1] - narrow[0] < wide[1] - wide[0]


def test_overlap_reflects_sample_size():
    assert intervals_overlap((17, 20), (15, 20))  # 85% vs 75% on 20 episodes: too close to call
    assert not intervals_overlap((95, 100), (50, 100))


def test_format_rate():
    assert format_rate(17, 20) == "17/20 85% (64-95%)"
    assert format_rate(0, 0) == "-"


def test_cost_counts_every_usage_field():
    usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000,
             "cache_creation_input_tokens": 1_000_000, "cache_read_input_tokens": 1_000_000}
    assert cost_usd("claude-opus-5-5", usage) == pytest.approx(4 + 20 + 5 + 0.20)
    assert cost_usd("claude-sonnet-5-5", usage) == pytest.approx(2 + 10 + 2.50 + 0.10)
    assert cost_usd("claude-haiku-5-5", usage) == pytest.approx(0.10 + 0.50 + 0.125 + 0.01)


def test_cost_unknown_model_and_missing_fields():
    assert cost_usd("claude-unknown", {"input_tokens": 5}) is None
    assert cost_usd("claude-opus-5-5", {"output_tokens": 50_000}) == pytest.approx(1.0)


def test_every_alias_has_a_price():
    assert set(MODEL_ALIASES.values()) <= set(PRICES)


def test_format_usd():
    assert format_usd(None) == "n/a"
    assert format_usd(0.0042) == "$0.0042"
    assert format_usd(1.234) == "$1.23"


from rle_online_ordering.scoring import measured_difficulty, weighted_success  # noqa: E402


def test_measured_difficulty_is_share_of_models_failing():
    passes = {
        "a": [True, True, False, True],
        "b": [True, False, False, True],
        "c": [True, True, False, False],
    }
    assert measured_difficulty(passes) == pytest.approx([0.0, 1 / 3, 1.0, 1 / 3])


def test_weighted_success_ignores_scenarios_everyone_passed():
    difficulty = [0.0, 1 / 3, 1.0, 1 / 3]  # total weight 5/3
    assert weighted_success([True, True, False, True], difficulty) == pytest.approx((2 / 3) / (5 / 3))
    # Passing only the easy scenario (that everyone passed) earns nothing.
    assert weighted_success([True, False, False, False], difficulty) == 0.0
    # Passing the scenario everyone else failed is worth the most.
    assert weighted_success([False, False, True, False], difficulty) == pytest.approx(1.0 / (5 / 3))


def test_weighted_success_undefined_when_all_models_pass_everything():
    assert weighted_success([True, True], [0.0, 0.0]) is None


def test_easy_scenarios_no_longer_inflate_the_score():
    # Both models pass 8 shared easy scenarios; on 2 hard ones, only "strong" passes.
    strong = [True] * 8 + [True, True]
    weak = [True] * 8 + [False, False]
    difficulty = measured_difficulty({"strong": strong, "weak": weak})
    assert sum(strong) / 10 == 1.0 and sum(weak) / 10 == 0.8  # raw rates look close
    assert weighted_success(strong, difficulty) == 1.0 and weighted_success(weak, difficulty) == 0.0
