import json

import pytest

from rle_online_ordering.report import build_rows, load, main, pooled_difficulty

USAGE = {"input_tokens": 1000, "output_tokens": 100, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}


def rec(model, seed, success, difficulty="variants", run_id="r1", requires_ask=False, asked=False, usage=USAGE):
    r = {
        "run_id": run_id, "model": model, "effort": "medium", "seed": seed, "success": success,
        "labels": {"difficulty": difficulty}, "steps": 4, "invalid_actions": 0,
        "expected": {"requires_ask": requires_ask}, "outcome": {"asked_customer": asked},
    }
    if usage is not None:
        r["usage"] = usage
    return r


def write(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def test_load_expands_globs_and_reports_missing(tmp_path):
    write(tmp_path / "results-a.jsonl", [rec("claude-opus-5-5", 0, True)])
    write(tmp_path / "results-b.jsonl", [rec("claude-opus-5-5", 1, False)])
    records, missing = load([str(tmp_path / "results*.jsonl"), str(tmp_path / "nope.jsonl")])
    assert len(records) == 2 and missing == [str(tmp_path / "nope.jsonl")]


def test_pooled_difficulty_across_runs_and_models():
    records = [
        # seed 0: opus passes twice, haiku fails once -> fail rates 0 and 1 -> 0.5
        rec("claude-opus-5-5", 0, True, run_id="r1"), rec("claude-opus-5-5", 0, True, run_id="r2"),
        rec("claude-haiku-5-5", 0, False),
        # seed 1: both pass -> 0
        rec("claude-opus-5-5", 1, True), rec("claude-haiku-5-5", 1, True),
        # seed 2: only opus ran it -> no difficulty
        rec("claude-opus-5-5", 2, False),
    ]
    assert pooled_difficulty(records) == {("variants", 0): 0.5, ("variants", 1): 0.0}


def test_rows_aggregate_runs_difficulties_and_cost():
    records = [
        rec("claude-opus-5-5", 0, True, run_id="r1"), rec("claude-opus-5-5", 1, True, run_id="r1"),
        rec("claude-opus-5-5", 0, True, difficulty="out_of_stock", run_id="r2", requires_ask=True, asked=True),
        rec("claude-haiku-5-5", 0, False, run_id="r3"), rec("claude-haiku-5-5", 1, True, run_id="r3"),
        rec("claude-haiku-5-5", 0, False, difficulty="out_of_stock", run_id="r3", requires_ask=True),
    ]
    rows = {r["model"]: r for r in build_rows(records)}
    opus, haiku = rows["claude-opus-5-5"], rows["claude-haiku-5-5"]
    assert (opus["runs"], opus["episodes"], opus["passes"]) == (2, 3, 3)
    assert opus["by_difficulty"] == {"variants": (2, 2), "out_of_stock": (1, 1)}
    assert opus["asked_needed"] == (1, 1) and haiku["asked_needed"] == (0, 1)
    # Only the two seeds haiku failed have weight; opus passed both, haiku neither.
    assert opus["weighted"] == 1.0 and haiku["weighted"] == 0.0
    assert opus["cost"] == pytest.approx(3 * (1000 * 4 + 100 * 20) / 1e6)
    assert opus["cost_per_pass"] == pytest.approx(opus["cost"] / 3)


def test_old_records_without_usage_are_flagged():
    rows = build_rows([rec("claude-opus-5-5", 0, True), rec("claude-opus-5-5", 1, True, usage=None)])
    assert rows[0]["cost"] == pytest.approx((1000 * 4 + 100 * 20) / 1e6) and not rows[0]["cost_complete"]


def test_single_model_has_no_weighted_score():
    rows = build_rows([rec("claude-opus-5-5", 0, True), rec("claude-opus-5-5", 1, False)])
    assert rows[0]["weighted"] is None


def test_main_prints_table_and_csv(tmp_path, capsys):
    write(tmp_path / "results-1.jsonl", [rec("claude-opus-5-5", 0, True), rec("claude-sonnet-5-5", 0, False)])
    csv_path = tmp_path / "summary.csv"
    assert main([str(tmp_path / "results*.jsonl"), "--csv", str(csv_path)]) == 0
    printed = capsys.readouterr().out
    assert "2 episodes from 1 file" in printed and "claude-sonnet-5-5" in printed
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("model,effort,interface,runs,episodes,passes,success_rate,weighted_success")
    assert len(lines) == 3


def test_main_with_no_results(tmp_path, capsys):
    assert main([str(tmp_path / "results*.jsonl")]) == 1
    captured = capsys.readouterr()
    assert "No saved results" in captured.out and "uv run rle-eval" in captured.out
    assert captured.err == ""  # an unmatched glob isn't reported as a missing file


def test_rle_eval_saves_by_default_and_appends(tmp_path, monkeypatch):
    """rle-eval writes a results file with per-episode usage that rle-report can read."""
    from rle_online_ordering import agents, evaluate

    class Fake:
        def __init__(self, model, effort, **_):
            self.usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}

        def reset(self):
            pass

        def act(self, obs):
            self.usage["input_tokens"] += 10
            return "checkout"

    monkeypatch.setattr(agents, "ClaudeAgent", Fake)
    monkeypatch.chdir(tmp_path)
    evaluate.main(["--episodes", "2"])
    saved = list(tmp_path.glob("results-easy-*.jsonl"))
    assert len(saved) == 1
    records = [json.loads(line) for line in saved[0].read_text().splitlines()]
    # Empty-cart checkout is invalid, so each episode runs all 20 steps: 200 tokens each, not cumulative.
    assert [r["usage"]["input_tokens"] for r in records] == [200, 200]

    out = tmp_path / "results-mine.jsonl"
    evaluate.main(["--episodes", "1", "--out", str(out)])
    evaluate.main(["--episodes", "1", "--out", str(out)])
    assert len(out.read_text().splitlines()) == 2  # appended, not overwritten

    evaluate.main(["--episodes", "1", "--no-save"])
    assert len(list(tmp_path.glob("results-*.jsonl"))) == 2
