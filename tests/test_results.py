import json

from rle_online_ordering.results import config_labels, main


def record(model, difficulty, seed, success, effort="low", kind="partial"):
    return {
        "model": model, "effort": effort, "interface": "tool", "seed": seed, "success": success,
        "labels": {"difficulty": difficulty, "kind": kind}, "outcome": {"handling": "correct" if success else "missed_combo"},
        "verdict": {"summary": "passed" if success else f"{model} missed the combo"},
    }


def write(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def test_grid_rows_columns_and_totals(tmp_path, capsys):
    write(tmp_path / "results-a.jsonl", [
        record("claude-opus-5-5", "mixed", 0, True), record("claude-haiku-5-5", "mixed", 0, False),
        record("claude-opus-5-5", "combos", 1, True), record("claude-haiku-5-5", "combos", 1, True),
    ])
    write(tmp_path / "results-b.jsonl", [record("claude-haiku-5-5", "mixed", 0, True)])  # a rerun
    assert main([str(tmp_path / "results*.jsonl"), "--why"]) == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    header = next(line for line in lines if line.startswith("difficulty"))
    assert header.split() == ["difficulty", "seed", "scenario", "haiku", "opus"]
    combos_row = next(line for line in lines if line.startswith("combos"))
    mixed_row = next(line for line in lines if line.startswith("mixed"))
    assert lines.index(combos_row) < lines.index(mixed_row)  # difficulty order, not alphabetical
    assert mixed_row.split() == ["mixed", "0", "partial", "1/2", "PASS"]
    assert next(line for line in lines if line.startswith("total")).split() == ["total", "2/3", "passed", "2/2", "passed"]
    assert "mixed seed 0, haiku: claude-haiku-5-5 missed the combo" in out


def test_failures_filter_and_models_filter(tmp_path, capsys):
    write(tmp_path / "results-a.jsonl", [
        record("claude-opus-5-5", "mixed", 0, True), record("claude-haiku-5-5", "mixed", 0, False),
        record("claude-opus-5-5", "mixed", 1, True), record("claude-haiku-5-5", "mixed", 1, True),
    ])
    main([str(tmp_path / "results*.jsonl"), "--failures"])
    out = capsys.readouterr().out
    assert "1 scenarios shown" in out and "mixed       1" not in out
    main([str(tmp_path / "results*.jsonl"), "--models", "opus", "--failures"])
    assert "No scenario was failed by any model." in capsys.readouterr().out


def test_labels_show_effort_only_when_it_differs():
    same = [("claude-opus-5-5", "low", "tool"), ("claude-haiku-5-5", "low", "tool")]
    assert list(config_labels(same).values()) == ["opus", "haiku"]
    mixed = [("claude-opus-5-5", "low", "tool"), ("claude-opus-5-5", "high", "tool")]
    assert list(config_labels(mixed).values()) == ["opus/low", "opus/high"]


def test_no_results(tmp_path, capsys):
    assert main([str(tmp_path / "results*.jsonl")]) == 1
    assert "No saved results" in capsys.readouterr().out


def test_csv(tmp_path):
    write(tmp_path / "results-a.jsonl", [record("claude-opus-5-5", "mixed", 0, True)])
    out = tmp_path / "grid.csv"
    main([str(tmp_path / "results*.jsonl"), "--csv", str(out)])
    assert out.read_text().splitlines() == ["difficulty,seed,scenario,opus", "mixed,0,partial,PASS"]
