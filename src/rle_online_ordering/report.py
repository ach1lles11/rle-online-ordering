"""Aggregate scores per model across all saved runs: `uv run rle-report [files or globs...]`.

Reads the JSONL files rle-eval saves (default: every results*.jsonl in the current folder) and
prints one row per model and effort, combining every run and difficulty.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from .evaluate import ask_stats, false_alarms
from .scoring import cost_usd, format_rate, format_usd

Config = tuple[str, str, str]  # (model, effort, interface)
Scenario = tuple[str, int]  # (difficulty, seed): the same scenario for every model


def load(patterns: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    """Read every record from files matching `patterns`. Expands globs itself (PowerShell doesn't)."""
    # A literal path that doesn't exist is reported as missing; a glob that matches nothing isn't.
    paths = sorted({p for pattern in patterns for p in (glob.glob(pattern) or ([] if glob.has_magic(pattern) else [pattern]))})
    records, missing = [], []
    for path in paths:
        if not Path(path).is_file():
            missing.append(path)
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    record["_file"] = path
                    records.append(record)
    return records, missing


def config_of(r: dict[str, Any]) -> Config:
    # Records saved before the tool interface existed used plain text.
    return (r.get("model", "unknown"), r.get("effort", "?"), r.get("interface", "text"))


def scenario_of(r: dict[str, Any]) -> Scenario:
    return (r["labels"].get("difficulty", "easy"), r["seed"])


def pooled_difficulty(records: list[dict[str, Any]]) -> dict[Scenario, float]:
    """Difficulty of each scenario across all runs: the average failure rate of the model configs
    that ran it. A config that ran a scenario several times counts once, by its own failure rate.
    Only scenarios run by at least 2 configs get a difficulty (one config can't measure it)."""
    outcomes: dict[Scenario, dict[Config, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        outcomes[scenario_of(r)][config_of(r)].append(r["success"])
    difficulty = {}
    for scenario, by_config in outcomes.items():
        if len(by_config) >= 2:
            fail_rates = [1 - sum(passes) / len(passes) for passes in by_config.values()]
            difficulty[scenario] = sum(fail_rates) / len(fail_rates)
    return difficulty


def build_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    difficulty = pooled_difficulty(records)
    by_config: dict[Config, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_config[config_of(r)].append(r)

    rows = []
    for (model, effort, interface), rs in sorted(by_config.items()):
        n, passes = len(rs), sum(r["success"] for r in rs)

        # Difficulty-weighted success over the scenarios this config ran that have a difficulty.
        weight = earned = 0.0
        for r in rs:
            d = difficulty.get(scenario_of(r))
            if d:
                weight += d
                earned += d * r["success"]

        usage_known = [r for r in rs if "usage" in r]
        cost = None
        if usage_known and cost_usd(model, {}) is not None:
            cost = sum(cost_usd(model, r["usage"]) for r in usage_known)
        asks = ask_stats(rs)
        by_difficulty: dict[str, tuple[int, int]] = {}
        for r in rs:
            key = scenario_of(r)[0]
            wins, total = by_difficulty.get(key, (0, 0))
            by_difficulty[key] = (wins + r["success"], total + 1)

        rows.append({
            "model": model,
            "effort": effort,
            "interface": interface,
            "runs": len({(r.get("run_id"), r.get("_file")) for r in rs}),
            "episodes": n,
            "passes": passes,
            "success": format_rate(passes, n),
            "weighted": earned / weight if weight else None,
            "by_difficulty": by_difficulty,
            "asked_needed": asks["needed"],
            "asked_not_needed": asks["not_needed"],
            "mean_steps": sum(r["steps"] for r in rs) / n,
            "invalid_per_episode": sum(r["invalid_actions"] for r in rs) / n,
            "format_slips_per_episode": sum(r.get("format_slips", 0) for r in rs) / n,
            "false_alarms_per_episode": false_alarms(rs) / n,
            "cost": cost,
            "cost_complete": len(usage_known) == n,
            "cost_per_pass": cost / passes if cost is not None and passes else None,
        })
    return rows


def _cost_text(row: dict[str, Any], key: str) -> str:
    text = format_usd(row[key])
    return text + "*" if row[key] is not None and not row["cost_complete"] else text


def print_table(rows: list[dict[str, Any]]) -> None:
    difficulties = sorted({d for row in rows for d in row["by_difficulty"]})
    columns = [
        ("model", lambda r: r["model"]),
        ("effort", lambda r: r["effort"]),
        ("interface", lambda r: r["interface"]),
        ("runs", lambda r: str(r["runs"])),
        ("episodes", lambda r: str(r["episodes"])),
        ("success (95% CI)", lambda r: r["success"]),
        ("weighted", lambda r: f"{r['weighted']:.0%}" if r["weighted"] is not None else "n/a"),
        *[(d, lambda r, d=d: format_rate(*r["by_difficulty"][d]) if d in r["by_difficulty"] else "-") for d in difficulties],
        ("asked when needed", lambda r: format_rate(*r["asked_needed"])),
        ("asked, not needed", lambda r: format_rate(*r["asked_not_needed"])),
        ("steps", lambda r: f"{r['mean_steps']:.1f}"),
        ("invalid/ep", lambda r: f"{r['invalid_per_episode']:.2f}"),
        ("format slips/ep", lambda r: f"{r['format_slips_per_episode']:.2f}"),
        ("false alarms/ep", lambda r: f"{r['false_alarms_per_episode']:.2f}"),
        ("cost", lambda r: _cost_text(r, "cost")),
        ("cost/pass", lambda r: _cost_text(r, "cost_per_pass")),
    ]
    cells = [[fmt(r) for _, fmt in columns] for r in rows]
    widths = [max(len(name), *(len(c[i]) for c in cells)) for i, (name, _) in enumerate(columns)]
    print("  ".join(name.ljust(w) for (name, _), w in zip(columns, widths)))
    print("  ".join("-" * w for w in widths))
    for c in cells:
        print("  ".join(v.ljust(w) for v, w in zip(c, widths)))


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    difficulties = sorted({d for row in rows for d in row["by_difficulty"]})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "effort", "interface", "runs", "episodes", "passes", "success_rate", "weighted_success",
                    *[f"{d}_success_rate" for d in difficulties],
                    "asked_when_needed_rate", "asked_when_not_needed_rate", "mean_steps",
                    "invalid_per_episode", "format_slips_per_episode", "false_alarms_per_episode",
                    "cost_usd", "cost_per_pass_usd"])
        rate = lambda pair: round(pair[0] / pair[1], 4) if pair[1] else ""  # noqa: E731
        for r in rows:
            w.writerow([
                r["model"], r["effort"], r["interface"], r["runs"], r["episodes"], r["passes"], rate((r["passes"], r["episodes"])),
                "" if r["weighted"] is None else round(r["weighted"], 4),
                *[rate(r["by_difficulty"].get(d, (0, 0))) for d in difficulties],
                rate(r["asked_needed"]), rate(r["asked_not_needed"]), round(r["mean_steps"], 2),
                round(r["invalid_per_episode"], 3), round(r["format_slips_per_episode"], 3),
                round(r["false_alarms_per_episode"], 3),
                "" if r["cost"] is None else round(r["cost"], 4),
                "" if r["cost_per_pass"] is None else round(r["cost_per_pass"], 4),
            ])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", default=["results*.jsonl"], help="result files or globs (default: results*.jsonl)")
    parser.add_argument("--difficulty", help="only include this difficulty")
    parser.add_argument("--csv", type=Path, help="also write the table to this CSV file")
    parser.add_argument(
        "--env-version", type=int, help="only include results from this environment version (see ENV_VERSION in tasks.py)"
    )
    args = parser.parse_args(argv)

    records, missing = load(args.files)
    for path in missing:
        print(f"warning: no such file: {path}", file=sys.stderr)
    if args.difficulty:
        records = [r for r in records if scenario_of(r)[0] == args.difficulty]
    if args.env_version is not None:
        records = [r for r in records if r.get("env_version", 1) == args.env_version]
    if not records:
        where = f" for --difficulty {args.difficulty}" if args.difficulty else ""
        print(
            f"No saved results{where} matching {' '.join(args.files)} in {Path.cwd()}.\n"
            "rle-report summarizes the results-*.jsonl files that rle-eval saves; runs from before rle-eval\n"
            "saved automatically weren't kept. Run some scenarios first, from this folder, e.g.:\n"
            "  uv run rle-eval --models opus,sonnet,haiku --difficulty variants --episodes 20\n"
            "then run `uv run rle-report` again."
        )
        return 1

    rows = build_rows(records)
    files = len({r["_file"] for r in records})
    print(f"{len(records)} episodes from {files} file{'s' if files != 1 else ''}\n")
    print_table(rows)
    print(
        "\nweighted: success where each scenario counts by how often the model configs that ran it failed it "
        "(pooled over all runs; scenarios run by only one config don't count). n/a with fewer than 2 configs."
    )
    if any(r["cost"] is not None and not r["cost_complete"] for r in rows):
        print("*: some episodes were saved before per-episode token usage was recorded, so cost covers only the rest.")
    if any(r["cost"] is None for r in rows):
        print("cost n/a: no price on file for that model (add it to PRICES in scoring.py), or no usage recorded.")
    versions = sorted({r.get("env_version", 1) for r in records})
    if len(versions) > 1:
        print(
            f"warning: these results mix environment versions {', '.join(map(str, versions))}; the same seed "
            "may have behaved differently between them. Use --env-version N to report one version."
        )
    configs = {config_of(r) for r in records}
    scenario_sets = {c: {scenario_of(r) for r in records if config_of(r) == c} for c in configs}
    if len({frozenset(s) for s in scenario_sets.values()}) > 1:
        print(
            "note: the models didn't all run the same scenarios, so their raw success rates aren't directly "
            "comparable; the weighted score and per-difficulty columns are fairer."
        )
    if args.csv:
        write_csv(rows, args.csv)
        print(f"wrote {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
