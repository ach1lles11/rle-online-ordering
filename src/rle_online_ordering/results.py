"""Every saved episode's pass/fail, one row per scenario: `uv run rle-results [files or globs...]`.

Reads the JSONL files rle-eval saves (default: every results*.jsonl in the current folder). Rows are
scenarios (difficulty + seed), columns are model configs, so you can see exactly which scenarios each
model passed. A scenario run more than once by the same model shows its pass count, e.g. `2/3`.
For totals per model instead, use rle-report.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from .evaluate import _scenario_key
from .report import Config, Scenario, config_of, load, scenario_of
from .tasks import DIFFICULTIES


def _short_model(model: str) -> str:
    from .agents import MODEL_ALIASES

    return next((alias for alias, full in MODEL_ALIASES.items() if full == model), model)


def config_labels(configs: list[Config]) -> dict[Config, str]:
    """Column names: just the model alias, plus effort/interface only when they differ between columns."""
    show_effort = len({c[1] for c in configs}) > 1
    show_interface = len({c[2] for c in configs}) > 1
    labels = {}
    for c in configs:
        parts = [_short_model(c[0])] + ([c[1]] if show_effort else []) + ([c[2]] if show_interface else [])
        labels[c] = "/".join(parts)
    return labels


def _difficulty_order(scenario: Scenario) -> tuple[int, str, int]:
    d, seed = scenario
    return (DIFFICULTIES.index(d) if d in DIFFICULTIES else len(DIFFICULTIES), d, seed)


def _cell(results: list[bool]) -> str:
    if not results:
        return "-"
    if len(results) == 1:
        return "PASS" if results[0] else "FAIL"
    return f"{sum(results)}/{len(results)}"


def build_grid(records: list[dict[str, Any]]):
    """(scenarios, configs, outcomes, kinds): outcomes[scenario][config] is that config's pass/fail list."""
    outcomes: dict[Scenario, dict[Config, list[bool]]] = defaultdict(lambda: defaultdict(list))
    kinds: dict[Scenario, str] = {}
    for r in records:
        s = scenario_of(r)
        outcomes[s][config_of(r)].append(bool(r["success"]))
        kinds[s] = _scenario_key(r) or ""
    scenarios = sorted(outcomes, key=_difficulty_order)
    configs = sorted({config_of(r) for r in records})
    return scenarios, configs, outcomes, kinds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", default=["results*.jsonl"], help="result files or globs (default: results*.jsonl)")
    parser.add_argument("--difficulty", help="only these difficulties (comma-separated)")
    parser.add_argument("--models", help="only these models (comma-separated aliases or ids)")
    parser.add_argument("--failures", action="store_true", help="only scenarios that some model failed")
    parser.add_argument("--why", action="store_true", help="after the table, list why each failure failed")
    parser.add_argument("--env-version", type=int, help="only results from this environment version")
    parser.add_argument("--csv", type=Path, help="also write the table to this CSV file")
    args = parser.parse_args(argv)

    from .agents import MODEL_ALIASES

    records, missing = load(args.files)
    for path in missing:
        print(f"warning: no such file: {path}", file=sys.stderr)
    if args.difficulty:
        wanted = {d.strip() for d in args.difficulty.split(",")}
        records = [r for r in records if scenario_of(r)[0] in wanted]
    if args.models:
        wanted = {MODEL_ALIASES.get(m.strip(), m.strip()) for m in args.models.split(",")}
        records = [r for r in records if r.get("model") in wanted]
    if args.env_version is not None:
        records = [r for r in records if r.get("env_version", 1) == args.env_version]
    if not records:
        print(f"No saved results matching {' '.join(args.files)} (after filters) in {Path.cwd()}.\n"
              "Run some scenarios first, e.g.: uv run rle-eval --models opus,sonnet,haiku --difficulty mixed --episodes 10")
        return 1

    scenarios, configs, outcomes, kinds = build_grid(records)
    if args.failures:
        scenarios = [s for s in scenarios if any(not all(v) for v in outcomes[s].values())]
    labels = config_labels(configs)

    header = ["difficulty", "seed", "scenario", *[labels[c] for c in configs]]
    rows = [[s[0], str(s[1]), kinds[s], *[_cell(outcomes[s].get(c, [])) for c in configs]] for s in scenarios]
    shown = set(scenarios)
    totals = []
    for c in configs:
        results = [x for s in shown for x in outcomes[s].get(c, [])]
        totals.append(f"{sum(results)}/{len(results)} passed" if results else "-")
    footer = ["total", "", "", *totals]

    widths = [max(len(row[i]) for row in [header, *rows, footer]) for i in range(len(header))]
    line = lambda row: "  ".join(v.ljust(w) for v, w in zip(row, widths)).rstrip()  # noqa: E731
    print(f"{len(records)} episodes, {len(scenarios)} scenarios shown\n")
    print(line(header))
    print(line(["-" * w for w in widths]))
    for row in rows:
        print(line(row))
    print(line(["-" * w for w in widths]))
    print(line(footer))
    if args.failures and not rows:
        print("\nNo scenario was failed by any model.")

    if args.why:
        failed = [r for r in records if not r["success"] and scenario_of(r) in shown]
        failed.sort(key=lambda r: (_difficulty_order(scenario_of(r)), labels[config_of(r)]))
        if failed:
            print("\nwhy:")
        for r in failed:
            d, seed = scenario_of(r)
            summary = r.get("verdict", {}).get("summary") or r["outcome"].get("handling", "failed")
            print(f"  {d} seed {seed}, {labels[config_of(r)]}: {summary}")

    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
        print(f"\nwrote {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
