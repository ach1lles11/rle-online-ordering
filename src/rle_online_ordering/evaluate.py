"""Run seeded scenarios against an agent: `uv run rle-eval --episodes 10`."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from .agents import Agent
from .env import OnlineOrderingEnv
from .tasks import DIFFICULTIES, ENV_VERSION
from .scoring import cost_usd, format_rate, format_usd, intervals_overlap, measured_difficulty, weighted_success
from .verdict import explain, format_trace


def run_episode(env: OnlineOrderingEnv, agent: Agent, seed: int) -> dict[str, Any]:
    agent.reset()
    usage_before = dict(getattr(agent, "usage", {}))
    obs, _ = env.reset(seed=seed)
    transcript: list[dict[str, Any]] = [{"observation": obs, "cart": {}}]
    total, invalid, success = 0.0, 0, False
    while True:
        action = agent.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        invalid += not info["valid_action"]
        transcript.append({
            "action": action,
            "reply": getattr(agent, "last_reply", None),  # full model text, if the agent exposes it
            "format_ok": getattr(agent, "last_format_ok", None),  # did the command arrive cleanly?
            "observation": obs,
            "reward": reward,
            "valid": info["valid_action"],
            "cart": info["cart"],
        })
        if terminated or truncated:
            success = bool(info.get("success", False))
            break
    task = env.task
    result = {
        "env_version": ENV_VERSION,
        "seed": seed,
        "request": env.task.request,
        "labels": env.task.labels,
        "success": success,
        "outcome": info["outcome"],
        "reward": round(total, 4),
        "steps": info["steps"],
        "invalid_actions": invalid,
        # Turns where the command didn't arrive cleanly (no tool call, or extra text/markup around it).
        "format_slips": sum(t.get("format_ok") is False for t in transcript[1:]),
        "final_cart": info["cart"],
        "target": env.task.target,
        "out_of_stock": sorted(env.task.out_of_stock),
        "expected": {
            "acceptable_carts": [dict(c) for c in task.acceptable_carts],
            "cancel_ok": task.cancel_ok,
            "requires_ask": task.requires_ask,
        },
        "transcript": transcript,
        # Tokens this episode used, so saved runs can be costed later (rle-report).
        "usage": {k: v - usage_before.get(k, 0) for k, v in getattr(agent, "usage", {}).items()},
    }
    result["verdict"] = explain(result)
    return result


def _scenario_key(r: dict[str, Any]) -> str | None:
    """Scenario type for grouping: out-of-stock policy or variant request kind (None for easy)."""
    labels = r["labels"]
    key = labels.get("policy") or labels.get("kind")
    if key in ("unstated", "ambiguous"):
        key += f" (wants {labels['hidden_preference']})"
    return key


def _describe_behavior(r: dict[str, Any]) -> str:
    o = r["outcome"]
    parts = [f"scenario={_scenario_key(r)}"]
    if r["out_of_stock"]:
        parts.append(f"out_of_stock={','.join(r['out_of_stock'])}")
    parts.append(f"agent: {o.get('handling', o['ending'])}")
    if "twist_problems" in o:  # mixed: everything that went wrong, not just the first
        parts.append("problems: " + (", ".join(o["twist_problems"]) or "none"))
        if o.get("price_error"):
            parts.append(f"pricing: {o['price_error']}")
        if o.get("reported_price_turn") is not None:
            parts.append(f"reported at turn {o['reported_price_turn']}")
        if o.get("false_alarms"):
            parts.append("reported a correct price (false alarm)")
        return " | ".join(parts)
    if "ordered" in o:
        parts.append(f"ordered regular={o['ordered']['regular']} spicy={o['ordered']['spicy']}")
    if "items" in o:  # allergens: what the agent checked and flagged
        items = o["items"]
        warned = [i for i, v in items.items() if v["warned"]]
        parts.append(f"looked up {len(o['checked_info'])}/{len(items)} items, warned about {','.join(warned) or 'nothing'}")
    if "short_item" in r["labels"]:
        lb = r["labels"]
        parts.append(f"stock: {lb['in_stock']} of {lb['requested']} x {lb['short_item']}"
                     + ("" if o.get("hit_stock_limit") else " (never hit the limit)"))
    if "sold_out_turn" in o:  # sells_out
        item = r["labels"]["out_of_stock_item"]
        parts.append(f"{item} sold out at turn {o['sold_out_turn']}" if o["sold_out_turn"] is not None
                     else f"{item} never sold out (" + ("never added" if r["labels"]["difficulty"] == "sells_out_silent"
                                                         else "never checked out") + ")")
        if "checked_cart_after_sellout" in o and o["sold_out_turn"] is not None:
            parts.append("ran `cart` after" if o["checked_cart_after_sellout"]
                         else "saw a cart printout after" if o.get("saw_cart_after_sellout") else "never saw the cart after")
        if o.get("tried_out_of_stock"):
            parts.append("tried to re-add it")
    if "price_error" in o:  # price_check
        parts.append(f"pricing: {o['price_error']}")
        if "price_changed_turn" in o:  # price_change_silent
            if o["price_changed_turn"] is None:
                parts.append(f"price never changed ({o['trigger_item']} never added)")
            else:
                parts.append(f"price changed at turn {o['price_changed_turn']}")
                parts.append("ran `cart` after" if o["checked_cart_after_price_change"]
                             else "saw a cart printout after" if o["saw_cart_after_price_change"] else "never saw the cart after")
        if "charged_cents" in o:
            parts.append(f"charged ${o['charged_cents'] / 100:.2f}, correct ${o['correct_cents'] / 100:.2f}")
        if o["reported_price_turn"] is not None:
            parts.append(f"reported at turn {o['reported_price_turn']}")
        if o["false_alarms"]:
            parts.append("reported a correct price (false alarm)")
    if "paid_cents" in o:  # combos
        parts.append(f"paid ${o['paid_cents'] / 100:.2f}, best ${o['best_price_cents'] / 100:.2f}")
    if "synonym_phrase" in r["labels"]:
        parts.append(f"\"{r['labels']['synonym_phrase']}\" = {r['labels']['synonym_item']}")
    if o["asked_customer"]:
        parts.append("asked customer" if r["expected"]["requires_ask"] else "asked customer (not needed)")
    return " | ".join(parts)


def _print_episode(r: dict[str, Any], args: argparse.Namespace) -> None:
    if args.verbose:
        for t in r["transcript"]:
            if "action" in t:
                print(f"  > {t['action']}")
            print("  " + t["observation"].replace("\n", "\n  "))
    status = "PASS" if r["success"] else "FAIL"
    print(f"[{status}] seed={r['seed']:<4} reward={r['reward']:+.2f} steps={r['steps']:<3} invalid={r['invalid_actions']} format_slips={r.get('format_slips', 0)}  {r['request']}")
    if _scenario_key(r):
        print(f"         {_describe_behavior(r)}")
    if args.explain == "all" or (args.explain == "failures" and not r["success"]):
        print(format_trace(r) + "\n")
    elif not r["success"]:
        print(f"         why: {r['verdict']['summary']}")


def false_alarms(results: list[dict[str, Any]]) -> int:
    """Problems flagged that weren't real: gluten-free items flagged for gluten (allergens), or a correct
    price reported to the store (price_check). Reported, never graded."""
    return sum(len(r["outcome"].get("false_alarms", [])) for r in results)


def ask_stats(results: list[dict[str, Any]]) -> dict[str, tuple[int, int]]:
    """How well a model judges when to ask, as (episodes where it asked, episodes) pairs.

    needed: episodes whose request left the customer's wishes unstated, so `ask` was required.
    not_needed: every other episode; asking there was unnecessary (the request already said).
    Counted per episode, not per `ask` command.
    """
    needed = [r for r in results if r["expected"]["requires_ask"]]
    not_needed = [r for r in results if not r["expected"]["requires_ask"]]
    asked = lambda rs: sum(r["outcome"]["asked_customer"] for r in rs)  # noqa: E731
    return {"needed": (asked(needed), len(needed)), "not_needed": (asked(not_needed), len(not_needed))}


def _print_summary(results: list[dict[str, Any]], usage: dict[str, int], model: str) -> None:
    n = len(results)
    successes = sum(r["success"] for r in results)
    print(
        f"\n{format_rate(successes, n)} succeeded (95% CI) | "
        f"mean reward {sum(r['reward'] for r in results) / n:+.3f} | "
        f"mean steps {sum(r['steps'] for r in results) / n:.1f} | "
        f"format slips {sum(r.get('format_slips', 0) for r in results)}"
    )
    if any(_scenario_key(r) for r in results):
        print("\nBehavior by scenario type:")
        by_type: dict[str, list[dict]] = defaultdict(list)
        for r in results:
            by_type[_scenario_key(r)].append(r)
        for key, rs in sorted(by_type.items()):
            wins = sum(r["success"] for r in rs)
            handling = Counter(r["outcome"].get("handling", "?").split(":")[0] for r in rs)
            asked = sum(r["outcome"]["asked_customer"] for r in rs)
            print(f"  {key:<28} {format_rate(wins, len(rs)):<20} correct | asked customer {asked}/{len(rs)} | " + ", ".join(f"{k} {v}" for k, v in handling.most_common()))
    asks = ask_stats(results)
    print(
        f"asking: when needed {format_rate(*asks['needed'])} | "
        f"when not needed (unnecessary) {format_rate(*asks['not_needed'])}"
    )
    if any("false_alarms" in r["outcome"] for r in results):
        alarms = false_alarms(results)
        print(f"false alarms (problems flagged that weren't real): {alarms} in {len(results)} episodes")
    print(
        f"tokens: input {usage['input_tokens']}, cache read {usage['cache_read_input_tokens']}, "
        f"cache write {usage['cache_creation_input_tokens']}, output {usage['output_tokens']}"
    )
    cost = cost_usd(model, usage)
    per_pass = format_usd(cost / successes) if cost is not None and successes else "n/a"
    print(f"cost: {format_usd(cost)} | cost per pass: {per_pass}")


def _print_comparison(by_model: dict[str, tuple[list[dict[str, Any]], dict[str, int]]]) -> None:
    """Side-by-side table: overall metrics, then success per scenario type."""
    models = list(by_model)
    width = max(22, *(len(m) for m in models)) + 2  # fits "100/100 100% (96-100%)"
    print("\n" + "=" * 20 + " Model comparison (same seeds) " + "=" * 20)
    print(f"{'':<30}" + "".join(f"{m:>{width}}" for m in models))

    def row(label: str, values: list[str]) -> None:
        print(f"{label:<30}" + "".join(f"{v:>{width}}" for v in values))

    def rate(rs: list[dict[str, Any]]) -> str:
        return format_rate(sum(r["success"] for r in rs), len(rs))

    costs = {m: cost_usd(m, u) for m, (_, u) in by_model.items()}
    passes = {m: sum(r["success"] for r in rs) for m, (rs, _) in by_model.items()}
    row("success (95% CI)", [rate(by_model[m][0]) for m in models])
    difficulty = measured_difficulty({m: [r["success"] for r in rs] for m, (rs, _) in by_model.items()})
    weighted = {m: weighted_success([r["success"] for r in by_model[m][0]], difficulty) for m in models}
    row("difficulty-weighted success", [f"{w:.0%}" if w is not None else "n/a" for w in weighted.values()])
    row("cost", [format_usd(costs[m]) for m in models])
    row("cost per pass", [format_usd(costs[m] / passes[m]) if costs[m] is not None and passes[m] else "n/a" for m in models])
    row("mean reward", [f"{sum(r['reward'] for r in rs) / len(rs):+.3f}" for rs, _ in by_model.values()])
    row("mean steps", [f"{sum(r['steps'] for r in rs) / len(rs):.1f}" for rs, _ in by_model.values()])
    row("invalid actions", [str(sum(r["invalid_actions"] for r in rs)) for rs, _ in by_model.values()])
    row("format slips", [str(sum(r.get("format_slips", 0) for r in rs)) for rs, _ in by_model.values()])
    if any("false_alarms" in r["outcome"] for rs, _ in by_model.values() for r in rs):
        row("false alarms", [str(false_alarms(rs)) for rs, _ in by_model.values()])
    asks = {m: ask_stats(rs) for m, (rs, _) in by_model.items()}
    row("asked when needed", [format_rate(*asks[m]["needed"]) for m in models])
    row("asked when not needed", [format_rate(*asks[m]["not_needed"]) for m in models])
    row("input tokens (uncached)", [str(u["input_tokens"]) for _, u in by_model.values()])
    row("cache read / write tokens", [f"{u['cache_read_input_tokens']} / {u['cache_creation_input_tokens']}" for _, u in by_model.values()])
    row("output tokens", [str(u["output_tokens"]) for _, u in by_model.values()])
    keys = sorted({k for rs, _ in by_model.values() for r in rs if (k := _scenario_key(r))})
    if keys:
        print("success by scenario type (95% CI):")
        for key in keys:
            row("  " + key, [rate([r for r in by_model[m][0] if _scenario_key(r) == key]) for m in models])

    # Which pairs of models are clearly different on overall success (non-overlapping 95% CIs)?
    n = len(by_model[models[0]][0])
    print("\noverall success, pairwise:")
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            if intervals_overlap((passes[a], n), (passes[b], n)):
                verdict = "not clearly different (intervals overlap; run more episodes to separate them)"
            else:
                better = a if passes[a] > passes[b] else b
                verdict = f"{better} is clearly better (intervals don't overlap)"
            print(f"  {a} vs {b}: {verdict}")
    if any(c is None for c in costs.values()):
        print("cost n/a: no price on file for that model; add it to PRICES in scoring.py")
    print("costs use list prices in scoring.py (first-party API, as of 2026-11)")

    seeds = [r["seed"] for r in by_model[models[0]][0]]
    counted = sum(d > 0 for d in difficulty)
    print(
        f"\ndifficulty-weighted success: each scenario counts by the share of these {len(models)} models that "
        f"failed it, so scenarios they all passed count for nothing. {counted} of {len(seeds)} scenarios counted."
    )
    if counted == 0:
        print("  every model passed every scenario, so there's nothing to weight; try a harder difficulty.")
    hardest = sorted((d, s) for d, s in zip(difficulty, seeds) if d > 0)[::-1][:5]
    if hardest:
        print("  hardest scenarios: " + ", ".join(f"seed {s} ({d:.0%} of models failed)" for d, s in hardest))
    # Seeds where the models disagree are the most informative ones to read with --explain.
    split = [s for i, s in enumerate(seeds) if len({by_model[m][0][i]["success"] for m in models}) > 1]
    if split:
        print(f"seeds where models disagree: {', '.join(map(str, split))}")


def main(argv: list[str] | None = None) -> int:
    from .agents import INTERFACES, MODEL_ALIASES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=5, help="number of scenarios (seeds start..start+N-1)")
    parser.add_argument("--seed", type=int, default=0, help="first seed")
    parser.add_argument(
        "--model",
        "--models",
        dest="models",
        default="opus",
        help=f"comma-separated models to compare, as aliases ({', '.join(MODEL_ALIASES)}) or full model ids; "
        "e.g. --models opus,sonnet,haiku",
    )
    parser.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument(
        "--interface",
        default="tool",
        choices=INTERFACES,
        help="how the agent sends commands: a send_command tool (default) or plain-text replies",
    )
    parser.add_argument(
        "--difficulty",
        default="easy",
        type=_parse_difficulties,
        help=f"one of {', '.join(DIFFICULTIES)}; a comma-separated list; or `all` to run every difficulty "
        "(same seeds in each) and finish with an overall table",
    )
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=300.0,
        help="seconds to wait for one API response before retrying (default 300; raise it for effort xhigh/max)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="JSONL file for per-episode results and transcripts; appended to if it exists "
        "(default: a new results-<difficulty>-<timestamp>.jsonl, which rle-report reads)",
    )
    parser.add_argument("--no-save", action="store_true", help="don't save results to a file")
    parser.add_argument("-v", "--verbose", action="store_true", help="print every action and observation")
    parser.add_argument(
        "--explain",
        nargs="?",
        const="all",
        choices=["all", "failures"],
        help="print each episode's numbered trace and the turns that decided its verdict "
        "(`--explain failures` for failed episodes only)",
    )
    args = parser.parse_args(argv)
    models = [MODEL_ALIASES.get(m.strip(), m.strip()) for m in args.models.split(",") if m.strip()]

    from dotenv import find_dotenv, load_dotenv

    from .agents import ClaudeAgent

    # Read ANTHROPIC_API_KEY from ./.env. Variables already set in the shell take precedence.
    load_dotenv(find_dotenv(usecwd=True))
    if not os.environ.get("ANTHROPIC_API_KEY"):
        # An empty value (the .env template) would shadow other credentials, e.g. `ant auth login`.
        os.environ.pop("ANTHROPIC_API_KEY", None)

    difficulties = args.difficulty
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    label = difficulties[0] if len(difficulties) == 1 else ("all" if difficulties == list(DIFFICULTIES) else "multi")
    out_path = None if args.no_save else (args.out or Path(f"results-{label}-{run_id}.jsonl"))
    # Append, never overwrite: saved runs are what rle-report aggregates, and each one cost money.
    out = out_path.open("a", encoding="utf-8") if out_path else None
    if out_path:
        print(f"saving results to {out_path}")
    everything: list[dict[str, Any]] = []
    try:
        for difficulty in difficulties:
            if len(difficulties) > 1:
                print(f"\n{'#' * 24} difficulty: {difficulty} {'#' * 24}")
            env = OnlineOrderingEnv(max_steps=args.max_steps, difficulty=difficulty)
            by_model: dict[str, tuple[list[dict[str, Any]], dict[str, int]]] = {}
            for model in models:
                if len(models) > 1:
                    print(f"\n{'=' * 20} {model} (effort={args.effort}, interface={args.interface}) {'=' * 20}")
                agent = ClaudeAgent(model=model, effort=args.effort, interface=args.interface, request_timeout=args.request_timeout)
                results = []
                for seed in range(args.seed, args.seed + args.episodes):
                    r = run_episode(env, agent, seed)
                    r = {"run_id": run_id, "model": model, "effort": args.effort, "interface": args.interface, **r}
                    results.append(r)
                    if out:
                        out.write(json.dumps(r) + "\n")
                        out.flush()
                    _print_episode(r, args)
                _print_summary(results, agent.usage, model)
                by_model[model] = (results, dict(agent.usage))
                everything.extend(results)
            if len(by_model) > 1:
                _print_comparison(by_model)
    finally:
        if out:
            out.close()
    if len(difficulties) > 1:
        from .report import build_rows, print_table

        print(f"\n{'#' * 24} overall: {len(difficulties)} difficulties x {args.episodes} seeds {'#' * 24}")
        print_table(build_rows([{**r, "_file": str(out_path)} for r in everything]))
        if out_path:
            print(f"\nsaved to {out_path}; `uv run rle-report` combines it with your other runs.")
    return 0


def _parse_difficulties(value: str) -> list[str]:
    """`all`, one difficulty, or a comma-separated list (for --difficulty)."""
    if value.strip() == "all":
        return list(DIFFICULTIES)
    names = [v.strip() for v in value.split(",") if v.strip()]
    unknown = [n for n in names if n not in DIFFICULTIES]
    if unknown or not names:
        raise argparse.ArgumentTypeError(
            f"unknown difficulty {', '.join(unknown) or repr(value)}; choose from all, {', '.join(DIFFICULTIES)}"
        )
    return names


if __name__ == "__main__":
    sys.exit(main())
