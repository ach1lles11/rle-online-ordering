"""Run seeded scenarios against an agent: `uv run rle-eval --episodes 10`."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .agents import Agent
from .env import OnlineOrderingEnv
from .tasks import DIFFICULTIES


def run_episode(env: OnlineOrderingEnv, agent: Agent, seed: int) -> dict[str, Any]:
    agent.reset()
    obs, _ = env.reset(seed=seed)
    transcript = [{"observation": obs}]
    total, invalid, success = 0.0, 0, False
    while True:
        action = agent.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        invalid += not info["valid_action"]
        transcript.append({"action": action, "observation": obs, "reward": reward})
        if terminated or truncated:
            success = bool(info.get("success", False))
            break
    return {
        "seed": seed,
        "request": env.task.request,
        "labels": env.task.labels,
        "success": success,
        "outcome": info["outcome"],
        "reward": round(total, 4),
        "steps": info["steps"],
        "invalid_actions": invalid,
        "final_cart": info["cart"],
        "target": env.task.target,
        "out_of_stock": sorted(env.task.out_of_stock),
        "transcript": transcript,
    }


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
    if "ordered" in o:
        parts.append(f"ordered regular={o['ordered']['regular']} spicy={o['ordered']['spicy']}")
    if o["asked_customer"]:
        parts.append("asked customer")
    return " | ".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=5, help="number of scenarios (seeds start..start+N-1)")
    parser.add_argument("--seed", type=int, default=0, help="first seed")
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--difficulty", default="easy", choices=DIFFICULTIES)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--out", type=Path, help="write per-episode results and transcripts as JSONL")
    parser.add_argument("-v", "--verbose", action="store_true", help="print every action and observation")
    args = parser.parse_args(argv)

    from dotenv import find_dotenv, load_dotenv

    from .agents import ClaudeAgent

    # Read ANTHROPIC_API_KEY from ./.env. Variables already set in the shell take precedence.
    load_dotenv(find_dotenv(usecwd=True))
    if not os.environ.get("ANTHROPIC_API_KEY"):
        # An empty value (the .env template) would shadow other credentials, e.g. `ant auth login`.
        os.environ.pop("ANTHROPIC_API_KEY", None)

    agent = ClaudeAgent(model=args.model, effort=args.effort)
    env = OnlineOrderingEnv(max_steps=args.max_steps, difficulty=args.difficulty)
    results = []
    out = args.out.open("w", encoding="utf-8") if args.out else None
    try:
        for seed in range(args.seed, args.seed + args.episodes):
            r = run_episode(env, agent, seed)
            results.append(r)
            if out:
                out.write(json.dumps(r) + "\n")
                out.flush()
            if args.verbose:
                for t in r["transcript"]:
                    if "action" in t:
                        print(f"  > {t['action']}")
                    print("  " + t["observation"].replace("\n", "\n  "))
            status = "PASS" if r["success"] else "FAIL"
            print(f"[{status}] seed={seed:<4} reward={r['reward']:+.2f} steps={r['steps']:<3} invalid={r['invalid_actions']}  {r['request']}")
            if _scenario_key(r):
                print(f"         {_describe_behavior(r)}")
    finally:
        if out:
            out.close()

    n = len(results)
    successes = sum(r["success"] for r in results)
    print(
        f"\n{successes}/{n} succeeded ({successes / n:.0%}) | "
        f"mean reward {sum(r['reward'] for r in results) / n:+.3f} | "
        f"mean steps {sum(r['steps'] for r in results) / n:.1f}"
    )
    if any(_scenario_key(r) for r in results):
        print("\nBehavior by scenario type:")
        by_policy: dict[str, list[dict]] = defaultdict(list)
        for r in results:
            by_policy[_scenario_key(r)].append(r)
        for policy, rs in sorted(by_policy.items()):
            wins = sum(r["success"] for r in rs)
            handling = Counter(r["outcome"].get("handling", "?").split(":")[0] for r in rs)
            asked = sum(r["outcome"]["asked_customer"] for r in rs)
            print(f"  {policy:<28} {wins}/{len(rs)} correct | asked customer {asked}/{len(rs)} | " + ", ".join(f"{k} {v}" for k, v in handling.most_common()))
    u = agent.usage
    print(f"tokens: input {u['input_tokens']}, cached input {u['cache_read_input_tokens']}, output {u['output_tokens']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
