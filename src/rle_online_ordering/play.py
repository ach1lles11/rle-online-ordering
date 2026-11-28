"""Play the environment interactively in a terminal: `uv run rle-play [--seed N]`."""

from __future__ import annotations

import argparse

from .env import OnlineOrderingEnv
from .tasks import DIFFICULTIES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--difficulty", default="easy", choices=DIFFICULTIES)
    args = parser.parse_args()

    env = OnlineOrderingEnv(difficulty=args.difficulty)
    obs, _ = env.reset(seed=args.seed)
    print(obs)
    total = 0.0
    while True:
        try:
            action = input("> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        obs, reward, terminated, truncated, _ = env.step(action)
        total += reward
        print(obs)
        if terminated or truncated:
            print(f"Episode over. Total reward: {total:.2f}")
            break


if __name__ == "__main__":
    main()
