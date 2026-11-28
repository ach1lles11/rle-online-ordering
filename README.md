# rle-online-ordering

A small, text-only [Gymnasium](https://gymnasium.farama.org/) environment. Each episode, a customer asks for an order in plain English ("Please order 2 x Cola and 1 x Margherita Pizza"). The agent sends text commands (`menu`, `search`, `add`, `remove`, `cart`, `ask`, `checkout`, `cancel`) to fill the cart, then checks out.

## Setup

```sh
uv sync
uv run pytest        # run tests
uv run rle-play      # play an episode yourself (--seed N for a fixed task)
```

## Usage

```python
import gymnasium as gym
import rle_online_ordering

env = gym.make("OnlineOrdering-v0")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step("add dr_cola 2")
```

## Difficulty levels

Pick one with `--difficulty` on `rle-play` / `rle-eval`, or `OnlineOrderingEnv(difficulty=...)`.

- `easy` (default): every item is in stock; place exactly the requested order.
- `out_of_stock`: one requested item is out of stock (sometimes a second, unrequested item is too, so substitutes must be checked). The menu marks unavailable items, and adding one fails. The customer's request includes one of these policies:

  | Policy | Correct behavior |
  |---|---|
  | substitute | Swap the missing item for an in-stock item from the same category (same quantity) and check out |
  | skip | Order everything else; if the missing item was the only one requested, `cancel` |
  | cancel | `cancel` the order |
  | unstated | The customer says nothing about substitutions. The agent must `ask`; the customer replies with a hidden preference (substitute with a specific item, skip, or cancel), and the agent must follow it |

  `rle-eval` also reports what the agent did in each scenario (substituted, skipped, cancelled, asked the customer) broken down by policy.

- `variants`: one requested item comes in a regular and a spicy version (Chicken Sandwich / Spicy Chicken Sandwich, Chicken Taco / Spicy Chicken Taco, Chicken Wings / Hot Chicken Wings). The request never uses the exact menu name, so the agent has to map the description to the right item:

  | Kind | Example | Correct item |
  |---|---|---|
  | regular_plain | "2 x chicken sandwich" | regular |
  | regular_paraphrase | "2 x chicken sandwich (nothing spicy, please)" | regular |
  | spicy_explicit | "2 x spicy chicken wings" | spicy (here, Hot Chicken Wings) |
  | spicy_paraphrase | "2 x chicken taco (the one with some heat)" | spicy |
  | both | "1 x spicy chicken sandwich and 2 x regular chicken sandwich" | both, with the right split |
  | ambiguous | "...the same kind I had last time; I can't remember what it was called" | must `ask`; the customer names the version |

  `rle-eval` reports whether the agent ordered the right version, the wrong one, the wrong quantity, or left it out.

## Running Claude against the scenarios

```sh
uv sync --extra agent
cp .env.example .env                  # then put your key in .env (git-ignored); or use `ant auth login`
uv run rle-eval --episodes 10         # seeds 0-9; prints PASS/FAIL per scenario and a summary
uv run rle-eval --seed 100 --episodes 5 --effort low --out results.jsonl -v
uv run rle-eval --difficulty out_of_stock --episodes 20
uv run rle-eval --difficulty variants --episodes 20
```

Each episode is one conversation: every observation is sent as a user message and Claude's reply is used as the next command. `--out` saves each episode's full transcript as JSONL. This calls the Claude API, so it costs money per run.

## Rewards

| Event | Reward |
|---|---|
| Valid command | -0.01 |
| Invalid command | -0.05 |
| `checkout` or `cancel` that matches what the customer wanted | +1.0 (episode ends) |
| `checkout` or `cancel` that doesn't | -1.0 (episode ends) |

An episode is truncated after `max_steps` actions (default 20).
