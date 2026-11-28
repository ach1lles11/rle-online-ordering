# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Uses `uv` (system Python is 3.9; the project needs >=3.10, which uv provides).

- Install: `uv sync`
- All tests: `uv run pytest`
- Single test: `uv run pytest tests/test_env.py::test_correct_order_succeeds`
- Play interactively: `uv run rle-play --seed 3`
- Evaluate Claude (needs `uv sync --extra agent` and `ANTHROPIC_API_KEY` in `.env` (git-ignored; template in `.env.example`), loaded by `rle-eval`; costs money): `uv run rle-eval --episodes 10 [--difficulty out_of_stock|variants] [--seed 0] [--effort low] [--out results.jsonl] [-v]`

## Architecture

A text-only Gymnasium environment (`OnlineOrdering-v0`, registered on import of `rle_online_ordering`). Observations and actions are both `gymnasium.spaces.Text`.

- `menu.py`: static catalog (`MENU`, `MENU_BY_ID`), formatting and search. Item ids like `pz_marg` are what agents type in commands.
- `menu.py` also defines regular/spicy item pairs in their own categories (`VARIANT_CATEGORIES`). `BASE_MENU` is the original 10 items; the easy and out_of_stock samplers draw only from it, so adding menu items doesn't change their seeds. Keep new items out of `BASE_MENU` for the same reason.
- `tasks.py`: one sampler per difficulty in `SAMPLERS` (`easy`, `out_of_stock`, `variants`), each returning a `Task`. A `Task` holds the grading, not the env: `acceptable_carts` (carts that pass at `checkout`; `None` = exactly `target`, `()` = none), `cancel_ok`, `requires_ask` (agent must `ask` first), `out_of_stock`, `customer_reply` (answer to `ask`), and `labels` for reporting. Samplers must only draw from the passed `rng` (the env's `np_random`) so seeds stay deterministic; don't change the order of `rng` calls in `sample_task` or existing easy seeds change.
- `env.py`: `OnlineOrderingEnv`. `_execute` parses a command and returns `(text, valid, done, success)`; `step` turns that into rewards using the module constants (`STEP_PENALTY`, `INVALID_PENALTY`, `SUCCESS_REWARD`, `FAILURE_REWARD`). Success is `cart in task.acceptable_carts` at `checkout`, or `task.cancel_ok` at `cancel`, plus having asked when `requires_ask`. `info` carries `valid_action`, `steps`, `cart`; at episode end also `success` and `outcome` (from `_classify`: ending, asked_customer, and for out-of-stock tasks how the item was handled). The grading is intentionally not exposed in `info`.
- A fixed task can be injected with `env.reset(options={"task": Task(...)})`. The tests use this.
- `agents.py`: `Agent` protocol (`reset()`, `act(obs) -> command`) and `ClaudeAgent`, which keeps one multi-turn conversation per episode, appends full `response.content` (append-only, thinking blocks kept), uses server-side refusal fallbacks, and takes the first line of the reply as the command. `anthropic` is an optional extra, imported lazily.
- `evaluate.py`: `run_episode(env, agent, seed)` returns result + transcript; `main` is the `rle-eval` CLI. Scenarios are seeds. `tests/test_evaluate.py` drives `ClaudeAgent` with a fake client, so tests never hit the API.
- `ClaudeAgent`'s system prompt deliberately doesn't hint at the expected out-of-stock behavior (e.g. "ask the customer"), since the eval measures what the model chooses.
- `tests/test_out_of_stock.py` and `tests/test_variants.py` each check that a scripted oracle solves 200 generated seeds; add the same check for new difficulties. `test_variants.py` also pins easy seed 0 and out_of_stock seed 9 to catch accidental seed drift.
- `tests/test_env.py` runs Gymnasium's `check_env`. Keep it passing when changing spaces, `reset`, or `step`.
