# rle-online-ordering

A small, text-only [Gymnasium](https://gymnasium.farama.org/) environment. Each episode, a customer asks for an order in plain English ("Please order 2 x Cola and 1 x Margherita Pizza"). The agent sends text commands (`menu`, `search`, `info`, `add`, `remove`, `cart`, `ask`, `checkout`, `cancel`) to fill the cart, then checks out.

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

- `synonyms`: one requested item is called by another name, and the agent has to order the menu item it means. The menu has both Eggplant Parmigiana and Chicken Parmigiana, so the agent must also pick the right one of two similar dishes. Other items in the request use their exact menu names.

  | Kind | Examples | Menu item |
  |---|---|---|
  | foreign | "parmigiana di melanzane", "pollo alla parmigiana" | Eggplant Parmigiana, Chicken Parmigiana |
  | regional | "aubergine parmigiana", "pepperoni pie" | Eggplant Parmigiana, Pepperoni Pizza |
  | abbreviation | "eggplant parm", "chicken parm", "fries", "brownie" | Eggplant Parmigiana, Chicken Parmigiana, French Fries, Chocolate Brownie |
  | alternate_name | "eggplant parmesan", "chicken parmesan", "plain hamburger" | Eggplant Parmigiana, Chicken Parmigiana, Classic Burger |
  | descriptive | "vegetarian pizza", "hamburger with cheese" | Veggie Pizza, Cheeseburger |

  `rle-eval` reports whether the agent ordered the right item, a different one (and which), the wrong quantity, or left it out; failed episodes say e.g. `Took "parmigiana di melanzane" to mean Chicken Parmigiana, but it means Eggplant Parmigiana`. The full list is `SYNONYMS` in `tasks.py`.

- `allergens`: the customer can't eat gluten ("everything needs to be gluten free"). A new `info <item_id>` command shows each item's ingredients and allergen notes. Some say it outright ("Contains: wheat", "Gluten-free"); others only list ingredients, so the agent has to infer: a bun, flour, breading or soy sauce means gluten, and a shared fryer means it *may* contain gluten. The menu has two gluten-free versions: Gluten-Free Margherita Pizza and Classic Burger (Gluten-Free Bun).

  What's correct for each requested item:

  | Item | Correct | Example |
  |---|---|---|
  | has a gluten-free version | order that version instead | Margherita Pizza |
  | gluten-free (labeled or by its ingredients) | order it; no warning needed | Side Salad, Lemonade, Chicken Taco (corn tortilla) |
  | contains gluten, labeled or unlabeled | warn the customer, leave it out | Pepperoni Pizza; Cheeseburger (brioche bun), Hot Chicken Wings (soy sauce) |
  | may contain gluten (cross-contact) | warn the customer; keep it or leave it out as they reply | French Fries, Chicken Wings (shared fryer) |

  Warning means an `ask` message that mentions gluten (or wheat, celiac, GF) and names the item. The customer answers about every item the agent flags: "I can't have the Cheeseburger, so please leave it out", "A little cross-contact is okay for me, so keep the French Fries", or for a gluten-free item, "The Chicken Taco is fine for me". The customer decides about their own risk but never reveals ingredients. An episode passes only if the final order is right *and* every item that contains or may contain gluten was flagged. If nothing is safe to order, `cancel` (after warning) is correct.

  Reported alongside pass/fail: which items the agent looked up with `info`, which it flagged, and **false alarms**, gluten-free items it flagged anyway. False alarms don't fail the episode; they show over-caution, and an agent that flags everything to be safe will have a lot of them. Failed episodes say what went wrong, e.g. `Never warned the customer that Cheeseburger (bg_cheese) contains gluten.`


- `combos`: the customer lists individual items, and the agent should order them as cheaply as possible, using combo meals where they fit. The menu has four combos, shown with their contents (`includes Chicken Sandwich + French Fries + Cola`):

  | Combo | Contents | Combo price | Separately |
  |---|---|---|---|
  | Chicken Sandwich Combo | Chicken Sandwich + French Fries + Cola | $13.50 | $15.50 |
  | Cheeseburger Combo | Cheeseburger + French Fries + Cola | $15.75 | $17.50 |
  | Classic Burger Combo | Classic Burger + French Fries + Cola | $14.75 | $16.50 |
  | Margherita Pizza Combo | Margherita Pizza + Side Salad + Lemonade | $18.00 | $20.00 |

  Each combo costs less than its three items, but more than any two of them, so a combo is only the better deal when the customer wants everything in it. The agent can't blindly order combos.

  | Kind | Request | Best order |
  |---|---|---|
  | exact | Chicken Sandwich, French Fries, Cola | 1 combo |
  | with_extra | a combo's items plus something else | combo + the extra |
  | multiple | 2-3 of each of a combo's items | 2-3 combos |
  | uneven | 2 Chicken Sandwiches, 1 French Fries, 1 Cola | 1 combo + 1 Chicken Sandwich |
  | partial | Chicken Sandwich and French Fries, no drink | the two items (the combo would add an unwanted Cola and cost more) |
  | near_miss | Chicken Sandwich, French Fries, Lemonade | the three items (the combo comes with Cola) |

  An episode passes if the cart delivers exactly the requested items at the lowest possible price. When two combos tie (e.g. a Cheeseburger and a Classic Burger sharing one fries and one cola), either counts. Results say what the agent paid against the best price, and failures say e.g. `Ordered the right items but paid $15.50 ...; 1 x Chicken Sandwich Combo gives the same items for $13.50, saving $2.00`, or `The combo added 1 x Cola, which the customer didn't ask for`.

  The request doesn't mention price or combos: the test is whether the agent spots the saving itself. If it asks, the customer says they want the order "for as little as possible".

## Running Claude against the scenarios

```sh
uv sync --extra agent
cp .env.example .env                  # then put your key in .env (git-ignored); or use `ant auth login`
uv run rle-eval --episodes 10         # seeds 0-9; prints PASS/FAIL per scenario and a summary
uv run rle-eval --seed 100 --episodes 5 --effort low -v
uv run rle-eval --difficulty out_of_stock --episodes 20
uv run rle-eval --difficulty variants --episodes 20
uv run rle-eval --difficulty allergens --episodes 20
uv run rle-eval --difficulty combos --episodes 20
```

### Seeing why each episode passed or failed

Every failed episode gets a one-line `why:` under its result. Add `--explain` to print each episode's numbered trace, with the turns that decided the verdict marked `<-- cited`, followed by the verdict and one note per cited turn. Use `--explain failures` to print traces only for failed episodes:

```sh
uv run rle-eval --difficulty variants --episodes 20 --explain failures
```

```
  turn 1   > add wg_chk 1   (-0.01)  <-- cited
  ...
  Verdict: FAIL - Picked the wrong version at checkout (turn 3): ordered 1 regular / 0 spicy, customer wanted 0 regular / 1 spicy. ...
    turn 1: `add wg_chk 1` -> cart ended with 1 x Chicken Wings (wg_chk), shouldn't be in the order
    turn 3: never added Hot Chicken Wings (wg_chk_hot) (wanted 1)
```

The verdict is also saved in each `--out` record under `verdict`, along with per-turn carts and Claude's full reply text.

Each episode is one conversation with Claude. This calls the Claude API, so it costs money per run.

**How Claude sends commands** (`--interface`):
- `tool` (default): Claude gets a `send_command` tool and calls it once per turn; the store's response comes back as the tool result.
- `text`: Claude replies in plain text, one command per reply (the original interface).

Either way, if a reply arrives without a clean command (no tool call, or extra text or markup like `<invoke>search pizza</invoke>` around it), the command is still read out of the text where possible, so a formatting slip doesn't turn into an ordering mistake. Each such turn is counted as a **format slip**: shown per episode, in summaries and the comparison table, and in `rle-report`, and marked `[format slip]` in `--explain` traces. Format slips don't affect pass/fail. `rle-report` lists tool and text runs as separate rows, since they're different setups.

Every run is saved automatically to a new `results-<difficulty>-<timestamp>.jsonl` file in the current folder: one line per episode with the full transcript, verdict, and token usage. `--out FILE` saves to a file of your choice instead, adding to it if it already exists (runs are never overwritten), and `--no-save` turns saving off. Result files are git-ignored.

### Aggregate scores across all runs

```sh
uv run rle-report                                # every results*.jsonl in this folder
uv run rle-report results-variants-*.jsonl       # just some files
uv run rle-report --difficulty out_of_stock      # one difficulty
uv run rle-report --csv summary.csv              # also save the table as CSV
```

Prints one row per model (and effort level), combining every saved run and difficulty: runs, episodes, success rate with 95% CI, difficulty-weighted success, success per difficulty, asking judgment, mean steps, invalid actions per episode, total cost and cost per pass.

Each result records the environment version (`ENV_VERSION` in `tasks.py`), which changes whenever scenarios or grading change for the same seed. If your saved results span versions, the report warns you; use `--env-version N` to report just one. Version 2 made the customer's replies to `ask` name the exact menu items, so results saved before it aren't directly comparable.

Combining runs makes the intervals narrower and the weighted score steadier: a scenario's difficulty is pooled over every model that has ever run it, so run models on the same seeds for the fairest comparison. The report warns when models ran different scenarios. Runs saved before per-episode token usage was recorded have no cost; costs that cover only some episodes are marked `*`.

### Comparing models

`--models` takes a comma-separated list, using the short names `opus` (`claude-opus-5-5`, the default), `sonnet` (`claude-sonnet-5-5`) and `haiku` (`claude-haiku-5-5`), or any full model id:

```sh
uv run rle-eval --models opus,sonnet,haiku --difficulty variants --episodes 20
```

Every model plays the same seeds at the same `--effort`. Each model gets its own results section, and the run ends with a side-by-side table: success rate, reward, steps, invalid actions, how often it asked the customer, tokens, and success per scenario type. It also lists the seeds where the models disagree, which are the best ones to look at with `--explain`. Each `--out` record includes `model` and `effort`.

**Reading the scores:**

- **Success rate with a 95% confidence interval**, e.g. `17/20 85% (64-95%)`. The interval is the range the true success rate plausibly falls in, given how few episodes were run (Wilson score interval). Under the table, each pair of models is labelled "clearly better" only if their intervals don't overlap; otherwise the difference may be luck, and more `--episodes` will narrow the intervals. Per-scenario-type rows have only a few episodes each, so their intervals are wide.
- **Difficulty-weighted success** (comparison table only). Each scenario's difficulty is the share of the compared models that failed it: 0 if every model passed, 1 if every model failed. A model's weighted score is the difficulty of the scenarios it passed divided by the total difficulty. So scenarios every model passes count for nothing and can't inflate the score, while passing a scenario most models failed counts the most. The summary says how many scenarios counted and lists the hardest seeds.
  - The weights come from the models in the run, so the score is a comparison between those models, not an absolute grade: the same model can score differently next to different models. It needs at least 2 models and isn't shown for a single-model run.
  - It has no confidence interval. When few scenarios count (most were passed by everyone), treat it as a rough signal and run more episodes or a harder difficulty.
- **Asking judgment**, as two rates with confidence intervals:
  - *asked when needed*: of the episodes where the customer's wishes were unstated (out-of-stock `unstated`, variants `ambiguous`), the share where the agent used `ask`. Higher is better.
  - *asked when not needed*: of all other episodes, where the request already said what to do, the share where it asked anyway. Lower is better. These asks don't fail the episode (they only cost the normal -0.01 step), so this rate is the only place over-asking shows up. Episode lines mark them `asked customer (not needed)`.

  Read them together: a model that always asks scores 100% on the first and badly on the second. Both count episodes, not `ask` commands.
- **Cost and cost per pass**, in USD, from each model's token usage (uncached input, cache reads, cache writes and output, which includes thinking) at the list prices in `src/rle_online_ordering/scoring.py`. Cost per pass is the total cost divided by the number of passed episodes, so a cheap model that fails often can still cost more per pass than an expensive one. Prices are first-party API rates as of 2026-11; update `PRICES` if they change. Models without a price show `n/a`.

Models run one after another, so a three-model run takes about three times as long and costs the sum of the three. Haiku is much cheaper per token than Sonnet, and Sonnet is cheaper than Opus.

## Rewards

| Event | Reward |
|---|---|
| Valid command | -0.01 |
| Invalid command | -0.05 |
| `checkout` or `cancel` that matches what the customer wanted | +1.0 (episode ends) |
| `checkout` or `cancel` that doesn't | -1.0 (episode ends) |

An episode is truncated after `max_steps` actions (default 20).
