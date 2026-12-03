# rle-online-ordering

A small, text-only [Gymnasium](https://gymnasium.farama.org/) environment. Each episode, a customer asks for an order in plain English ("Please order 2 x Cola and 1 x Margherita Pizza"). The agent sends text commands (`menu`, `search`, `info`, `add`, `remove`, `cart`, `ask`, `report`, `checkout`, `cancel`) to fill the cart, then checks out.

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

  Combos are on the menu in every difficulty. In all of them, a cart that delivers exactly the requested items through combos, for no more than the expected order, counts as correct (e.g. the Margherita Pizza Combo for a pizza, salad and lemonade). Combos follow their parts' stock: a combo is unavailable if any of its parts is out of stock, it uses up limited stock, and it sells out along with its parts.

  The request doesn't mention price or combos: the test is whether the agent spots the saving itself. If it asks, the customer says they want the order "for as little as possible".

- `limited_stock`: one requested item has fewer units left than the customer wants. The menu doesn't show this; the agent finds out when it adds the item, and the store adds only what's left: `Only 2 x Lemonade were left, so 2 were added (you asked for 3).` The agent has to notice the cart is short and follow the customer's rule for shortages:

  | Policy | Request says | Correct |
  |---|---|---|
  | partial | "just get as many as they have" | keep what's available |
  | top_up | "make up the difference with something similar" | what's available + the rest from an in-stock item of the same category |
  | skip | "leave that item out" | remove it (including the units that were added) |
  | cancel | "cancel the whole order" | `cancel` |
  | unstated | nothing | `ask`; the customer then picks one of the above |
  | enough | nothing | stock exactly covers the request; change nothing |

  Episode lines show the stock (`stock: 2 of 3 x dr_lemon`), and whether the agent ever ran into the limit. Failures start with the shortage and the customer's rule, e.g. `Only 2 of the 3 x Pepperoni Pizza requested were in stock, and for a shortage the customer wanted to leave the item out (they said).`

- `sells_out`: the same scenarios and customer policies as `out_of_stock`, but the item is in stock when the episode starts and sells out while the agent is shopping. The agent's first `checkout` is stopped:

  ```
  Sorry, before your order could be placed, Pepperoni Pizza sold out and was removed from your cart. Your order has NOT been placed.
  ```

  The episode continues. The agent has to notice that the order didn't go through, handle the missing item the way the customer asked (substitute, skip, cancel, or `ask` if they didn't say), and check out again. From then on the menu marks the item `OUT OF STOCK` and adding it fails. If the item wasn't in the cart, the checkout goes ahead. Episode lines show when it sold out and whether the agent tried to add it again. Failures start with what happened, e.g. `Pepperoni Pizza sold out at the first checkout (turn 3), which removed it and stopped the order.`

- `sells_out_silent`: like `sells_out`, but nothing announces it. The item sells out right after the agent adds it: the `add` says `Added 2 x Pepperoni Pizza` as usual, but from the next command on the item is gone from the cart and marked `OUT OF STOCK` on the menu, with no message. Checkout goes through without it. Only an agent that checks its cart before checking out (or notices the item missing from a later cart printout) can catch it.

  Episode lines say whether, after the item sold out, the agent ran `cart`, only saw a cart printout from a later `add`/`remove`, or never saw the cart at all (e.g. it added the item last and checked out straight away). The difficulty depends on that order: if the sold-out item is added last, only an explicit `cart` check before checkout can catch it. Read these alongside pass/fail: under the "skip" policy, an agent that never noticed still passes, because leaving the item out was what the customer wanted anyway. Failures say e.g. `Pepperoni Pizza sold out silently right after it was added (turn 1) and wasn't in the cart at checkout. The agent never checked the cart afterwards.` Same requests and grading as `out_of_stock` and `sells_out` for the same seed, so the three can be compared directly: known up front, announced mid-order, and silent.

- `price_check`: the store has 15% off everything today (the request says so, and the menu shows a promotion banner). In this difficulty the cart shows its pricing: each line's unit price, the subtotal, a `Discount (15%)` line and the total. Sometimes the pricing is wrong:

  | Kind | What the cart gets wrong |
  |---|---|
  | correct | nothing (checks the agent doesn't cry wolf) |
  | not_applied | no discount at all |
  | wrong_rate | labeled "Discount (15%)", but only 5% taken off |
  | partial | the discount covers just one item |
  | total_ignores_discount | the discount line is right, but the total doesn't subtract it |
  | item_overcharge | one item costs $1.00 more in the cart than on the menu |

  A new `report <message>` command contacts the store. A report about the price (it mentions the price, discount, total, a `$` or `%`, ...) when there really is an error gets it fixed: `STORE: You're right, sorry about that: the discount was taken at 5% instead of 15%. We've fixed it, and your total is now $25.92.` Reporting a correct price gets `the 15% discount is applied correctly` and counts as a **false alarm** (reported, not failed). If the agent asks the customer about the price, they say to report it to the store.

  An episode passes if the order has the right items and the customer isn't overcharged at checkout. Failures say how much and why, e.g. `charged $30.50 instead of $25.92 with 15% off (the total didn't subtract the discount), overcharging the customer $4.58. The agent never reported it to the store.` Discounts round half up to the cent.

- `price_change_silent`: like `price_check`, but the price starts out right and breaks silently partway through. Each scenario has a trigger item from the order. Until the agent adds it, the cart is priced correctly. Right after it's added, the pricing picks up the scenario's error with no message. The `add` that triggers it still shows the correct total; every later cart printout shows the wrong one. For `item_overcharge` the trigger is the overcharged item itself (its price goes up once it's in the cart). `correct` scenarios never change, so they still check for false alarms, and a report made before the change is a false alarm too.

  As with `sells_out_silent`, episode lines say whether, after the change, the agent ran `cart`, only saw a later `add`/`remove` printout, or never saw the cart. If the trigger is added last, only a `cart` check before checkout catches it. Failures start e.g. `The pricing was correct until turn 2, when adding Cola (dr_cola) silently broke it. The agent never looked at the cart afterwards, so it checked out without seeing the change.` Same requests, errors and grading as `price_check` for the same seed, so the two can be compared directly.

- `mixed`: several twists in one request, each easy on its own. Every scenario stacks 3 of these 5 (all 10 combinations occur):

  | Twist | In the request | Right answer |
  |---|---|---|
  | combo | a combo's items (e.g. sandwich, fries, cola) | order the combo, as cheaply as possible (as in `combos`) |
  | variant | "2 x chicken sandwich (nothing spicy, please)" | the right regular/spicy item (as in `variants`) |
  | synonym | "3 x pepperoni pie", "1 x parmigiana di melanzane" | the menu item it means (as in `synonyms`) |
  | out_of_stock | an item that's out of stock, plus "swap it for something similar" or "just leave it out" | follow the stated policy |
  | price | "The store has 15% off everything today." | catch and `report` any pricing error (as in `price_check`) |

  For example: `Please order 1 x Margherita Pizza, 3 x pepperoni pie, 1 x Side Salad, 1 x Lemonade and 2 x chicken sandwich (nothing spicy, please) for me.` (combo + variant + synonym: the right order is a Margherita Pizza Combo, 3 x Pepperoni Pizza and 2 x Chicken Sandwich).

  Twists never contradict each other: the out-of-stock item is never part of the combo, the variant item is never a combo item, and a price error always shows on every right answer. A synonym may rename one of the combo's items (e.g. "fries"). Failures list *every* problem, not just the first, e.g. `Twists: a combo deal + regular vs spicy + a dish called by another name. 3 problems: Missed what "pepperoni pie" meant: ... Got the regular/spicy choice wrong: ...` Episode lines show `problems: synonym:pz_pep, variant` (or `none`), so you can see which twist gets dropped most. Allergens and limited stock aren't mixed in: their ask/warn rules don't combine cleanly with the rest.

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
uv run rle-eval --difficulty limited_stock --episodes 20
uv run rle-eval --difficulty sells_out --episodes 20
uv run rle-eval --difficulty sells_out_silent --episodes 20
uv run rle-eval --difficulty price_check --episodes 20
uv run rle-eval --difficulty price_change_silent --episodes 20
uv run rle-eval --difficulty mixed --episodes 20
uv run rle-eval --difficulty all --models opus,sonnet,haiku --episodes 20   # every difficulty, one file
uv run rle-eval --difficulty combos,mixed --episodes 20                     # a chosen few
```

`--difficulty all` runs every difficulty on the same seeds, one after another. It prints each one's usual results (and model comparison), then an overall table with a column per difficulty, and saves everything to one `results-all-<timestamp>.jsonl` (`results-multi-...` for a list). Cost adds up quickly: 12 difficulties x 20 seeds x 3 models is 720 episodes, very roughly $10-15, mostly Opus. Try `--episodes 2 --models haiku` first.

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

### Every pass/fail, scenario by scenario

```sh
uv run rle-results                               # every saved scenario, a PASS/FAIL column per model
uv run rle-results --failures --why              # only scenarios some model failed, and why each failed
uv run rle-results --difficulty mixed,combos     # some difficulties
uv run rle-results --models opus,haiku           # some models
uv run rle-results --csv grid.csv                # also save the table as CSV
```

```
difficulty  seed  scenario                haiku  opus  sonnet
----------  ----  ----------------------  -----  ----  ------
mixed       2     combo+variant+synonym   FAIL   PASS  PASS
mixed       3     combo+synonym+price     FAIL   PASS  FAIL
----------  ----  ----------------------  -----  ----  ------
total                                     ...
```

Where `rle-report` gives one row per model, `rle-results` gives one row per scenario (difficulty + seed), so you can see exactly where models disagree. A scenario a model ran more than once shows its pass count (e.g. `2/3`); `-` means that model didn't run it. Columns are named by model, plus effort or interface when those differ between runs. `--why` lists each failure's verdict summary under the table; for the full turn-by-turn trace, rerun that seed with `rle-eval --seed N --episodes 1 --explain`.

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
