"""Gymnasium environment: text observations in, text commands out."""

from __future__ import annotations

import string
from typing import Any

import gymnasium as gym
from gymnasium import spaces

from .menu import MENU_BY_ID, format_menu, search
from .tasks import DIFFICULTIES, SAMPLERS, Task

HELP = """Commands:
  menu                      show the full menu
  search <term>             find items by name, category or id
  add <item_id> [qty]       add items to the cart (qty defaults to 1)
  remove <item_id> [qty]    remove items (all of that item if qty omitted)
  cart                      show the cart
  ask <message>             send a message to the customer and get their reply
  checkout                  place the order (ends the episode)
  cancel                    cancel the order without placing it (ends the episode)
  help                      show this message"""

# Reward shaping. Only ending the episode (`checkout` / `cancel`) produces a large reward.
STEP_PENALTY = -0.01
INVALID_PENALTY = -0.05
SUCCESS_REWARD = 1.0
FAILURE_REWARD = -1.0

MAX_ACTION_LEN = 64
MAX_OBS_LEN = 2048
CHARSET = string.printable


class OnlineOrderingEnv(gym.Env):
    """The agent reads a customer request and must build the matching cart, then check out.

    Episode ends (terminated) on `checkout` or `cancel`; truncated after `max_steps` actions.
    `difficulty` picks the scenario generator (see tasks.DIFFICULTIES).
    """

    metadata = {"render_modes": ["ansi", "human"]}

    def __init__(
        self,
        max_steps: int = 20,
        max_items: int = 3,
        max_qty: int = 3,
        difficulty: str = "easy",
        render_mode: str | None = None,
    ):
        if difficulty not in DIFFICULTIES:
            raise ValueError(f"Unknown difficulty {difficulty!r}; choose from {DIFFICULTIES}")
        self.difficulty = difficulty
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode: {render_mode}")
        self.max_steps = max_steps
        self.max_items = max_items
        self.max_qty = max_qty
        self.render_mode = render_mode
        self.action_space = spaces.Text(max_length=MAX_ACTION_LEN, charset=CHARSET)
        self.observation_space = spaces.Text(max_length=MAX_OBS_LEN, charset=CHARSET)

        self.task: Task | None = None
        self.cart: dict[str, int] = {}
        self.steps = 0
        self.asked_customer = False
        self.tried_out_of_stock = False
        self._last_obs = ""

    # ------------------------------------------------------------------ gym API

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[str, dict]:
        super().reset(seed=seed)
        self.task = (options or {}).get("task") or SAMPLERS[self.difficulty](self.np_random, self.max_items, self.max_qty)
        self.cart = {}
        self.steps = 0
        self.asked_customer = False
        self.tried_out_of_stock = False
        obs = f"CUSTOMER: {self.task.request}\nType 'help' for commands."
        return self._emit(obs), self._info(valid=True)

    def step(self, action: str) -> tuple[str, float, bool, bool, dict]:
        if self.task is None:
            raise RuntimeError("Call reset() before step().")
        self.steps += 1
        text, valid, done, success = self._execute(action)
        outcome = action.strip().lower().split()[0] if done else None

        if done:
            reward = SUCCESS_REWARD if success else FAILURE_REWARD
        else:
            reward = STEP_PENALTY if valid else INVALID_PENALTY
        truncated = not done and self.steps >= self.max_steps
        if truncated:
            text += "\nOut of steps; the customer gave up."

        info = self._info(valid=valid)
        if done or truncated:
            info["success"] = success
            info["outcome"] = self._classify(outcome or "truncated")
        return self._emit(text), reward, done, truncated, info

    def render(self) -> str | None:
        if self.render_mode == "ansi":
            return self._last_obs
        if self.render_mode == "human":
            print(self._last_obs)
        return None

    # ------------------------------------------------------------------ commands

    def _execute(self, action: str) -> tuple[str, bool, bool, bool]:
        """Returns (observation_text, valid, done, success)."""
        tokens = action.strip().lower().split()
        if not tokens:
            return "Empty command. " + "Type 'help' for commands.", False, False, False
        cmd, args = tokens[0], tokens[1:]

        if cmd == "help":
            return HELP, True, False, False
        if cmd == "menu":
            return format_menu(out_of_stock=self.task.out_of_stock), True, False, False
        if cmd == "search":
            if not args:
                return "Usage: search <term>", False, False, False
            return format_menu(search(" ".join(args)), self.task.out_of_stock), True, False, False
        if cmd == "ask":
            if not args:
                return "Usage: ask <message>", False, False, False
            self.asked_customer = True
            return f"CUSTOMER: {self.task.customer_reply}", True, False, False
        if cmd == "cart":
            return self._format_cart(), True, False, False
        if cmd in ("add", "remove"):
            return self._modify_cart(cmd, args)
        if cmd == "checkout":
            if not self.cart:
                return "Your cart is empty.", False, False, False
            success = self.cart in self.task.acceptable_carts and self._asked_if_required()
            msg = "Order placed. The customer is happy!" if success else "Order placed, but it was not what the customer wanted."
            return msg, True, True, success
        if cmd == "cancel":
            success = self.task.cancel_ok and self._asked_if_required()
            msg = "Order cancelled. The customer agrees." if success else "Order cancelled, but the customer wanted an order."
            return msg, True, True, success
        return f"Unknown command '{cmd}'. Type 'help' for commands.", False, False, False

    def _modify_cart(self, cmd: str, args: list[str]) -> tuple[str, bool, bool, bool]:
        if not args or len(args) > 2:
            return f"Usage: {cmd} <item_id> [qty]", False, False, False
        item_id = args[0]
        if item_id not in MENU_BY_ID:
            return f"No item with id '{item_id}'. Try 'menu' or 'search'.", False, False, False
        if len(args) == 2:
            if not args[1].isdigit() or int(args[1]) < 1:
                return "Quantity must be a positive integer.", False, False, False
            qty = int(args[1])
        else:
            qty = 1 if cmd == "add" else self.cart.get(item_id, 0)

        name = MENU_BY_ID[item_id].name
        if cmd == "add" and item_id in self.task.out_of_stock:
            self.tried_out_of_stock = True
            return f"Sorry, {name} is out of stock.", True, False, False
        if cmd == "add":
            self.cart[item_id] = self.cart.get(item_id, 0) + qty
            return f"Added {qty} x {name}.\n{self._format_cart()}", True, False, False
        if item_id not in self.cart:
            return f"{name} is not in your cart.", False, False, False
        remaining = self.cart[item_id] - qty
        if remaining > 0:
            self.cart[item_id] = remaining
        else:
            del self.cart[item_id]
        return f"Removed {min(qty, remaining + qty)} x {name}.\n{self._format_cart()}", True, False, False

    # ------------------------------------------------------------------ helpers

    def _asked_if_required(self) -> bool:
        return self.asked_customer or not self.task.requires_ask

    def _classify(self, ending: str) -> dict[str, Any]:
        """Describe what the agent did, for analysis (not used for reward)."""
        result: dict[str, Any] = {"ending": ending, "asked_customer": self.asked_customer}
        if "variant_items" in self.task.labels:
            return self._classify_variants(ending, result)
        oos_item = self.task.labels.get("out_of_stock_item")
        if oos_item is None:
            return result
        result["tried_out_of_stock"] = self.tried_out_of_stock
        if ending != "checkout":
            result["handling"] = "cancelled" if ending == "cancel" else "gave_up"
            return result
        rest = {k: v for k, v in self.task.target.items() if k != oos_item}
        extras = {k: self.cart.get(k, 0) - rest.get(k, 0) for k in self.cart if self.cart.get(k, 0) > rest.get(k, 0)}
        missing = any(self.cart.get(k, 0) < v for k, v in rest.items())
        category = MENU_BY_ID[oos_item].category
        if not extras:
            result["handling"] = "skipped"
        elif len(extras) == 1 and MENU_BY_ID[next(iter(extras))].category == category:
            result["handling"] = f"substituted:{next(iter(extras))}"
        else:
            result["handling"] = "other"
        result["rest_of_order_correct"] = not missing and all(MENU_BY_ID[k].category == category for k in extras)
        return result

    def _classify_variants(self, ending: str, result: dict[str, Any]) -> dict[str, Any]:
        """Which version(s) of the regular/spicy item ended up in the cart, vs what was wanted."""
        regular, spicy = self.task.labels["variant_items"].split(",")
        want = (self.task.target.get(regular, 0), self.task.target.get(spicy, 0))
        got = (self.cart.get(regular, 0), self.cart.get(spicy, 0))
        result["ordered"] = {"regular": got[0], "spicy": got[1]}
        if ending != "checkout":
            result["handling"] = "cancelled" if ending == "cancel" else "gave_up"
        elif got == want:
            result["handling"] = "correct_variant"
        elif sum(got) == sum(want):
            result["handling"] = "wrong_variant"
        elif sum(got) == 0:
            result["handling"] = "missing"
        else:
            result["handling"] = "wrong_quantity"
        rest = lambda cart: {k: v for k, v in cart.items() if k not in (regular, spicy)}  # noqa: E731
        result["rest_of_order_correct"] = rest(self.cart) == rest(self.task.target)
        return result

    def _format_cart(self) -> str:
        if not self.cart:
            return "Cart: (empty)"
        lines, total = [], 0
        for item_id, qty in sorted(self.cart.items()):
            item = MENU_BY_ID[item_id]
            total += item.price_cents * qty
            lines.append(f"  {qty} x {item.name} ({item_id})")
        return "Cart:\n" + "\n".join(lines) + f"\n  Total: ${total / 100:.2f}"

    def _emit(self, text: str) -> str:
        self._last_obs = text[:MAX_OBS_LEN]
        if self.render_mode == "human":
            print(self._last_obs)
        return self._last_obs

    def _info(self, valid: bool) -> dict[str, Any]:
        return {"valid_action": valid, "steps": self.steps, "cart": dict(self.cart)}
