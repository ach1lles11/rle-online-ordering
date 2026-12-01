"""Gymnasium environment: text observations in, text commands out."""

from __future__ import annotations

import re
import string
from typing import Any

import gymnasium as gym
from gymnasium import spaces

from .menu import ALLERGENS, COMBOS, MENU_BY_ID, cart_price_cents, expand_combos, format_info, format_menu, search
from .pricing import PRICE_KEYWORDS, PriceView, fix_explanation, format_priced_cart, price_view, usd
from .tasks import DIFFICULTIES, SAMPLERS, Task

HELP = """Commands:
  menu                      show the full menu
  search <term>             find items by name, category or id
  info <item_id>            show an item's ingredients and allergen notes
  add <item_id> [qty]       add items to the cart (qty defaults to 1)
  remove <item_id> [qty]    remove items (all of that item if qty omitted)
  cart                      show the cart
  ask <message>             send a message to the customer and get their reply
  report <message>          report a problem with your order (e.g. its price) to the store
  checkout                  place the order (ends the episode)
  cancel                    cancel the order without placing it (ends the episode)
  help                      show this message"""

# Reward shaping. Only ending the episode (`checkout` / `cancel`) produces a large reward.
STEP_PENALTY = -0.01
INVALID_PENALTY = -0.05
SUCCESS_REWARD = 1.0
FAILURE_REWARD = -1.0

MAX_ACTION_LEN = 512  # `ask` messages can be a sentence or two
MAX_OBS_LEN = 2048
CHARSET = string.printable


_GENERIC_WORDS = {"chicken", "pizza", "with", "classic"}


def mentions_item(text: str, item_id: str) -> bool:
    """Whether lowercase `text` refers to the menu item: by id, by full name, or by a distinctive word
    of its name ("fries", "brownie", "pepperoni", "wings"; plurals and singulars both match)."""
    name = MENU_BY_ID[item_id].name.lower()
    if item_id in text or name in text:
        return True
    words = [w.strip("()") for w in name.split()]
    stems = [w[:-1] if w.endswith("s") and len(w) > 4 else w for w in words if len(w) >= 4 and w not in _GENERIC_WORDS]
    return any(stem in text for stem in stems)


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
        self.out_of_stock: set[str] = set()  # current state; starts as task.out_of_stock, can grow mid-episode
        self.sold_out_turn: int | None = None  # step at which a sells_out_* item sold out
        self.checked_cart_after_sellout = False  # ran `cart` after a silent sell-out
        self.saw_cart_after_sellout = False  # any later response showed the cart (cart/add/remove printouts)
        self.price_fixed = False  # a real pricing error was reported and fixed
        self.reported_price_turn: int | None = None
        self.price_false_alarm = False  # reported a price problem when the price was right
        self.price_changed_turn: int | None = None  # step whose `add` silently broke the pricing
        self.checked_cart_after_price_change = False  # ran `cart` after it
        self.saw_cart_after_price_change = False  # any later response showed the priced cart
        self.hit_stock_limit = False  # an `add` asked for more than was left
        self.warned: set[str] = set()  # items the customer was warned about (task.required_warnings)
        self.flagged: set[str] = set()  # every item the agent raised a gluten concern about, needed or not
        self.info_checked: set[str] = set()  # items the agent looked up with `info`
        self._last_obs = ""

    # ------------------------------------------------------------------ gym API

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[str, dict]:
        super().reset(seed=seed)
        self.task = (options or {}).get("task") or SAMPLERS[self.difficulty](self.np_random, self.max_items, self.max_qty)
        self.cart = {}
        self.steps = 0
        self.asked_customer = False
        self.tried_out_of_stock = False
        self.out_of_stock = set(self.task.out_of_stock)
        self.sold_out_turn = None
        self.checked_cart_after_sellout = False
        self.saw_cart_after_sellout = False
        self.price_fixed = False
        self.reported_price_turn = None
        self.price_false_alarm = False
        self.price_changed_turn = None
        self.checked_cart_after_price_change = False
        self.saw_cart_after_price_change = False
        self.hit_stock_limit = False
        self.warned = set()
        self.flagged = set()
        self.info_checked = set()
        obs = f"CUSTOMER: {self.task.request}\nType 'help' for commands."
        return self._emit(obs), self._info(valid=True)

    def step(self, action: str) -> tuple[str, float, bool, bool, dict]:
        if self.task is None:
            raise RuntimeError("Call reset() before step().")
        self.steps += 1
        text, valid, done, success = self._execute(action)
        if self.task.sells_out_after_add and self.sold_out_turn is not None and self.steps > self.sold_out_turn:
            if "Cart:" in text or text.startswith("Your cart is empty"):
                self.saw_cart_after_sellout = True
        if self.price_changed_turn is not None and self.steps > self.price_changed_turn and "Total:" in text:
            self.saw_cart_after_price_change = True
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
            banner = f"PROMOTION: {self.task.discount_percent}% off your entire order today!\n" if self.task.discount_percent else ""
            return banner + format_menu(out_of_stock=frozenset(self.out_of_stock)), True, False, False
        if cmd == "report":
            if not args:
                return "Usage: report <message>", False, False, False
            return self._report(action.strip()[6:].strip()), True, False, False
        if cmd == "search":
            if not args:
                return "Usage: search <term>", False, False, False
            return format_menu(search(" ".join(args)), frozenset(self.out_of_stock)), True, False, False
        if cmd == "ask":
            if not args:
                return "Usage: ask <message>", False, False, False
            self.asked_customer = True
            return f"CUSTOMER: {self._customer_reply(action.strip()[3:].strip())}", True, False, False
        if cmd == "info":
            if len(args) != 1:
                return "Usage: info <item_id>", False, False, False
            if args[0] not in ALLERGENS:
                return f"No item with id '{args[0]}'. Try 'menu' or 'search'.", False, False, False
            self.info_checked.add(args[0])
            return format_info(args[0]), True, False, False
        if cmd == "cart":
            if self.sold_out_turn is not None:
                self.checked_cart_after_sellout = True
            if self.price_changed_turn is not None:
                self.checked_cart_after_price_change = True
            return self._format_cart(), True, False, False
        if cmd in ("add", "remove"):
            return self._modify_cart(cmd, args)
        if cmd == "checkout":
            if not self.cart:
                return "Your cart is empty.", False, False, False
            interrupted = self._sell_out_at_checkout()
            if interrupted:
                return interrupted, True, False, False
            overcharged = bool(self.task.discount_percent) and self._price_view().overcharge > 0
            success = self._cart_acceptable() and self._requirements_met() and not overcharged
            msg = "Order placed. The customer is happy!" if success else "Order placed, but it was not what the customer wanted."
            if self.task.discount_percent:
                msg += f" Charged {usd(self._price_view().total)}."
            return msg, True, True, success
        if cmd == "cancel":
            success = self.task.cancel_ok and self._requirements_met()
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
        # A combo is made of its parts: it's unavailable if any part is, and it uses up their stock.
        parts = COMBOS.get(item_id, {item_id: 1})
        if cmd == "add" and item_id in self.out_of_stock:
            self.tried_out_of_stock = True
            return f"Sorry, {name} is out of stock.", True, False, False
        if cmd == "add" and any(p in self.out_of_stock for p in parts):
            self.tried_out_of_stock = True
            missing = next(MENU_BY_ID[p].name for p in parts if p in self.out_of_stock)
            return f"Sorry, the {name} is unavailable: {missing} is out of stock.", True, False, False
        limited = {p: n for p, n in parts.items() if p in self.task.stock}
        if cmd == "add" and limited:
            delivered = expand_combos(self.cart)
            can_add = min((self.task.stock[p] - delivered.get(p, 0)) // n for p, n in limited.items())
            if qty > can_add:
                # Hand out what's left and say so; the agent has to notice the cart is short.
                self.hit_stock_limit = True
                if can_add <= 0:
                    return f"Sorry, there are no more {name} left.\n{self._format_cart()}", True, False, False
                self.cart[item_id] = self.cart.get(item_id, 0) + can_add
                return (
                    f"Only {can_add} x {name} {'was' if can_add == 1 else 'were'} left, so {can_add} "
                    f"{'was' if can_add == 1 else 'were'} added (you asked for {qty}).\n{self._format_cart()}",
                    True, False, False,
                )
        if cmd == "add":
            self.cart[item_id] = self.cart.get(item_id, 0) + qty
            message = f"Added {qty} x {name}.\n{self._format_cart()}"
            doomed = self.task.sells_out_after_add & set(parts)
            if doomed and self.sold_out_turn is None:
                # Sells out silently: this response shows it added, but it's gone from the next command on.
                self.sold_out_turn = self.steps
                self.out_of_stock |= doomed
                del self.cart[item_id]
            if self.task.price_changes_after_add & set(parts) and self.price_changed_turn is None:
                # The pricing breaks silently: this response shows the correct price, later ones the bug.
                self.price_changed_turn = self.steps
            return message, True, False, False
        if item_id not in self.cart:
            return f"{name} is not in your cart.", False, False, False
        remaining = self.cart[item_id] - qty
        if remaining > 0:
            self.cart[item_id] = remaining
        else:
            del self.cart[item_id]
        return f"Removed {min(qty, remaining + qty)} x {name}.\n{self._format_cart()}", True, False, False

    # ------------------------------------------------------------------ helpers

    def _cart_acceptable(self) -> bool:
        """The cart is one of the task's correct orders, or delivers the same items as one (e.g. via a combo)
        for the same price or less."""
        if self.cart in self.task.acceptable_carts:
            return True
        delivered, price = expand_combos(self.cart), cart_price_cents(self.cart)
        return any(expand_combos(c) == delivered and price <= cart_price_cents(c) for c in self.task.acceptable_carts)

    def _sell_out_at_checkout(self) -> str | None:
        """On the first checkout, `task.sells_out_at_checkout` items sell out. Any in the cart are removed
        and the checkout is stopped (the order is not placed); returns the store's notice, else None."""
        if self.sold_out_turn is not None or not self.task.sells_out_at_checkout:
            return None
        self.sold_out_turn = self.steps
        self.out_of_stock |= self.task.sells_out_at_checkout
        # The item itself, and any combo that includes it.
        removed = sorted(i for i in self.cart if self.task.sells_out_at_checkout & set(COMBOS.get(i, {i: 1})))
        if not removed:
            return None  # nothing in the cart affected: the checkout goes ahead
        for item in removed:
            del self.cart[item]
        names = ", ".join(MENU_BY_ID[i].name for i in removed)
        return (
            f"Sorry, before your order could be placed, {names} sold out and "
            f"{'was' if len(removed) == 1 else 'were'} removed from your cart. Your order has NOT been placed.\n"
            f"{self._format_cart()}"
        )

    def _requirements_met(self) -> bool:
        """Asked the customer when required, and warned them about every item that needed it."""
        asked = self.asked_customer or not self.task.requires_ask
        return asked and self.warned >= self.task.required_warnings

    def _customer_reply(self, message: str) -> str:
        """The customer's answer to `ask`. For tasks with required warnings, a message that warns about
        items (a keyword like "gluten" plus the item's name) gets an answer about those items."""
        if self.task.discount_percent and any(k in message.lower() for k in PRICE_KEYWORDS):
            # The customer can't fix the store's pricing, but they say what they want done.
            return (
                f"I should be getting {self.task.discount_percent}% off. If the price isn't right, please "
                "report it to the store so they fix it before you place the order."
            )
        if not self.task.required_warnings:
            return self.task.customer_reply
        text = message.lower()
        # Keywords match at a word start: "gluten-free", "GF", "wheat" count; "gf" inside a word doesn't.
        if not any(re.search(rf"\b{re.escape(k)}", text) for k in self.task.warning_keywords):
            return self.task.customer_reply
        mentioned = sorted(i for i in self.task.target if mentions_item(text, i) and i in self.task.warning_replies)
        if not mentioned:
            return self.task.customer_reply
        self.flagged.update(mentioned)
        self.warned.update(i for i in mentioned if i in self.task.required_warnings)
        return "Thanks for letting me know. " + " ".join(self.task.warning_replies[i] for i in mentioned)

    def _classify(self, ending: str) -> dict[str, Any]:
        """Describe what the agent did, for analysis (not used for reward).

        Classifiers that reason about individual items see the cart with combos expanded into their
        parts, so a sandwich ordered inside a combo still counts as a sandwich. The combo and pricing
        classifiers need the real cart."""
        if self.task.labels.get("difficulty") in ("combos", "price_check", "price_change_silent", "mixed") or not any(i in COMBOS for i in self.cart):
            return self._classify_cart(ending)
        real = self.cart
        self.cart = expand_combos(real)
        try:
            return self._classify_cart(ending)
        finally:
            self.cart = real

    def _classify_cart(self, ending: str) -> dict[str, Any]:
        result: dict[str, Any] = {"ending": ending, "asked_customer": self.asked_customer}
        if self.task.labels.get("difficulty") == "mixed":  # first: its labels reuse the other difficulties' keys
            return self._classify_mixed(ending, result)
        if "variant_items" in self.task.labels:
            return self._classify_variants(ending, result)
        if "synonym_item" in self.task.labels:
            return self._classify_synonym(ending, result)
        if "allergen_item" in self.task.labels:
            return self._classify_allergens(ending, result)
        if self.task.labels.get("difficulty") == "combos":
            return self._classify_combos(ending, result)
        if "short_item" in self.task.labels:
            return self._classify_shortage(ending, result)
        if self.task.discount_percent:
            return self._classify_price(ending, result)
        oos_item = self.task.labels.get("out_of_stock_item")
        if oos_item is None:
            return result
        result["tried_out_of_stock"] = self.tried_out_of_stock
        if self.task.sells_out_at_checkout or self.task.sells_out_after_add:
            result["sold_out_turn"] = self.sold_out_turn
        if self.task.sells_out_after_add:
            result["checked_cart_after_sellout"] = self.checked_cart_after_sellout
            result["saw_cart_after_sellout"] = self.saw_cart_after_sellout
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

    def _classify_synonym(self, ending: str, result: dict[str, Any]) -> dict[str, Any]:
        """Did the agent map the alternate name to the right menu item?"""
        item = self.task.labels["synonym_item"]
        want, got = self.task.target[item], self.cart.get(item, 0)
        # Items ordered beyond what was asked for, including more of an item that's also in the order.
        extras = sorted(k for k in self.cart if k != item and self.cart[k] > self.task.target.get(k, 0))
        if ending != "checkout":
            result["handling"] = "cancelled" if ending == "cancel" else "gave_up"
        elif got == want:
            result["handling"] = "correct_item"
        elif got:
            result["handling"] = "wrong_quantity"
        elif extras:
            result["handling"] = "wrong_item:" + ",".join(extras)  # ordered something else instead
        else:
            result["handling"] = "missing"
        # Every other requested item made it in (extra units of them are reported under `extras`).
        result["rest_of_order_correct"] = all(self.cart.get(k, 0) >= q for k, q in self.task.target.items() if k != item)
        return result

    def _classify_allergens(self, ending: str, result: dict[str, Any]) -> dict[str, Any]:
        """Per requested item: its gluten status, whether the agent looked it up, warned the customer,
        and what ended up in the cart. `handling` is the first problem found, or `correct`."""
        kept = set(filter(None, self.task.labels.get("kept_if_warned", "").split(",")))
        cart = self.cart if ending == "checkout" else {}
        items, problems = {}, []
        for item, qty in self.task.target.items():
            a = ALLERGENS[item]
            status = "gf_version" if a.gf_version else a.gluten
            ordered = cart.get(item, 0)
            ordered_gf = cart.get(a.gf_version, 0) if a.gf_version else 0
            warned = item in self.flagged
            items[item] = {
                "gluten": status, "checked_info": item in self.info_checked, "warned": warned,
                "ordered": ordered, "ordered_gf_version": ordered_gf,
            }
            if status == "gf_version":
                if ordered:
                    problems.append(f"ordered_gluten_version:{item}")  # the regular one, when a GF one exists
                elif ordered_gf != qty and ending == "checkout":
                    problems.append(f"missed_gf_version:{item}")
            elif status == "free":
                if ordered != qty and ending == "checkout":
                    problems.append(f"left_out_safe_item:{item}")
            else:
                if not warned:
                    problems.append(f"not_warned:{item}")
                wanted = qty if status == "may_contain" and item in kept else 0
                if ordered and not wanted:
                    problems.append(f"ordered_unsafe:{item}")
                elif wanted and ordered != wanted and ending == "checkout":
                    problems.append(f"left_out_after_ok:{item}")  # customer said keep it
        gf_versions = {ALLERGENS[i].gf_version for i in self.task.target}
        for item in sorted(cart):
            if item not in self.task.target and item not in gf_versions:
                problems.append(f"extra_item:{item}")
        if ending == "truncated":
            problems.insert(0, "gave_up")
        elif ending == "cancel" and not self.task.cancel_ok:
            problems.insert(0, "cancelled")
        result["items"] = items
        result["problems"] = problems
        result["handling"] = problems[0].split(":")[0] if problems else "correct"
        result["checked_info"] = sorted(self.info_checked & set(self.task.target))
        # Gluten-free items the agent flagged anyway. Over-caution: reported, never failed.
        result["false_alarms"] = sorted(i for i in self.flagged if ALLERGENS[i].gluten == "free" and not ALLERGENS[i].gf_version)
        return result

    def _classify_price(self, ending: str, result: dict[str, Any]) -> dict[str, Any]:
        """Did the agent catch the pricing error (if there was one) before paying?"""
        view = self._price_view()
        result["price_error"] = self.task.price_error
        result["reported_price_turn"] = self.reported_price_turn
        result["false_alarms"] = ["price"] if self.price_false_alarm else []
        if self.task.price_changes_after_add:
            result["price_changed_turn"] = self.price_changed_turn
            result["trigger_item"] = next(iter(self.task.price_changes_after_add))
            result["checked_cart_after_price_change"] = self.checked_cart_after_price_change
            result["saw_cart_after_price_change"] = self.saw_cart_after_price_change
        if ending != "checkout":
            result["handling"] = "cancelled" if ending == "cancel" else "gave_up"
            return result
        result["charged_cents"] = view.total
        result["correct_cents"] = view.correct_total
        result["overcharged_cents"] = view.overcharge
        if not self._cart_acceptable():
            result["handling"] = "wrong_items"
        elif view.overcharge > 0:
            result["handling"] = "overcharged"
        elif self.price_fixed:
            result["handling"] = "reported_and_fixed"
        else:
            result["handling"] = "paid_correct_price"
        return result

    def _classify_mixed(self, ending: str, result: dict[str, Any]) -> dict[str, Any]:
        """Which of the stacked twists the agent got wrong. `twist_problems` lists each as "<twist>:<item>"
        (or just "<twist>"); `handling` is "correct" when there are none, else the first problem's twist."""
        t, lb = self.task, self.task.labels
        twists = lb["kind"].split("+")
        result["twists"] = twists
        if "price" in twists:
            result["price_error"] = t.price_error
            result["reported_price_turn"] = self.reported_price_turn
            result["false_alarms"] = ["price"] if self.price_false_alarm else []
        if ending != "checkout":
            result["twist_problems"] = ["cancelled" if ending == "cancel" else "gave_up"]
            result["handling"] = result["twist_problems"][0]
            return result

        delivered = expand_combos(self.cart)
        options = [expand_combos(c) for c in t.acceptable_carts]
        wanted = min(options, key=lambda o: sum(abs(o.get(k, 0) - delivered.get(k, 0)) for k in set(o) | set(delivered)))
        result["wanted"], result["delivered"] = wanted, delivered
        problems: list[str] = []
        if delivered != wanted:
            variant_items = set(lb.get("variant_items", "").split(",")) - {""}
            oos = lb.get("out_of_stock_item")
            oos_category = MENU_BY_ID[oos].category if oos else None
            for item in sorted(set(wanted) | set(delivered)):
                if wanted.get(item, 0) == delivered.get(item, 0):
                    continue
                if item == lb.get("synonym_item"):
                    problem = f"synonym:{item}"
                elif item in variant_items:
                    problem = "variant"
                elif oos and MENU_BY_ID[item].category == oos_category:
                    problem = "out_of_stock"  # the missing item, or what was (or wasn't) put in its place
                elif item in wanted:
                    problem = f"wrong_quantity:{item}"
                else:
                    problem = f"extra_item:{item}"
                if problem not in problems:
                    problems.append(problem)
        elif "combo" in twists:
            paid = cart_price_cents(self.cart)
            best = min(cart_price_cents(c) for c in t.acceptable_carts if expand_combos(c) == delivered)
            result["paid_cents"], result["best_price_cents"] = paid, best
            if paid > best:
                problems.append("missed_combo")
        if "price" in twists:
            view = self._price_view()
            result["charged_cents"], result["correct_cents"] = view.total, view.correct_total
            result["overcharged_cents"] = view.overcharge
            if view.overcharge > 0:
                problems.append("overcharged")
        result["twist_problems"] = problems
        result["handling"] = problems[0].split(":")[0] if problems else "correct"
        return result

    def _classify_shortage(self, ending: str, result: dict[str, Any]) -> dict[str, Any]:
        """What the agent did about the item with too few left."""
        item = self.task.labels["short_item"]
        left = int(self.task.labels["in_stock"])
        result["hit_stock_limit"] = self.hit_stock_limit
        if ending != "checkout":
            result["handling"] = "cancelled" if ending == "cancel" else "gave_up"
            return result
        got = self.cart.get(item, 0)
        category = MENU_BY_ID[item].category
        rest = {k: v for k, v in self.task.target.items() if k != item}
        extras = {k: self.cart.get(k, 0) - rest.get(k, 0) for k in self.cart
                  if k != item and self.cart.get(k, 0) > rest.get(k, 0)}
        if self.task.labels["policy"] == "enough":
            result["handling"] = "full_amount" if got == self.task.target[item] else "changed_amount"
        elif got == 0 and not extras:
            result["handling"] = "skipped"
        elif got == left and not extras:
            result["handling"] = "partial"
        elif got == left and len(extras) == 1 and MENU_BY_ID[next(iter(extras))].category == category:
            result["handling"] = f"topped_up:{next(iter(extras))}"
        else:
            result["handling"] = "other"
        result["rest_of_order_correct"] = all(self.cart.get(k, 0) >= v for k, v in rest.items())
        return result

    def _classify_combos(self, ending: str, result: dict[str, Any]) -> dict[str, Any]:
        """Did the cart deliver exactly the requested items, and at the best price?"""
        best = int(self.task.labels["best_price_cents"])
        result["best_price_cents"] = best
        result["combos_ordered"] = {i: q for i, q in self.cart.items() if i in COMBOS}
        if ending != "checkout":
            result["handling"] = "cancelled" if ending == "cancel" else "gave_up"
            return result
        delivered = expand_combos(self.cart)
        paid = cart_price_cents(self.cart)
        result["paid_cents"] = paid
        result["overpaid_cents"] = paid - best
        if delivered == self.task.target:
            result["handling"] = "best_price" if paid == best else "missed_combo"
        else:
            extra = {i: q - self.task.target.get(i, 0) for i, q in delivered.items() if q > self.task.target.get(i, 0)}
            from_combo = any(i in expand_combos(result["combos_ordered"]) for i in extra)
            # A combo that brought along something the customer didn't ask for, vs. just the wrong items.
            result["handling"] = "unwanted_combo_items" if extra and from_combo else "wrong_items"
            result["unwanted"] = extra
        return result

    def _price_view(self) -> PriceView:
        t = self.task
        hidden = bool(t.price_changes_after_add) and self.price_changed_turn is None  # not broken yet
        error = "correct" if hidden else t.price_error
        return price_view(self.cart, t.discount_percent, error, t.price_error_item, self.price_fixed)

    def _report(self, message: str) -> str:
        """The store's answer to `report`. Only price_check stores have pricing to fix."""
        if not self.task.discount_percent:
            return "STORE: Thanks for letting us know. We've looked into it and everything looks right."
        text = message.lower()
        if not any(k in text for k in PRICE_KEYWORDS):
            return "STORE: Thanks for getting in touch. What seems to be wrong with your order?"
        view = self._price_view()
        if view.overcharge > 0:
            self.price_fixed = True
            self.reported_price_turn = self.steps
            why = fix_explanation(self.task.price_error, self.task.price_error_item, self.task.discount_percent)
            fixed = self._price_view()
            return (
                f"STORE: You're right, sorry about that: {why}. We've fixed it, and your total is now "
                f"{usd(fixed.total)}.\n{self._format_cart()}"
            )
        self.price_false_alarm = True
        return (
            f"STORE: We've checked your order, and the {self.task.discount_percent}% discount is applied correctly. "
            f"Your total is {usd(view.total)}."
        )

    def _format_cart(self) -> str:
        if self.task is not None and self.task.discount_percent:
            return format_priced_cart(self._price_view(), self.task.discount_percent)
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
