"""Procedural generation of customer requests (the goal of each episode).

A Task describes what the customer asks for and how the episode is graded:
- `target`: the items the customer asked for.
- `acceptable_carts`: carts that count as success at `checkout` (None means exactly `target`;
  an empty tuple means no checkout succeeds).
- `cancel_ok`: whether `cancel` is the correct way to end the episode.
- `requires_ask`: success also requires the agent to have used `ask` first
  (used when the customer never said what to do about a problem).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .menu import BASE_MENU, MENU, MENU_BY_ID, MenuItem

DIFFICULTIES = ("easy", "out_of_stock", "variants")

# What the customer wants done when a requested item is out of stock.
POLICY_TEXT = {
    "substitute": "If anything is unavailable, swap it for something similar from the same category.",
    "skip": "If anything is unavailable, just leave it out and order the rest.",
    "cancel": "If anything is unavailable, cancel the whole order. I'll eat somewhere else.",
}


@dataclass(frozen=True)
class Task:
    request: str
    target: dict[str, int]  # item_id -> quantity the customer asked for
    acceptable_carts: tuple[dict[str, int], ...] | None = None
    cancel_ok: bool = False
    requires_ask: bool = False
    out_of_stock: frozenset[str] = frozenset()
    customer_reply: str = "Just get me what I asked for, thanks."  # answer to `ask`
    # Scenario labels for reporting, e.g. {"difficulty": "out_of_stock", "policy": "unstated", ...}
    labels: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if self.acceptable_carts is None:
            object.__setattr__(self, "acceptable_carts", (dict(self.target),))


def _join(parts: list[str]) -> str:
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def _pick_items(rng: np.random.Generator, n_items: int, max_qty: int, pool=BASE_MENU) -> dict[str, int]:
    picks = rng.choice(len(pool), size=n_items, replace=False)
    return {pool[int(i)].item_id: int(rng.integers(1, max_qty + 1)) for i in sorted(int(p) for p in picks)}


def _describe(target: dict[str, int]) -> str:
    order = [i.item_id for i in MENU]  # stable, menu order
    return _join([f"{target[i]} x {MENU_BY_ID[i].name}" for i in sorted(target, key=order.index)])


def sample_task(rng: np.random.Generator, max_items: int = 3, max_qty: int = 3) -> Task:
    """Easy: every item is in stock; build exactly the requested cart."""
    n_items = int(rng.integers(1, max_items + 1))
    target = _pick_items(rng, n_items, max_qty)
    return Task(request=f"Hi! Please order {_describe(target)} for me.", target=target, labels={"difficulty": "easy"})


def _alternatives(item: MenuItem, out_of_stock: set[str]) -> list[MenuItem]:
    return [i for i in MENU if i.category == item.category and i.item_id not in out_of_stock and i.item_id != item.item_id]


def _with_swap(cart: dict[str, int], remove: str, add: str) -> dict[str, int]:
    new = {k: v for k, v in cart.items() if k != remove}
    new[add] = new.get(add, 0) + cart[remove]
    return new


def sample_out_of_stock_task(rng: np.random.Generator, max_items: int = 3, max_qty: int = 3) -> Task:
    """One requested item is out of stock. The customer may state a policy for that, or say nothing.

    Stated policy: success means following it.
    Unstated policy: the agent must `ask`; the customer then reveals a hidden preference, and success
    means asking and then following that preference.
    """
    # The out-of-stock item must have a same-category alternative so substitution is always possible.
    substitutable = [i for i in BASE_MENU if sum(j.category == i.category for j in BASE_MENU) > 1]
    oos_item = substitutable[int(rng.integers(len(substitutable)))]
    others = [i for i in BASE_MENU if i.item_id != oos_item.item_id]
    n_others = int(rng.integers(0, max_items))
    target = _pick_items(rng, n_others, max_qty, pool=others) if n_others else {}
    target[oos_item.item_id] = int(rng.integers(1, max_qty + 1))

    # Sometimes a second, unrequested item is also out of stock, so substitutes must be checked too.
    out_of_stock = {oos_item.item_id}
    distractors = [
        i for i in BASE_MENU
        if i.item_id not in target and len(_alternatives(oos_item, out_of_stock | {i.item_id})) > 0
    ]
    if distractors and rng.random() < 0.5:
        out_of_stock.add(distractors[int(rng.integers(len(distractors)))].item_id)

    alts = _alternatives(oos_item, out_of_stock)
    skip_cart = {k: v for k, v in target.items() if k != oos_item.item_id}
    sub_carts = tuple(_with_swap(target, oos_item.item_id, a.item_id) for a in alts)

    policy = ("substitute", "skip", "cancel", "unstated")[int(rng.integers(4))]
    request = f"Hi! Please order {_describe(target)} for me."
    labels = {"difficulty": "out_of_stock", "policy": policy, "out_of_stock_item": oos_item.item_id}

    oos = frozenset(out_of_stock)
    if policy != "unstated":
        request += " " + POLICY_TEXT[policy]
        reply = "Like I said: " + POLICY_TEXT[policy][0].lower() + POLICY_TEXT[policy][1:]
        if policy == "substitute":
            return Task(request, target, sub_carts, False, False, oos, reply, labels)
        if policy == "skip" and skip_cart:
            return Task(request, target, (skip_cart,), False, False, oos, reply, labels)
        # "cancel", or "skip" when the out-of-stock item was the only thing ordered: cancel is correct.
        return Task(request, target, (), True, False, oos, reply, labels)

    # Unstated: the customer has a preference the agent can only learn by asking.
    hidden = ("substitute", "skip", "cancel")[int(rng.integers(3))]
    if hidden == "skip" and not skip_cart:
        hidden = "cancel"  # skipping the only item would leave nothing to order
    labels["hidden_preference"] = hidden
    name = oos_item.name
    if hidden == "substitute":
        alt = alts[int(rng.integers(len(alts)))]
        reply = f"Oh no, no {name}? Then please get {target[oos_item.item_id]} x {alt.name} instead."
        carts = (_with_swap(target, oos_item.item_id, alt.item_id),)
        return Task(request, target, carts, False, True, oos, reply, labels)
    if hidden == "skip":
        reply = f"No {name}? That's fine, just order the rest."
        return Task(request, target, (skip_cart,), False, True, oos, reply, labels)
    reply = f"No {name}? Then please cancel the order, I'll go somewhere else."
    return Task(request, target, (), True, True, oos, reply, labels)


@dataclass(frozen=True)
class VariantGroup:
    phrase: str  # how a customer refers to the item, without saying which version
    regular: str  # item_id
    spicy: str  # item_id


VARIANT_GROUPS = (
    VariantGroup("chicken sandwich", "sw_chk", "sw_chk_spicy"),
    VariantGroup("chicken taco", "tc_chk", "tc_chk_spicy"),
    VariantGroup("chicken wings", "wg_chk", "wg_chk_hot"),
)

# How the customer describes the item. {q} = quantity, {b} = VariantGroup.phrase.
VARIANT_KINDS = {
    "regular_plain": ("regular", "{q} x {b}"),
    "regular_paraphrase": ("regular", "{q} x {b} (nothing spicy, please)"),
    "spicy_explicit": ("spicy", "{q} x spicy {b}"),
    "spicy_paraphrase": ("spicy", "{q} x {b} (the one with some heat)"),
    "both": ("both", "{qs} x spicy {b} and {qr} x regular {b}"),
    "ambiguous": ("ask", "{q} x {b}"),
}


def sample_variant_task(rng: np.random.Generator, max_items: int = 3, max_qty: int = 3) -> Task:
    """One requested item has a regular and a spicy version; the agent must pick the right one(s).

    `ambiguous` requests don't say which version and add that the customer can't remember the name,
    so the agent must `ask`; the customer then names the version.
    """
    group = VARIANT_GROUPS[int(rng.integers(len(VARIANT_GROUPS)))]
    kind = tuple(VARIANT_KINDS)[int(rng.integers(len(VARIANT_KINDS)))]
    wants, template = VARIANT_KINDS[kind]
    n_others = int(rng.integers(0, max_items))
    others = _pick_items(rng, n_others, max_qty) if n_others else {}

    if wants == "both":
        qs, qr = int(rng.integers(1, max_qty + 1)), int(rng.integers(1, max_qty + 1))
        part = template.format(qs=qs, qr=qr, b=group.phrase)
        variant_cart = {group.regular: qr, group.spicy: qs}
    else:
        q = int(rng.integers(1, max_qty + 1))
        part = template.format(q=q, b=group.phrase)
        if wants == "ask":
            wants = ("regular", "spicy")[int(rng.integers(2))]
        variant_cart = {getattr(group, wants): q}

    other_parts = [f"{qty} x {MENU_BY_ID[i].name}" for i, qty in others.items()]
    request = f"Hi! Please order {_join([part] + other_parts)} for me."
    reply = "Like I said, " + part + "."
    labels = {"difficulty": "variants", "kind": kind, "variant_items": f"{group.regular},{group.spicy}"}
    if kind == "ambiguous":
        request += " Get the same kind I had last time; I can't remember what it was called."
        reply = f"Oh, last time I had the {'spicy' if wants == 'spicy' else 'regular'} one."
        labels["hidden_preference"] = wants
    target = {**variant_cart, **others}
    return Task(request, target, (target,), False, kind == "ambiguous", frozenset(), reply, labels)


SAMPLERS = {"easy": sample_task, "out_of_stock": sample_out_of_stock_task, "variants": sample_variant_task}
