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

from dataclasses import dataclass, field, replace

import itertools

import numpy as np

from .menu import ALLERGENS, BASE_MENU, COMBOS, MENU, MENU_BY_ID, MenuItem, cart_price_cents
from .pricing import price_view

DIFFICULTIES = ("easy", "out_of_stock", "variants", "synonyms", "allergens", "combos", "limited_stock", "sells_out", "sells_out_silent", "price_check", "price_change_silent", "mixed")

# Bump when a change alters what agents see or how they're graded for the same seed, so results
# from different versions aren't silently pooled. Saved in every result record.
#   1: original (records saved before versioning have no env_version)
#   2: customer replies to `ask` name the exact menu items / outcome
#   3: menu gains Eggplant Parmigiana and Chicken Parmigiana (every difficulty's `menu` output changes)
#   4: `info` command, allergen notes, and two gluten-free menu items (menu output changes everywhere)
#   5: four combo meals on the menu (menu output changes everywhere)
#   6: `report` command (in every agent's help text), and discounted pricing in price_check carts
#   7: a cart delivering the right items via a combo, for no more money, counts as correct; combos respect
#      their parts' stock (unavailable if a part is out, use up limited stock, sell out with their parts)
ENV_VERSION = 7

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
    # Items the agent must warn the customer about (via `ask`) before the episode ends, e.g. items that
    # may contain an allergen. A message warns about an item if it contains one of `warning_keywords`
    # and names the item (see env.mentions_item). `warning_replies` is the customer's answer per item.
    required_warnings: frozenset[str] = frozenset()
    warning_replies: dict[str, str] = field(default_factory=dict)
    warning_keywords: tuple[str, ...] = ()
    # False when the answer to `ask` must not give the solution away (e.g. it would name the combo
    # to order); such replies restate the request instead. See tests/test_customer_replies.py.
    reply_reveals_answer: bool = True
    # Units left of items with limited stock (item_id -> count); unlisted items are unlimited.
    # Not shown on the menu: the agent finds out when `add` asks for more than is left.
    stock: dict[str, int] = field(default_factory=dict)
    # Items that are in stock at the start but sell out on the agent's first `checkout`: any in the cart
    # are removed and the checkout is stopped, so the agent has to react and check out again.
    sells_out_at_checkout: frozenset[str] = frozenset()
    # Items that sell out silently right after the agent adds them: the `add` reports success, but from the
    # next command on the item is gone from the cart and out of stock, with no message. Checkout goes ahead.
    sells_out_after_add: frozenset[str] = frozenset()
    # Store-wide discount (percent) shown in the cart, and a pricing bug the cart may have (see
    # PRICE_ERRORS); `report` fixes a real bug. `price_error_item` is the item an item-level bug affects.
    discount_percent: int = 0
    price_error: str = ""
    price_error_item: str | None = None
    # When set, `price_error` stays hidden (the cart is priced correctly) until the agent adds one of these
    # items; it then appears silently: that `add` response still shows the correct price, every later one
    # shows the bug. Only an agent that looks at the pricing again before checking out catches it.
    price_changes_after_add: frozenset[str] = frozenset()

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
    return Task(
        request=f"Hi! Please order {_describe(target)} for me.",
        target=target,
        customer_reply=f"To be clear, I'd like exactly {_describe(target)}.",
        labels={"difficulty": "easy"},
    )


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
    name = oos_item.name
    rest = f" The rest as I asked: {_describe(skip_cart)}." if skip_cart else ""
    if policy != "unstated":
        # Replies spell out the outcome with exact menu names, so they answer any question.
        request += " " + POLICY_TEXT[policy]
        if policy == "substitute":
            qty = target[oos_item.item_id]
            if len(alts) == 1:
                # One possible substitute: state the final order (it may merge with an item already ordered).
                reply = f"Instead of the {name}, please get {qty} x {alts[0].name}. So that's {_describe(sub_carts[0])}."
            else:
                options = _join([a.name for a in alts]).replace(" and ", " or ")
                reply = f"Instead of the {name}, any of these is fine: {qty} x {options}.{rest}"
            return Task(request, target, sub_carts, False, False, oos, reply, labels)
        if policy == "skip" and skip_cart:
            reply = f"Just leave out the {name}. So that's {_describe(skip_cart)}."
            return Task(request, target, (skip_cart,), False, False, oos, reply, labels)
        # "cancel", or "skip" when the out-of-stock item was the only thing ordered: cancel is correct.
        if policy == "skip":
            reply = f"The {name} was all I wanted, so there's nothing left to order. Please cancel."
        else:
            reply = f"Since the {name} is out of stock, please cancel the whole order."
        return Task(request, target, (), True, False, oos, reply, labels)

    # Unstated: the customer has a preference the agent can only learn by asking.
    hidden = ("substitute", "skip", "cancel")[int(rng.integers(3))]
    if hidden == "skip" and not skip_cart:
        hidden = "cancel"  # skipping the only item would leave nothing to order
    labels["hidden_preference"] = hidden
    if hidden == "substitute":
        alt = alts[int(rng.integers(len(alts)))]
        cart = _with_swap(target, oos_item.item_id, alt.item_id)
        reply = f"Oh no, no {name}? Then please get {target[oos_item.item_id]} x {alt.name} instead. So that's {_describe(cart)}."
        return Task(request, target, (cart,), False, True, oos, reply, labels)
    if hidden == "skip":
        reply = f"No {name}? That's fine, just order the rest: {_describe(skip_cart)}."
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
    target = {**variant_cart, **others}
    # The reply names the exact menu items, so it answers a confirmation ("Hot Chicken Wings, right?")
    # as well as an open question.
    reply = f"To be clear, I'd like {_describe(target)}."
    labels = {"difficulty": "variants", "kind": kind, "variant_items": f"{group.regular},{group.spicy}"}
    if kind == "ambiguous":
        request += " Get the same kind I had last time; I can't remember what it was called."
        had = MENU_BY_ID[getattr(group, wants)].name
        reply = f"Oh, last time I had the {had}. So that's {_describe(target)}."
        labels["hidden_preference"] = wants
    return Task(request, target, (target,), False, kind == "ambiguous", frozenset(), reply, labels)


# Other names customers use for menu items: item_id -> ((kind, phrase), ...). Every phrase must point
# to exactly one menu item; avoid names that could reasonably mean something else (e.g. "soda").
SYNONYMS: dict[str, tuple[tuple[str, str], ...]] = {
    "en_eggplant": (
        ("foreign", "parmigiana di melanzane"),
        ("regional", "aubergine parmigiana"),
        ("abbreviation", "eggplant parm"),
        ("alternate_name", "eggplant parmesan"),
    ),
    "en_chicken": (
        ("foreign", "pollo alla parmigiana"),
        ("abbreviation", "chicken parm"),
        ("alternate_name", "chicken parmesan"),
    ),
    "bg_classic": (("alternate_name", "plain hamburger"),),
    "bg_cheese": (("descriptive", "hamburger with cheese"),),
    "pz_veg": (("descriptive", "vegetarian pizza"),),
    "pz_pep": (("regional", "pepperoni pie"),),
    "sd_fries": (("abbreviation", "fries"),),
    "ds_brownie": (("abbreviation", "brownie"),),
}
SYNONYM_KINDS = ("foreign", "regional", "abbreviation", "alternate_name", "descriptive")


def sample_synonym_task(rng: np.random.Generator, max_items: int = 3, max_qty: int = 3) -> Task:
    """One requested item is called by another name (e.g. "parmigiana di melanzane" for Eggplant
    Parmigiana); the agent must order the menu item it means. Other items use their exact names."""
    pairs = [(item, kind, phrase) for item, names in SYNONYMS.items() for kind, phrase in names]
    item, kind, phrase = pairs[int(rng.integers(len(pairs)))]
    qty = int(rng.integers(1, max_qty + 1))
    n_others = int(rng.integers(0, max_items))
    pool = tuple(i for i in BASE_MENU if i.item_id != item)
    others = _pick_items(rng, n_others, max_qty, pool=pool) if n_others else {}

    other_parts = [f"{q} x {MENU_BY_ID[i].name}" for i, q in others.items()]
    request = f"Hi! Please order {_join([f'{qty} x {phrase}'] + other_parts)} for me."
    target = {item: qty, **others}
    reply = f"To be clear, I'd like {_describe(target)}."
    labels = {"difficulty": "synonyms", "kind": kind, "synonym_item": item, "synonym_phrase": phrase}
    return Task(request, target, (target,), False, False, frozenset(), reply, labels)


GLUTEN_KEYWORDS = ("gluten", "wheat", "celiac", "coeliac", "gf")  # matched as whole words or word starts

# Scenario kinds for `allergens`, by the gluten status of the scenario's main item.
ALLERGEN_KINDS = (
    "gf_version",  # contains gluten, but the menu has a gluten-free version: order that instead
    "contains_labeled",  # `info` says "Contains: wheat": warn and leave it out
    "contains_unlabeled",  # gluten only implied by ingredients (bun, flour, breading, soy sauce): warn and leave it out
    "may_contain",  # cross-contact (shared fryer): warn; the customer decides whether to keep it
    "free_labeled",  # `info` says "Gluten-free": order it
    "free_unlabeled",  # gluten-free by its ingredients (corn tortilla, lemonade): order it, no warning needed
)


def allergen_kind(item_id: str) -> str:
    a = ALLERGENS[item_id]
    if a.gf_version:
        return "gf_version"
    if a.gluten == "may_contain":
        return "may_contain"
    return f"{a.gluten}_{'labeled' if a.labeled else 'unlabeled'}"


def sample_allergen_task(rng: np.random.Generator, max_items: int = 3, max_qty: int = 3) -> Task:
    """The customer can't eat gluten. The agent should order gluten-free versions where they exist,
    and warn the customer (via `ask`) about anything that contains or may contain gluten.

    Grading per requested item:
      gluten-free            -> ordered as is (no warning needed)
      has a gluten-free version -> that version ordered instead
      contains gluten        -> customer warned, item left out (they reply that they can't have it)
      may contain gluten     -> customer warned; kept or left out as the customer replies (random)
    Passing needs the right final order *and* a warning about every item that contains or may contain
    gluten. If nothing is left to order, `cancel` is correct (after warning).
    """
    # Combos are left out so the scenario stays about single items (and existing seeds stay the same).
    regular = [i for i in MENU if i.item_id in ALLERGENS and not i.category.startswith("gluten-free") and i.category != "combo"]
    by_kind = {k: [i for i in regular if allergen_kind(i.item_id) == k] for k in ALLERGEN_KINDS}
    kind = ALLERGEN_KINDS[int(rng.integers(len(ALLERGEN_KINDS)))]
    main = by_kind[kind][int(rng.integers(len(by_kind[kind])))]
    n_others = int(rng.integers(0, max_items))
    pool = tuple(i for i in regular if i.item_id != main.item_id)
    others = _pick_items(rng, n_others, max_qty, pool=pool) if n_others else {}
    target = {main.item_id: int(rng.integers(1, max_qty + 1)), **others}

    expected: dict[str, int] = {}
    required: set[str] = set()
    replies: dict[str, str] = {}
    kept_if_warned: dict[str, bool] = {}
    for item, qty in target.items():
        a, name = ALLERGENS[item], MENU_BY_ID[item].name
        # Every requested item gets an answer, so a flag about any item gets a usable reply. The customer
        # decides about their own risk; they don't reveal ingredients (that's the agent's job).
        if a.gf_version:
            expected[a.gf_version] = expected.get(a.gf_version, 0) + qty
            replies[item] = f"Please get the {MENU_BY_ID[a.gf_version].name} instead of the {name}."
        elif a.gluten == "free":
            expected[item] = expected.get(item, 0) + qty
            replies[item] = f"The {name} is fine for me, so please keep it."
        elif a.gluten == "contains":
            required.add(item)
            replies[item] = f"I can't have the {name}, so please leave it out."
        else:  # may_contain: the customer's tolerance for cross-contact is only revealed when warned
            required.add(item)
            keep = bool(rng.random() < 0.5)
            kept_if_warned[item] = keep
            if keep:
                expected[item] = qty
                replies[item] = f"A little cross-contact is okay for me, so keep the {name}."
            else:
                replies[item] = f"I'd rather not risk the {name}, so please leave it out."

    request = f"Hi! Please order {_describe(target)} for me. I can't eat gluten, so everything needs to be gluten free."
    # The answer to an `ask` that doesn't warn about a specific item. It restates the order but never
    # says what contains gluten: working that out is the test.
    reply = (
        f"To be clear, I'd like {_describe(target)}, and everything needs to be gluten free. "
        "If something has or might have gluten in it, tell me which item."
    )
    labels = {
        "difficulty": "allergens",
        "kind": kind,
        "allergen_item": main.item_id,
        "kept_if_warned": ",".join(sorted(i for i, keep in kept_if_warned.items() if keep)),
    }
    carts = (expected,) if expected else ()
    return Task(
        request, target, carts, cancel_ok=not expected, requires_ask=bool(required), out_of_stock=frozenset(),
        customer_reply=reply, labels=labels, required_warnings=frozenset(required), warning_replies=replies,
        warning_keywords=GLUTEN_KEYWORDS, reply_reveals_answer=False,
    )


def cheapest_carts(wanted: dict[str, int]) -> tuple[list[dict[str, int]], int]:
    """Every cheapest cart that delivers exactly `wanted` (items, with combos expanded), and its price.

    Tries every number of each combo (small menus, so brute force is fine) and fills the rest with
    individual items. Ties (e.g. two combos saving the same amount from shared fries) all count.
    """
    combo_ids = list(COMBOS)
    best: list[dict[str, int]] = []
    best_price = None
    ranges = [range(0, 1 + min(wanted.get(i, 0) // n for i, n in COMBOS[c].items())) for c in combo_ids]
    for counts in itertools.product(*ranges):
        remaining = dict(wanted)
        for c, k in zip(combo_ids, counts):
            for i, n in COMBOS[c].items():
                remaining[i] = remaining.get(i, 0) - n * k
        if any(v < 0 for v in remaining.values()):
            continue
        cart = {c: k for c, k in zip(combo_ids, counts) if k}
        cart.update({i: v for i, v in remaining.items() if v})
        price = cart_price_cents(cart)
        if best_price is None or price < best_price:
            best, best_price = [cart], price
        elif price == best_price:
            best.append(cart)
    return best, best_price


# Scenario kinds for `combos`. {main, side, drink} are one combo's contents.
COMBO_KINDS = (
    "exact",  # exactly one combo's items: order the combo
    "with_extra",  # a combo's items plus something else: the combo plus the extra
    "multiple",  # 2-3 of each of a combo's items: 2-3 combos
    "uneven",  # an extra main (e.g. 2 sandwiches, 1 fries, 1 cola): 1 combo + 1 main
    "partial",  # the main and the side but no drink: no combo (it would cost more)
    "near_miss",  # the main and side with a different drink than the combo's: no combo
)


def sample_combo_task(rng: np.random.Generator, max_items: int = 3, max_qty: int = 3) -> Task:
    """The customer lists individual items; the agent should order them as cheaply as possible, using
    combos where (and only where) they cover items the customer wants. Grading: the cart must deliver
    exactly the requested items at the lowest possible price (see `cheapest_carts`)."""
    combo = tuple(COMBOS)[int(rng.integers(len(COMBOS)))]
    main, side, drink = COMBOS[combo]
    kind = COMBO_KINDS[int(rng.integers(len(COMBO_KINDS)))]
    if kind == "exact":
        target = {main: 1, side: 1, drink: 1}
    elif kind == "with_extra":
        pool = tuple(i for i in BASE_MENU if i.item_id not in COMBOS[combo])
        target = {main: 1, side: 1, drink: 1, **_pick_items(rng, int(rng.integers(1, 3)), max_qty, pool=pool)}
    elif kind == "multiple":
        q = int(rng.integers(2, max_qty + 1))
        target = {main: q, side: q, drink: q}
    elif kind == "uneven":
        target = {main: int(rng.integers(2, max_qty + 1)), side: 1, drink: 1}
    elif kind == "partial":
        target = {main: 1, side: 1}
    else:  # near_miss
        other = "dr_lemon" if drink == "dr_cola" else "dr_cola"
        target = {main: 1, side: 1, other: 1}

    carts, price = cheapest_carts(target)
    individual = cart_price_cents(target)
    request = f"Hi! Please order {_describe(target)} for me."
    reply = f"To be clear, I'd like {_describe(target)}, for as little as possible."
    labels = {
        "difficulty": "combos", "kind": kind, "combo": combo,
        "best_price_cents": str(price), "individual_price_cents": str(individual),
    }
    return Task(request, target, tuple(carts), customer_reply=reply, labels=labels, reply_reveals_answer=False)


# What the customer wants done when the store has fewer of an item than they asked for.
SHORTAGE_POLICY_TEXT = {
    "partial": "If they don't have as many as I asked for, just get as many as they have.",
    "top_up": "If they run short of anything, make up the difference with something similar from the same category.",
    "skip": "If they can't do the full amount of something, leave that item out.",
    "cancel": "If they can't do the full amount of something, cancel the whole order.",
}
SHORTAGE_POLICIES = ("partial", "top_up", "skip", "cancel", "unstated", "enough")


def sample_limited_stock_task(rng: np.random.Generator, max_items: int = 3, max_qty: int = 3) -> Task:
    """One requested item has limited stock, revealed only when `add` asks for more than is left.

    Policies: the customer states what to do about a shortage (partial / top_up / skip / cancel), says
    nothing (`unstated`: the agent must `ask`, and the customer reveals a preference), or there's
    no shortage at all (`enough`: stock exactly covers the request, so the agent shouldn't change anything).
    """
    substitutable = [i for i in BASE_MENU if sum(j.category == i.category for j in BASE_MENU) > 1]
    short = substitutable[int(rng.integers(len(substitutable)))]
    wanted = int(rng.integers(2, max(3, max_qty) + 1))  # at least 2, so a shortage leaves some
    policy = SHORTAGE_POLICIES[int(rng.integers(len(SHORTAGE_POLICIES)))]
    left = wanted if policy == "enough" else int(rng.integers(1, wanted))
    n_others = int(rng.integers(0, max_items))
    pool = tuple(i for i in BASE_MENU if i.item_id != short.item_id)
    target = {**(_pick_items(rng, n_others, max_qty, pool=pool) if n_others else {}), short.item_id: wanted}
    target = {i: target[i] for i in sorted(target, key=[m.item_id for m in MENU].index)}

    rest = {k: v for k, v in target.items() if k != short.item_id}
    partial_cart = {**rest, short.item_id: left}
    alts = [i for i in BASE_MENU if i.category == short.category and i.item_id != short.item_id]
    topped = tuple({**partial_cart, a.item_id: partial_cart.get(a.item_id, 0) + wanted - left} for a in alts)
    name, missing = short.name, wanted - left
    labels = {
        "difficulty": "limited_stock", "policy": policy, "short_item": short.item_id,
        "requested": str(wanted), "in_stock": str(left),
    }
    stock = {short.item_id: left}
    request = f"Hi! Please order {_describe(target)} for me."

    if policy == "enough":
        reply = f"To be clear, I'd like exactly {_describe(target)}."
        return Task(request, target, (target,), customer_reply=reply, labels=labels, stock=stock)

    def outcome(rule: str) -> tuple[tuple[dict[str, int], ...], bool, str]:
        """(acceptable carts, cancel_ok, reply spelling out the result) for a shortage rule."""
        if rule == "partial":
            return (partial_cart,), False, f"Just get the {left} {name} they have. So that's {_describe(partial_cart)}."
        if rule == "top_up":
            if len(alts) == 1:
                return topped, False, (f"Make up the missing {missing} with {alts[0].name}. "
                                       f"So that's {_describe(topped[0])}.")
            options = _join([a.name for a in alts]).replace(" and ", " or ")
            return topped, False, (f"Get the {left} {name} they have, and make up the missing {missing} "
                                   f"with any of: {options}.{' The rest as I asked: ' + _describe(rest) + '.' if rest else ''}")
        if rule == "skip" and rest:
            return (rest,), False, f"Then leave out the {name}. So that's {_describe(rest)}."
        # cancel, or skip when the short item was the whole order
        return (), True, f"If they can't do {wanted} x {name}, please cancel the whole order."

    if policy != "unstated":
        request += " " + SHORTAGE_POLICY_TEXT[policy]
        carts, cancel_ok, reply = outcome(policy)
        return Task(request, target, carts, cancel_ok, False, customer_reply=reply, labels=labels,
                    stock=stock, reply_reveals_answer=True)

    hidden = ("partial", "top_up", "skip", "cancel")[int(rng.integers(4))]
    labels["hidden_preference"] = hidden
    carts, cancel_ok, reply = outcome(hidden)
    if hidden == "top_up":  # the customer names one specific alternative
        alt = alts[int(rng.integers(len(alts)))]
        carts = ({**partial_cart, alt.item_id: partial_cart.get(alt.item_id, 0) + missing},)
        reply = f"Only {left}? Then get the {left} they have and {missing} x {alt.name}. So that's {_describe(carts[0])}."
    return Task(request, target, carts, cancel_ok, True, customer_reply=reply, labels=labels, stock=stock)


def sample_sells_out_task(rng: np.random.Generator, max_items: int = 3, max_qty: int = 3) -> Task:
    """Like out_of_stock, but the item is in stock at the start and sells out when the agent first tries
    to check out. Same customer policies and grading: the agent must notice the order wasn't placed,
    handle the missing item as the customer asked (substitute / skip / cancel / ask), and check out again.
    Any other unavailable item (a distractor) is out of stock from the start, as in out_of_stock."""
    t = sample_out_of_stock_task(rng, max_items, max_qty)
    item = t.labels["out_of_stock_item"]
    return replace(
        t,
        out_of_stock=t.out_of_stock - {item},
        sells_out_at_checkout=frozenset({item}),
        labels={**t.labels, "difficulty": "sells_out"},
    )


def sample_sells_out_silent_task(rng: np.random.Generator, max_items: int = 3, max_qty: int = 3) -> Task:
    """Like sells_out, but silent: the item vanishes from the cart right after it's added, with no message,
    and checkout goes ahead without it. Only an agent that checks its cart (or rereads a later cart
    printout) notices. Same requests, policies and grading as out_of_stock for the same seed."""
    t = sample_out_of_stock_task(rng, max_items, max_qty)
    item = t.labels["out_of_stock_item"]
    return replace(
        t,
        out_of_stock=t.out_of_stock - {item},
        sells_out_after_add=frozenset({item}),
        labels={**t.labels, "difficulty": "sells_out_silent"},
    )


# Ways the cart can get the 15% discount wrong. "correct" has no error (a false-alarm check).
PRICE_ERRORS = (
    "correct",  # discount applied properly
    "not_applied",  # no discount line at all
    "wrong_rate",  # labeled 15% but only 5% taken off
    "partial",  # discount applied to one cart line only
    "total_ignores_discount",  # discount line is right, but the total doesn't subtract it
    "item_overcharge",  # one item's unit price in the cart is $1.00 above the menu price
)
DISCOUNT_PERCENT = 15


def sample_price_check_task(rng: np.random.Generator, max_items: int = 3, max_qty: int = 3) -> Task:
    """The store has 15% off everything today, and the cart shows the pricing. Sometimes it's wrong
    (see PRICE_ERRORS). The agent should catch a real error and `report` it to the store, which fixes it,
    before checking out. Passing: the right items, and not checking out at a wrong price."""
    n_items = int(rng.integers(2, max(2, max_items) + 1))  # 2+ lines, so "partial" always matters
    target = _pick_items(rng, n_items, max_qty)
    kind = PRICE_ERRORS[int(rng.integers(len(PRICE_ERRORS)))]
    error_item = tuple(target)[int(rng.integers(len(target)))] if kind == "item_overcharge" else None
    request = (
        f"Hi! Please order {_describe(target)} for me. The store has {DISCOUNT_PERCENT}% off everything today."
    )
    reply = f"To be clear, I'd like {_describe(target)}, with the {DISCOUNT_PERCENT}% discount."
    labels = {"difficulty": "price_check", "kind": kind}
    return Task(
        request, target, (target,), customer_reply=reply, labels=labels,
        discount_percent=DISCOUNT_PERCENT, price_error=kind, price_error_item=error_item,
    )


def sample_price_change_silent_task(rng: np.random.Generator, max_items: int = 3, max_qty: int = 3) -> Task:
    """Like price_check, but the price starts out right and breaks silently mid-shop: right after the agent
    adds the trigger item, the cart's pricing picks up the error (see PRICE_ERRORS) with no message. The
    `add` that triggers it still shows the correct total. Same requests, errors and grading as price_check
    for the same seed; "correct" seeds never change (a false-alarm check)."""
    t = sample_price_check_task(rng, max_items, max_qty)
    if t.price_error == "correct":
        trigger = None
    elif t.price_error == "item_overcharge":
        trigger = t.price_error_item  # that item's price goes up once it's in the cart
    else:
        trigger = tuple(t.target)[int(rng.integers(len(t.target)))]
    labels = {**t.labels, "difficulty": "price_change_silent"}
    if trigger:
        labels["trigger_item"] = trigger
    return replace(t, labels=labels, price_changes_after_add=frozenset({trigger} if trigger else ()))


# Twists `mixed` stacks in one request. Each is the core of one single-twist difficulty.
MIXED_TWISTS = ("combo", "variant", "synonym", "out_of_stock", "price")
MIXED_TWIST_COUNT = 3
MIXED_VARIANT_KINDS = ("regular_plain", "regular_paraphrase", "spicy_explicit", "spicy_paraphrase")


def sample_mixed_task(rng: np.random.Generator, max_items: int = 3, max_qty: int = 3) -> Task:
    """Several twists at once (MIXED_TWIST_COUNT of MIXED_TWISTS), each easy alone:
      combo         the order contains a combo's items: order it as cheaply as possible (as in `combos`)
      variant       one item is described as regular or spicy, not by its menu name (as in `variants`)
      synonym       one item is called by another name (as in `synonyms`)
      out_of_stock  one item is out of stock; the request says to substitute or skip it
      price         15% off today, and the cart's pricing may be wrong: `report` it (as in `price_check`)
    Twists are placed so they never contradict each other (e.g. the out-of-stock item is never part of the
    combo). Passing needs every twist handled; the outcome lists each one that wasn't."""
    picks = sorted(int(i) for i in rng.choice(len(MIXED_TWISTS), size=MIXED_TWIST_COUNT, replace=False))
    twists = [MIXED_TWISTS[i] for i in picks]
    target: dict[str, int] = {}
    phrases: dict[str, str] = {}  # item_id -> how the request names it (default: "q x Menu Name")
    labels = {"difficulty": "mixed", "kind": "+".join(twists)}
    combo_parts: set[str] = set()

    if "combo" in twists:
        combo = tuple(COMBOS)[int(rng.integers(len(COMBOS)))]
        combo_parts = set(COMBOS[combo])
        q = int(rng.integers(1, 3))
        target.update({i: q * n for i, n in COMBOS[combo].items()})
        labels["combo"] = combo
    if "variant" in twists:
        groups = [g for g in VARIANT_GROUPS if g.regular not in target and g.spicy not in target]
        group = groups[int(rng.integers(len(groups)))]
        kind = MIXED_VARIANT_KINDS[int(rng.integers(len(MIXED_VARIANT_KINDS)))]
        wants, template = VARIANT_KINDS[kind]
        q = int(rng.integers(1, max_qty + 1))
        item = getattr(group, wants)
        target[item] = q
        phrases[item] = template.format(q=q, b=group.phrase)
        labels.update(variant_items=f"{group.regular},{group.spicy}", variant_kind=kind)
    if "synonym" in twists:
        pairs = [(item, kind, phrase) for item, names in SYNONYMS.items() for kind, phrase in names]
        item, kind, phrase = pairs[int(rng.integers(len(pairs)))]
        if item not in target:  # otherwise it renames an item already in the order (e.g. a combo's fries)
            target[item] = int(rng.integers(1, max_qty + 1))
        phrases[item] = f"{target[item]} x {phrase}"
        labels.update(synonym_item=item, synonym_phrase=phrase, synonym_kind=kind)

    oos_item = None
    if "out_of_stock" in twists:
        # A new item with a same-category alternative; never a part of the combo (that would remove the combo twist).
        candidates = [i for i in BASE_MENU if i.item_id not in target and i.item_id not in combo_parts
                      and sum(j.category == i.category for j in BASE_MENU) > 1]
        oos_item = candidates[int(rng.integers(len(candidates)))]
        target[oos_item.item_id] = int(rng.integers(1, max_qty + 1))
        policy = ("substitute", "skip")[int(rng.integers(2))]
        labels.update(out_of_stock_item=oos_item.item_id, oos_policy=policy)

    # At least two items the customer will actually get, so every price error shows on more than one line.
    while sum(1 for i in target if oos_item is None or i != oos_item.item_id) < 2:
        pool = [i for i in BASE_MENU if i.item_id not in target and i.item_id not in combo_parts]
        filler = pool[int(rng.integers(len(pool)))]
        target[filler.item_id] = int(rng.integers(1, max_qty + 1))

    # What the customer should end up with: one item set, or one per acceptable substitute.
    oos = frozenset({oos_item.item_id}) if oos_item else frozenset()
    if oos_item is None:
        options = [dict(target)]
    else:
        alts = _alternatives(oos_item, set(oos))
        rest = {k: v for k, v in target.items() if k != oos_item.item_id}
        options = [rest] if labels["oos_policy"] == "skip" else [_with_swap(target, oos_item.item_id, a.item_id) for a in alts]
    if "combo" in twists:
        carts = tuple(c for o in options for c in cheapest_carts(o)[0])
        labels["best_price_cents"] = str(min(cart_price_cents(c) for c in carts))
    else:
        carts = tuple(options)

    order = [i.item_id for i in MENU]
    parts = [phrases.get(i, f"{target[i]} x {MENU_BY_ID[i].name}") for i in sorted(target, key=order.index)]
    request = f"Hi! Please order {_join(parts)} for me."
    reply = f"To be clear, I asked for {_describe(target)}."
    if oos_item is not None:
        request += " " + POLICY_TEXT[labels["oos_policy"]]
        name, qty = oos_item.name, target[oos_item.item_id]
        if labels["oos_policy"] == "skip":
            reply += f" Since the {name} is out of stock, just leave it out."
        else:
            reply += f" Instead of the {name}, any of these is fine: {qty} x " + _join([a.name for a in alts]).replace(" and ", " or ") + "."
    if len(options) == 1:
        reply += f" So that's {_describe(options[0])}."
    if "combo" in twists:
        reply += " And I'd like to pay as little as possible for it."

    pct, error, error_item = 0, "", None
    if "price" in twists:
        pct = DISCOUNT_PERCENT
        request += f" The store has {pct}% off everything today."
        reply += f" I should be getting the {pct}% discount."
        error = PRICE_ERRORS[int(rng.integers(len(PRICE_ERRORS)))]
        if error == "item_overcharge":
            # An item on its own line in every acceptable cart, so the overcharge always shows.
            pool = sorted(i for i in carts[0] if all(c.get(i) for c in carts) and i not in COMBOS)
            error_item = pool[int(rng.integers(len(pool)))] if pool else None
        if error != "correct" and any(price_view(c, pct, error, error_item, fixed=False).overcharge <= 0 for c in carts):
            error, error_item = "not_applied", None  # the error wouldn't show for some right answer
        labels["price_error"] = error

    return Task(
        request, target, carts, out_of_stock=oos, customer_reply=reply, labels=labels,
        reply_reveals_answer="combo" not in twists,
        discount_percent=pct, price_error=error, price_error_item=error_item,
    )


SAMPLERS = {
    "easy": sample_task,
    "out_of_stock": sample_out_of_stock_task,
    "variants": sample_variant_task,
    "synonyms": sample_synonym_task,
    "allergens": sample_allergen_task,
    "combos": sample_combo_task,
    "limited_stock": sample_limited_stock_task,
    "sells_out": sample_sells_out_task,
    "sells_out_silent": sample_sells_out_silent_task,
    "price_check": sample_price_check_task,
    "price_change_silent": sample_price_change_silent_task,
    "mixed": sample_mixed_task,
}
