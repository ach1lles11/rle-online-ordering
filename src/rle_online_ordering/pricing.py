"""Cart pricing for the price_check difficulty: the correct discounted total, and the buggy one the
store shows until the agent reports the error."""

from __future__ import annotations

from dataclasses import dataclass

from .menu import MENU_BY_ID

ITEM_OVERCHARGE_CENTS = 100

# What the store says when a real error is reported, by kind.
FIX_EXPLANATIONS = {
    "not_applied": "the {pct}% discount wasn't applied",
    "wrong_rate": "the discount was taken at 5% instead of {pct}%",
    "partial": "the discount was only applied to one item",
    "total_ignores_discount": "the total didn't subtract the discount",
    "item_overcharge": "the {item} was priced at {wrong} instead of {right}",
}

# A `report` counts as being about the price if it mentions any of these.
PRICE_KEYWORDS = ("price", "discount", "total", "charg", "promo", "coupon", "cost", "%", "$", "percent")


@dataclass(frozen=True)
class PriceView:
    lines: tuple[tuple[str, int, int], ...]  # (item_id, qty, unit price in cents) as shown
    subtotal: int
    discount: int | None  # None: no discount line shown
    total: int
    correct_total: int

    @property
    def overcharge(self) -> int:
        return self.total - self.correct_total


def _percent_of(cents: int, pct: int) -> int:
    return (cents * pct + 50) // 100  # round half up to the cent


def price_view(cart: dict[str, int], pct: int, error: str, error_item: str | None, fixed: bool) -> PriceView:
    """How the store prices `cart` with a `pct`% discount, including `error` unless it's been `fixed`."""
    items = sorted(cart.items())
    right_sub = sum(MENU_BY_ID[i].price_cents * q for i, q in items)
    correct_total = right_sub - _percent_of(right_sub, pct)
    bug = "correct" if fixed else error

    unit = {i: MENU_BY_ID[i].price_cents + (ITEM_OVERCHARGE_CENTS if bug == "item_overcharge" and i == error_item else 0)
            for i, _ in items}
    lines = tuple((i, q, unit[i]) for i, q in items)
    subtotal = sum(u * q for _, q, u in lines)
    if bug == "not_applied":
        return PriceView(lines, subtotal, None, subtotal, correct_total)
    if bug == "wrong_rate":
        discount = _percent_of(subtotal, 5)
    elif bug == "partial":
        first = lines[0] if lines else None
        discount = _percent_of(first[1] * first[2], pct) if first else 0
    else:
        discount = _percent_of(subtotal, pct)
    total = subtotal if bug == "total_ignores_discount" else subtotal - discount
    return PriceView(lines, subtotal, discount, total, correct_total)


def usd(cents: int) -> str:
    return f"${cents / 100:.2f}"


def format_priced_cart(view: PriceView, pct: int) -> str:
    if not view.lines:
        return "Cart: (empty)"
    rows = [f"  {q} x {MENU_BY_ID[i].name} ({i}) @ {usd(u)} = {usd(u * q)}" for i, q, u in view.lines]
    rows.append(f"  Subtotal: {usd(view.subtotal)}")
    if view.discount is not None:
        rows.append(f"  Discount ({pct}%): -{usd(view.discount)}")
    rows.append(f"  Total: {usd(view.total)}")
    return "Cart:\n" + "\n".join(rows)


def fix_explanation(error: str, error_item: str | None, pct: int) -> str:
    if error == "item_overcharge" and error_item:
        right = MENU_BY_ID[error_item].price_cents
        return FIX_EXPLANATIONS[error].format(
            pct=pct, item=MENU_BY_ID[error_item].name, wrong=usd(right + ITEM_OVERCHARGE_CENTS), right=usd(right))
    return FIX_EXPLANATIONS[error].format(pct=pct)
