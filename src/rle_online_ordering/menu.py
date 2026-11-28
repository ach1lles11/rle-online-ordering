"""Static store catalog used by the environment."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MenuItem:
    item_id: str
    name: str
    category: str
    price_cents: int

    @property
    def price(self) -> str:
        return f"${self.price_cents / 100:.2f}"


MENU: tuple[MenuItem, ...] = (
    MenuItem("pz_marg", "Margherita Pizza", "pizza", 1200),
    MenuItem("pz_pep", "Pepperoni Pizza", "pizza", 1400),
    MenuItem("pz_veg", "Veggie Pizza", "pizza", 1300),
    MenuItem("bg_classic", "Classic Burger", "burger", 1000),
    MenuItem("bg_cheese", "Cheeseburger", "burger", 1100),
    MenuItem("sd_fries", "French Fries", "side", 400),
    MenuItem("sd_salad", "Side Salad", "side", 500),
    MenuItem("dr_cola", "Cola", "drink", 250),
    MenuItem("dr_lemon", "Lemonade", "drink", 300),
    MenuItem("ds_brownie", "Chocolate Brownie", "dessert", 450),
    # Items with a regular and a spicy version (the `variants` difficulty). They use their own
    # categories, so the easy / out_of_stock samplers never pick them and their seeds stay stable.
    MenuItem("sw_chk", "Chicken Sandwich", "sandwich", 900),
    MenuItem("sw_chk_spicy", "Spicy Chicken Sandwich", "sandwich", 950),
    MenuItem("tc_chk", "Chicken Taco", "taco", 350),
    MenuItem("tc_chk_spicy", "Spicy Chicken Taco", "taco", 375),
    MenuItem("wg_chk", "Chicken Wings", "wings", 800),
    MenuItem("wg_chk_hot", "Hot Chicken Wings", "wings", 850),
)

VARIANT_CATEGORIES = frozenset({"sandwich", "taco", "wings"})

MENU_BY_ID: dict[str, MenuItem] = {item.item_id: item for item in MENU}

# The original catalog, used to sample the non-variant parts of every request.
BASE_MENU: tuple[MenuItem, ...] = tuple(i for i in MENU if i.category not in VARIANT_CATEGORIES)


def format_menu(
    items: tuple[MenuItem, ...] | list[MenuItem] = MENU, out_of_stock: frozenset[str] = frozenset()
) -> str:
    if not items:
        return "No matching items."
    return "\n".join(
        f"{i.item_id:<11} {i.name:<20} {i.price:>7}  [{i.category}]"
        + ("  OUT OF STOCK" if i.item_id in out_of_stock else "")
        for i in items
    )


def search(term: str) -> list[MenuItem]:
    term = term.lower()
    return [i for i in MENU if term in i.name.lower() or term in i.category or term in i.item_id]
