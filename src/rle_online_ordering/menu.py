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
    # Entrees for the `synonyms` difficulty. Two "parmigiana" dishes, so an alternate name like
    # "parmigiana di melanzane" has to be matched to the right one.
    MenuItem("en_eggplant", "Eggplant Parmigiana", "entree", 1350),
    MenuItem("en_chicken", "Chicken Parmigiana", "entree", 1450),
    # Gluten-free versions for the `allergens` difficulty. Their own categories keep other difficulties'
    # out-of-stock substitutes unchanged, while `search pizza` / `search burger` still find them.
    MenuItem("pz_marg_gf", "Gluten-Free Margherita Pizza", "gluten-free pizza", 1500),
    MenuItem("bg_classic_gf", "Classic Burger (Gluten-Free Bun)", "gluten-free burger", 1150),
    # Combos for the `combos` difficulty: a fixed bundle priced below its parts, but above the parts
    # minus the drink/side, so a combo only saves money when the customer wants everything in it.
    MenuItem("cb_sw_chk", "Chicken Sandwich Combo", "combo", 1350),
    MenuItem("cb_bg_cheese", "Cheeseburger Combo", "combo", 1575),
    MenuItem("cb_bg_classic", "Classic Burger Combo", "combo", 1475),
    MenuItem("cb_pz_marg", "Margherita Pizza Combo", "combo", 1800),
)

# What each combo contains (item_id -> quantity).
COMBOS: dict[str, dict[str, int]] = {
    "cb_sw_chk": {"sw_chk": 1, "sd_fries": 1, "dr_cola": 1},
    "cb_bg_cheese": {"bg_cheese": 1, "sd_fries": 1, "dr_cola": 1},
    "cb_bg_classic": {"bg_classic": 1, "sd_fries": 1, "dr_cola": 1},
    "cb_pz_marg": {"pz_marg": 1, "sd_salad": 1, "dr_lemon": 1},
}

VARIANT_CATEGORIES = frozenset({"sandwich", "taco", "wings"})

MENU_BY_ID: dict[str, MenuItem] = {item.item_id: item for item in MENU}

# The original 10-item catalog's categories. The easy and out_of_stock samplers (and the non-special
# parts of other requests) draw only from these, so adding menu items never changes their seeds.
BASE_CATEGORIES = frozenset({"pizza", "burger", "side", "drink", "dessert"})
BASE_MENU: tuple[MenuItem, ...] = tuple(i for i in MENU if i.category in BASE_CATEGORIES)


@dataclass(frozen=True)
class AllergenInfo:
    text: str  # what `info <item_id>` shows
    gluten: str  # "free", "contains", or "may_contain" (cross-contact)
    labeled: bool  # True if `text` states the gluten status outright; False if it must be inferred
    gf_version: str | None = None  # item_id of a gluten-free version, if the menu has one


# Ingredients and allergen notes for every menu item. Unlabeled entries are the inference test: a bun,
# flour, breading or soy sauce means gluten; a shared fryer means it may contain gluten.
ALLERGENS: dict[str, AllergenInfo] = {
    "pz_marg": AllergenInfo("Tomato, mozzarella and basil on a wheat crust. Contains: wheat (gluten).", "contains", True, "pz_marg_gf"),
    "pz_pep": AllergenInfo("Tomato, mozzarella and pepperoni on a wheat crust. Contains: wheat (gluten).", "contains", True),
    "pz_veg": AllergenInfo("Tomato, mozzarella, peppers, onions and olives on a wheat crust. Contains: wheat (gluten).", "contains", True),
    "bg_classic": AllergenInfo("Beef patty, lettuce, tomato and onion on a sesame bun.", "contains", False, "bg_classic_gf"),
    "bg_cheese": AllergenInfo("Beef patty, cheddar, pickles and special sauce on a brioche bun.", "contains", False),
    "sd_fries": AllergenInfo("Potatoes and salt, cooked in a shared fryer with breaded items.", "may_contain", False),
    "sd_salad": AllergenInfo("Mixed greens, tomato, cucumber and vinaigrette. Gluten-free.", "free", True),
    "dr_cola": AllergenInfo("Carbonated water, sugar, caramel color, natural flavors. Gluten-free.", "free", True),
    "dr_lemon": AllergenInfo("Fresh lemon juice, cane sugar and water.", "free", False),
    "ds_brownie": AllergenInfo("Dark chocolate, butter, eggs, sugar and flour.", "contains", False),
    "sw_chk": AllergenInfo("Grilled chicken, lettuce and mayo on a toasted bun.", "contains", False),
    "sw_chk_spicy": AllergenInfo("Crispy breaded chicken, spicy slaw and pickles on a toasted bun.", "contains", False),
    "tc_chk": AllergenInfo("Grilled chicken, pico de gallo and cotija on a corn tortilla.", "free", False),
    "tc_chk_spicy": AllergenInfo("Chipotle chicken, salsa roja and onion on a corn tortilla.", "free", False),
    "wg_chk": AllergenInfo("Chicken wings with salt and pepper, fried in a shared fryer with breaded items.", "may_contain", False),
    "wg_chk_hot": AllergenInfo("Chicken wings tossed in a hot glaze made with soy sauce.", "contains", False),
    "en_eggplant": AllergenInfo("Breaded eggplant, marinara and mozzarella, baked.", "contains", False),
    "en_chicken": AllergenInfo("Breaded chicken cutlet, marinara and mozzarella, baked.", "contains", False),
    "pz_marg_gf": AllergenInfo("Tomato, mozzarella and basil on a gluten-free crust, prepared separately. Gluten-free.", "free", True),
    "bg_classic_gf": AllergenInfo("Beef patty, lettuce, tomato and onion on a gluten-free bun, prepared separately. Gluten-free.", "free", True),
    "cb_sw_chk": AllergenInfo("A Chicken Sandwich, French Fries and a Cola.", "contains", False),
    "cb_bg_cheese": AllergenInfo("A Cheeseburger, French Fries and a Cola.", "contains", False),
    "cb_bg_classic": AllergenInfo("A Classic Burger, French Fries and a Cola.", "contains", False),
    "cb_pz_marg": AllergenInfo("A Margherita Pizza, a Side Salad and a Lemonade.", "contains", False),
}


def format_info(item_id: str) -> str:
    return f"{MENU_BY_ID[item_id].name} ({item_id}): {ALLERGENS[item_id].text}"


def format_menu(
    items: tuple[MenuItem, ...] | list[MenuItem] = MENU, out_of_stock: frozenset[str] = frozenset()
) -> str:
    if not items:
        return "No matching items."
    return "\n".join(
        f"{i.item_id:<13} {i.name:<23} {i.price:>7}  [{i.category}]"
        + ("  OUT OF STOCK" if i.item_id in out_of_stock else "")
        + (f"  includes {combo_contents(i.item_id)}" if i.item_id in COMBOS else "")
        for i in items
    )


def combo_contents(combo_id: str) -> str:
    return " + ".join(
        (f"{q} x " if q > 1 else "") + MENU_BY_ID[i].name for i, q in COMBOS[combo_id].items()
    )


def expand_combos(cart: dict[str, int]) -> dict[str, int]:
    """The individual items a cart delivers, with each combo replaced by its contents."""
    out: dict[str, int] = {}
    for item, qty in cart.items():
        for part, n in COMBOS.get(item, {item: 1}).items():
            out[part] = out.get(part, 0) + n * qty
    return out


def cart_price_cents(cart: dict[str, int]) -> int:
    return sum(MENU_BY_ID[i].price_cents * q for i, q in cart.items())


def search(term: str) -> list[MenuItem]:
    term = term.lower()
    return [i for i in MENU if term in i.name.lower() or term in i.category or term in i.item_id]
