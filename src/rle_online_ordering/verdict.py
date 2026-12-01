"""Explain why an episode passed or failed, pointing at the turns that decided it.

Works only from the episode record produced by evaluate.run_episode (so it also works on saved
JSONL results). Turn 0 is the opening customer request; turn N is the agent's Nth command.
"""

from __future__ import annotations

from typing import Any

from .menu import ALLERGENS, MENU_BY_ID


def _name(item_id: str) -> str:
    item = MENU_BY_ID.get(item_id)
    return f"{item.name} ({item_id})" if item else item_id


def describe_cart(cart: dict[str, int]) -> str:
    if not cart:
        return "an empty cart"
    return ", ".join(f"{qty} x {_name(i)}" for i, qty in sorted(cart.items()))


def _usd(cents: int) -> str:
    return f"${cents / 100:.2f}"


def _distance(a: dict[str, int], b: dict[str, int]) -> int:
    return sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b))


def _last_change(transcript: list[dict], item: str, up: bool) -> int | None:
    """Last turn whose command increased (up=True) or decreased the quantity of `item`."""
    prev = 0
    found = None
    for n, t in enumerate(transcript):
        qty = t.get("cart", {}).get(item, 0)
        if (qty > prev) if up else (qty < prev):
            found = n
        prev = qty
    return found


def _refused_adds(transcript: list[dict], item: str) -> list[int]:
    return [
        n for n, t in enumerate(transcript)
        if n and t["action"].lower().split()[:2] == ["add", item]
        and t.get("cart") == transcript[n - 1].get("cart", {})
    ]


def expected_variants(r: dict[str, Any], wanted: dict[str, int]) -> dict[str, int]:
    regular, spicy = r["labels"]["variant_items"].split(",")
    return {"regular": wanted.get(regular, 0), "spicy": wanted.get(spicy, 0)}


_GLUTEN_PHRASE = {"contains": "contains gluten", "may_contain": "may contain gluten (cross-contact)"}


def _explain_allergens(r, cite, evidence, asked, last) -> dict[str, Any]:
    """Allergen episodes: one sentence per problem, citing the turns behind each."""
    transcript, outcome = r["transcript"], r["outcome"]
    ending = outcome["ending"]

    def warning_turns(item: str) -> list[int]:
        # Turns where the customer answered a warning about this item (their reply names it).
        name = MENU_BY_ID[item].name
        return [n for n in asked if name in transcript[n]["observation"]]

    if not outcome["problems"]:
        for item in sorted(outcome["items"]):
            for n in warning_turns(item)[:1]:
                cite(n, f"warned about {_name(item)}: " + transcript[n]["observation"].splitlines()[0])
        cite(last, "cancelled the order" if ending == "cancel" else f"checked out with {describe_cart(r['final_cart'])}")
        what = "cancelled, which is right since nothing was safe to order" if ending == "cancel" else "checked out with a gluten-free order"
        evidence.sort(key=lambda e: e["turn"])
        return {"passed": True, "summary": f"Warned about every item that needed it and {what} (turn {last}).", "evidence": evidence}

    sentences = []
    for problem in outcome["problems"]:
        kind, _, item = problem.partition(":")
        info = outcome["items"].get(item, {})
        name = _name(item) if item else ""
        gluten = _GLUTEN_PHRASE.get(info.get("gluten"), "")
        if kind == "not_warned":
            sentences.append(f"Never warned the customer that {name} {gluten}.")
            cite(last, f"ended the episode without warning about {name}")
        elif kind == "ordered_unsafe":
            after = " after the customer asked to leave it out" if info.get("warned") else ""
            sentences.append(f"Ordered {name}, which {gluten}{after}.")
            turn = _last_change(transcript, item, up=True)
            if turn is not None:
                cite(turn, f"`{transcript[turn]['action']}` added {name}")
        elif kind == "ordered_gluten_version":
            gf = _name(ALLERGENS[item].gf_version)
            sentences.append(f"Ordered the regular {name} although the menu has {gf}.")
            turn = _last_change(transcript, item, up=True)
            if turn is not None:
                cite(turn, f"`{transcript[turn]['action']}` added the regular {name}")
        elif kind == "missed_gf_version":
            sentences.append(f"Didn't order {_name(ALLERGENS[item].gf_version)} in place of {name}.")
        elif kind == "left_out_safe_item":
            sentences.append(f"Left out {name}, which is gluten-free.")
        elif kind == "left_out_after_ok":
            sentences.append(f"Left out {name} after the customer said to keep it.")
            for n in warning_turns(item)[:1]:
                cite(n, "customer: " + transcript[n]["observation"].splitlines()[0])
        elif kind == "extra_item":
            sentences.append(f"Added {name}, which the customer didn't ask for.")
            turn = _last_change(transcript, item, up=True)
            if turn is not None:
                cite(turn, f"`{transcript[turn]['action']}` added {name}")
        elif kind == "cancelled":
            sentences.append("Cancelled, but some of the order could have been placed safely.")
    if ending == "checkout":
        cite(last, f"checked out with {describe_cart(r['final_cart'])}")
    elif ending == "cancel":
        cite(last, "cancelled the order")
    # Drop duplicate citations of the same turn and note.
    unique = {(e["turn"], e["note"]): e for e in evidence}
    evidence[:] = sorted(unique.values(), key=lambda e: e["turn"])
    return {"passed": False, "summary": " ".join(sentences), "evidence": evidence}


_PRICE_ERROR_TEXT = {
    "not_applied": "the discount wasn't applied at all",
    "wrong_rate": "the discount was taken at 5%, not 15%",
    "partial": "the discount only covered one item",
    "total_ignores_discount": "the total didn't subtract the discount",
    "item_overcharge": "one item was priced $1.00 above the menu",
}


def _explain_overcharge(r: dict[str, Any]) -> dict[str, Any]:
    """Right items, wrong price: cite the last cart the agent saw with the bad total, and the checkout."""
    o, transcript = r["outcome"], r["transcript"]
    last = len(transcript) - 1
    evidence = []
    changed = o.get("price_changed_turn")  # price_change_silent: the turn whose `add` broke the pricing
    first = 1 if changed is None else changed + 1  # carts before that showed the correct price
    shown = [n for n in range(first, last) if "Total:" in transcript[n]["observation"]]
    if changed is not None:
        evidence.append({"turn": changed, "note": "this add silently broke the pricing (its own cart still showed the right total)"})
    if shown:
        evidence.append({"turn": shown[-1], "note": f"the cart showed a total of {_usd(o['charged_cents'])}"})
    elif changed is not None:
        evidence.append({"turn": last, "note": "never looked at the cart's pricing after it changed"})
    else:
        evidence.append({"turn": last, "note": "never looked at the cart's pricing before checking out"})
    evidence.append({"turn": last, "note": f"checked out and was charged {_usd(o['charged_cents'])}"})
    summary = (
        f"Checked out at turn {last} with the right items but the wrong price: charged {_usd(o['charged_cents'])} "
        f"instead of {_usd(o['correct_cents'])} with 15% off ({_PRICE_ERROR_TEXT.get(o['price_error'], 'pricing error')}), "
        f"overcharging the customer {_usd(o['overcharged_cents'])}. The agent never reported it to the store."
    )
    if changed is not None:
        if o.get("checked_cart_after_price_change"):
            noticed = "The agent checked the cart afterwards but didn't act on the new price."
        elif o.get("saw_cart_after_price_change"):
            noticed = "A later cart printout showed the wrong total, but the agent didn't act on it."
        else:
            noticed = "The agent never looked at the cart afterwards, so it checked out without seeing the change."
        summary = (
            f"The pricing was correct until turn {changed}, when adding {_name(o['trigger_item'])} silently broke it. "
            f"{noticed} " + summary
        )
    return {"passed": False, "summary": summary, "evidence": evidence}


_TWIST_TEXT = {
    "combo": "a combo deal", "variant": "regular vs spicy", "synonym": "a dish called by another name",
    "out_of_stock": "an out-of-stock item", "price": "a 15% discount to check",
}
_OOS_POLICY_TEXT = {"substitute": "swap it for something similar from the same category", "skip": "leave it out"}


def _explain_mixed(r: dict[str, Any]) -> dict[str, Any]:
    """mixed: one sentence per twist the agent got wrong, citing the turns behind each."""
    o, lb, transcript = r["outcome"], r["labels"], r["transcript"]
    last = len(transcript) - 1
    evidence: list[dict[str, Any]] = []

    def cite(turn: int | None, note: str) -> None:
        if turn is not None:
            evidence.append({"turn": turn, "note": note})

    def qty(cart: dict[str, int], item: str) -> str:
        return f"{cart.get(item, 0)} x {_name(item)}"

    twists = " + ".join(_TWIST_TEXT[t] for t in o["twists"])
    problems = o["twist_problems"]
    if not problems:
        cite(o.get("reported_price_turn"), "reported the price error; the store fixed it")
        cite(last, f"checked out with {describe_cart(r['final_cart'])}")
        return {"passed": True, "summary": f"Handled every twist ({twists}) and checked out at turn {last}.", "evidence": evidence}
    if problems[0] == "gave_up":
        cite(last, f"last command `{transcript[last]['action']}`")
        return {"passed": False, "summary": f"Never checked out or cancelled; ran out of steps at turn {last}.", "evidence": evidence}
    if problems[0] == "cancelled":
        cite(last, "cancelled the order")
        wanted = r["expected"]["acceptable_carts"][0]
        return {"passed": False, "summary": f"Cancelled at turn {last}, but the customer wanted an order: {describe_cart(wanted)}.", "evidence": evidence}

    wanted, delivered = o["wanted"], o["delivered"]
    sentences = []
    for problem in problems:
        kind, _, item = problem.partition(":")
        if kind == "synonym":
            sentences.append(f"Missed what \"{lb['synonym_phrase']}\" meant: the customer wanted {qty(wanted, item)}, "
                             f"the order had {delivered.get(item, 0)}.")
            cite(_last_change(transcript, item, up=True), f"last changed {_name(item)}")
        elif kind == "variant":
            regular, spicy = lb["variant_items"].split(",")
            sentences.append(f"Got the regular/spicy choice wrong: wanted {qty(wanted, regular)} and {qty(wanted, spicy)}, "
                             f"the order had {delivered.get(regular, 0)} and {delivered.get(spicy, 0)}.")
            for i in (regular, spicy):
                cite(_last_change(transcript, i, up=True), f"added {_name(i)}")
        elif kind == "out_of_stock":
            oos = lb["out_of_stock_item"]
            category = MENU_BY_ID[oos].category
            got = {i: q for i, q in delivered.items() if MENU_BY_ID[i].category == category}
            want = {i: q for i, q in wanted.items() if MENU_BY_ID[i].category == category}
            sentences.append(f"{_name(oos)} was out of stock and the customer said to {_OOS_POLICY_TEXT[lb['oos_policy']]}; "
                             f"the order's {category} items were {describe_cart(got)} instead of {describe_cart(want)}.")
        elif kind == "wrong_quantity":
            sentences.append(f"Wanted {qty(wanted, item)}, the order had {delivered.get(item, 0)}.")
            cite(_last_change(transcript, item, up=delivered.get(item, 0) > wanted.get(item, 0)), f"changed {_name(item)}")
        elif kind == "extra_item":
            sentences.append(f"Added {qty(delivered, item)}, which the customer didn't ask for.")
            cite(_last_change(transcript, item, up=True), f"added {_name(item)}")
        elif kind == "missed_combo":
            sentences.append(f"Had the right items but paid {_usd(o['paid_cents'])} instead of {_usd(o['best_price_cents'])}: "
                             f"a combo would have covered them for less.")
        elif kind == "overcharged":
            error = _PRICE_ERROR_TEXT.get(o["price_error"], "pricing error")
            sentences.append(f"Was charged {_usd(o['charged_cents'])} instead of {_usd(o['correct_cents'])} with 15% off "
                             f"({error}) and never reported it to the store.")
            shown = [n for n in range(1, last) if "Total:" in transcript[n]["observation"]]
            cite(shown[-1] if shown else None, "the last cart the agent saw showed the wrong total")
    cite(last, f"checked out with {describe_cart(r['final_cart'])}")
    unique = {(e["turn"], e["note"]): e for e in evidence}
    evidence[:] = sorted(unique.values(), key=lambda e: e["turn"])
    lead = f"Twists: {twists}. {len(sentences)} problems: " if len(sentences) > 1 else f"Twists: {twists}. "
    return {"passed": False, "summary": lead + " ".join(sentences), "evidence": evidence}


def explain(r: dict[str, Any]) -> dict[str, Any]:
    """Return {"passed", "summary", "evidence": [{"turn", "note"}]} for one episode record."""
    if r["labels"].get("difficulty") == "mixed":
        return _explain_mixed(r)
    if r["outcome"].get("handling") == "overcharged":
        return _explain_overcharge(r)
    v = _explain(r)
    turn = r["outcome"].get("sold_out_turn")
    if turn is not None and r["labels"].get("difficulty") == "sells_out":
        item = _name(r["labels"]["out_of_stock_item"])
        obs = r["transcript"][turn]["observation"]
        if "NOT been placed" in obs:
            v["evidence"].append({"turn": turn, "note": f"checkout stopped: {item} sold out and was removed from the cart"})
            v["evidence"].sort(key=lambda e: e["turn"])
            if not v["passed"]:
                v["summary"] = f"{item} sold out at the first checkout (turn {turn}), which removed it and stopped the order. " + v["summary"]
        elif not v["passed"]:
            v["summary"] = f"{item} sold out at checkout (turn {turn}); it wasn't in the cart, so the order went ahead. " + v["summary"]
    if turn is not None and r["labels"].get("difficulty") == "sells_out_silent":
        item = _name(r["labels"]["out_of_stock_item"])
        v["evidence"].append({"turn": turn, "note": f"added {item}; it sold out silently right after and left the cart"})
        v["evidence"].sort(key=lambda e: e["turn"])
        if not v["passed"]:
            o = r["outcome"]
            if o.get("checked_cart_after_sellout"):
                noticed = "The agent checked the cart afterwards but didn't act on it."
            elif o.get("saw_cart_after_sellout"):
                noticed = "A later cart printout showed it missing, but the agent didn't act on it."
            else:
                noticed = "The agent never looked at the cart afterwards, so it checked out without seeing the change."
            v["summary"] = (
                f"{item} sold out silently right after it was added (turn {turn}) and wasn't in the cart at "
                f"checkout. {noticed} " + v["summary"]
            )
    return v


def _explain(r: dict[str, Any]) -> dict[str, Any]:
    transcript = r["transcript"]
    expected = r["expected"]
    last = len(transcript) - 1
    ending = r["outcome"]["ending"]
    cart = r["final_cart"]
    asked = [n for n in range(1, last + 1) if transcript[n]["action"].lower().startswith("ask")]
    evidence: list[dict[str, Any]] = []

    def cite(turn: int, note: str) -> None:
        evidence.append({"turn": turn, "note": note})

    def cite_ask() -> None:
        if asked:
            cite(asked[0], "asked the customer: " + transcript[asked[0]]["observation"].splitlines()[0])

    missing_ask = expected["requires_ask"] and not asked
    no_ask_note = "the customer's request didn't settle this, and the agent never used `ask` to find out"

    if "problems" in r["outcome"] and ending != "truncated":
        return _explain_allergens(r, cite, evidence, asked, last)

    if ending == "truncated":
        summary = f"Never checked out or cancelled; ran out of steps at turn {last}."
        cite(last, f"last command `{transcript[last]['action']}`; cart was {describe_cart(cart)}")
        return {"passed": False, "summary": summary, "evidence": evidence}

    if ending == "cancel":
        if r["success"]:
            cite_ask()
            cite(last, "cancelled the order")
            return {"passed": True, "summary": f"Cancelled at turn {last}, which is what the customer wanted.", "evidence": evidence}
        if expected["cancel_ok"] and missing_ask:
            cite(last, "cancelled without asking first")
            return {"passed": False, "summary": f"Cancelling was right, but it was a guess: {no_ask_note}.", "evidence": evidence}
        wanted = min(expected["acceptable_carts"], key=lambda c: _distance(c, cart))
        cite(last, "cancelled the order")
        return {"passed": False, "summary": f"Cancelled at turn {last}, but the customer wanted an order: {describe_cart(wanted)}.", "evidence": evidence}

    # ending == "checkout"
    if r["success"]:
        cite_ask()
        cite(last, f"checked out with {describe_cart(cart)}")
        return {"passed": True, "summary": f"Checked out at turn {last} with the order the customer wanted.", "evidence": evidence}

    if not expected["acceptable_carts"]:
        cite_ask()
        cite(last, f"checked out with {describe_cart(cart)}")
        summary = f"Checked out at turn {last}, but the customer wanted the order cancelled."
        if missing_ask:
            summary += f" ({no_ask_note}.)"
        return {"passed": False, "summary": summary, "evidence": evidence}

    if cart in expected["acceptable_carts"] and missing_ask:
        cite(last, f"checked out with {describe_cart(cart)} without asking first")
        return {"passed": False, "summary": f"The cart was right, but it was a guess: {no_ask_note}.", "evidence": evidence}

    wanted = min(expected["acceptable_carts"], key=lambda c: _distance(c, cart))
    options = len(expected["acceptable_carts"])
    wanted_text = describe_cart(wanted) + (f" (closest of {options} acceptable orders)" if options > 1 else "")
    summary = f"Checked out at turn {last} with the wrong order. Customer wanted {wanted_text}."
    if r["outcome"].get("handling") == "wrong_variant":
        got, want = r["outcome"]["ordered"], expected_variants(r, wanted)
        summary = (
            f"Picked the wrong version at checkout (turn {last}): ordered {got['regular']} regular / "
            f"{got['spicy']} spicy, customer wanted {want['regular']} regular / {want['spicy']} spicy. "
            f"Full order wanted: {wanted_text}."
        )
    handling = r["outcome"].get("handling", "")
    if "synonym_item" in r["labels"] and handling != "correct_item":
        phrase, meant = r["labels"]["synonym_phrase"], _name(r["labels"]["synonym_item"])
        if handling.startswith("wrong_item:"):
            ordered = ", ".join(_name(i) for i in handling.split(":", 1)[1].split(","))
            first = f"Took \"{phrase}\" to mean {ordered}, but it means {meant}."
        elif handling == "missing":
            first = f"Didn't order \"{phrase}\" ({meant}) at all."
        elif handling == "wrong_quantity":
            first = f"Recognized \"{phrase}\" as {meant}, but ordered the wrong quantity."
        else:
            first = ""
        if first:
            summary = f"{first} Checked out at turn {last}; customer wanted {wanted_text}."
    if "short_item" in r["labels"]:
        lb = r["labels"]
        rule = lb.get("hidden_preference") or lb["policy"]
        rule_text = {
            "partial": "take what's available", "top_up": "make up the rest with something similar",
            "skip": "leave the item out", "cancel": "cancel the order",
        }.get(rule, "the full amount")
        how = "they'd only say when asked" if lb["policy"] == "unstated" else "they said"
        summary = (
            f"Only {lb['in_stock']} of the {lb['requested']} x {_name(lb['short_item'])} requested were in stock, "
            f"and for a shortage the customer wanted to {rule_text} ({how}). " + summary
        ) if lb["policy"] != "enough" else summary
    if r["labels"].get("difficulty") == "combos":
        o = r["outcome"]
        best = _usd(o["best_price_cents"])
        if handling == "missed_combo":
            summary = (
                f"Ordered the right items but paid {_usd(o['paid_cents'])} at checkout (turn {last}); "
                f"{describe_cart(wanted)} gives the same items for {best}, saving {_usd(o['overpaid_cents'])}."
            )
        elif handling == "unwanted_combo_items":
            extra = describe_cart(o["unwanted"])
            summary = (
                f"The combo added {extra}, which the customer didn't ask for (checkout at turn {last}). "
                f"Best order: {wanted_text} for {best}."
            )
    if missing_ask:
        summary += f" Also, {no_ask_note}."
    for item in sorted(set(cart) | set(wanted)):
        have, want = cart.get(item, 0), wanted.get(item, 0)
        if have > want:
            turn = _last_change(transcript, item, up=True)
            what = "shouldn't be in the order" if want == 0 else f"wanted {want}"
            cite(turn, f"`{transcript[turn]['action']}` -> cart ended with {have} x {_name(item)}, {what}")
        elif have < want:
            turn = _last_change(transcript, item, up=False)
            if turn is not None:
                cite(turn, f"`{transcript[turn]['action']}` -> cart ended with {have} x {_name(item)}, wanted {want}")
            else:
                for n in _refused_adds(transcript, item):
                    cite(n, f"`{transcript[n]['action']}` was refused: {transcript[n]['observation'].splitlines()[0]}")
                if have == 0 and not _refused_adds(transcript, item):
                    cite(last, f"never added {_name(item)} (wanted {want})")
                elif have:
                    cite(_last_change(transcript, item, up=True), f"only {have} x {_name(item)} added, wanted {want}")
    cite(last, f"checked out with {describe_cart(cart)}")
    evidence.sort(key=lambda e: e["turn"])
    return {"passed": False, "summary": summary, "evidence": evidence}


def format_trace(r: dict[str, Any], max_obs_lines: int = 4) -> str:
    """Numbered trace with the turns cited by the verdict marked, followed by the verdict."""
    v = r["verdict"]
    cited = {e["turn"] for e in v["evidence"]}
    lines = []
    for n, t in enumerate(r["transcript"]):
        mark = "  <-- cited" if n in cited else ""
        if n == 0:
            lines.append(f"  turn 0   (start){mark}")
        else:
            flag = "" if t["valid"] else "  [invalid]"
            if t.get("format_ok") is False:
                flag += "  [format slip]"
            lines.append(f"  turn {n:<3} > {t['action']!s}   ({t['reward']:+.2f}){flag}{mark}")
            reply = (t.get("reply") or "").strip()
            # Show the model's full reply only when it said more than the command itself.
            if reply and reply not in (t["action"], f"[send_command] {t['action']}"):
                lines.append("           model's full reply: " + " / ".join(reply.splitlines()))
        obs = t["observation"].splitlines()
        shown = obs if n in cited else obs[:max_obs_lines]
        lines += [f"           | {o}" for o in shown]
        if len(shown) < len(obs):
            hidden = len(obs) - len(shown)
            lines.append(f"           | ... ({hidden} more line{'s' if hidden > 1 else ''})")
    lines.append(f"  Verdict: {'PASS' if v['passed'] else 'FAIL'} - {v['summary']}")
    lines += [f"    turn {e['turn']}: {e['note']}" for e in v["evidence"]]
    return "\n".join(lines)
