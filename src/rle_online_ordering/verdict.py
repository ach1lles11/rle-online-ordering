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


def explain(r: dict[str, Any]) -> dict[str, Any]:
    """Return {"passed", "summary", "evidence": [{"turn", "note"}]} for one episode record."""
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
