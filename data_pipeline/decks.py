"""Player deck snapshots and legal card choices for reviewed gameplay."""
import hashlib
import json

HOG = {"Hog Rider": 4, "Fireball": 4, "Musketeer": 4, "Cannon": 3,
       "Ice Spirit": 1, "Skeletons": 1, "Ice Golem": 2, "The Log": 2}


def check_deck(deck):
    if not isinstance(deck, dict) or len(deck) != 8:
        raise ValueError("expected eight cards in the player deck")
    names = set()
    for name, cost in deck.items():
        if (not isinstance(name, str) or not name or name.strip() != name or len(name) > 70
                or not name.isprintable() or name[0] in "=+-@" or name.lower() == "wait"
                or name.lower() in names):
            raise ValueError("use distinct card names without formulas, surrounding spaces or Wait")
        names.add(name.lower())
        if cost != "variable" and not (type(cost) is int and 0 <= cost <= 10):
            raise ValueError(f"{name}: expected integer cost 0–10 or variable")


def deck_id(deck):
    if deck == HOG:
        return "hog-2.6"
    # Stable across recordings and independent of private preset names or card order.
    payload = json.dumps(deck, sort_keys=True).encode()
    return "deck-" + hashlib.sha256(payload).hexdigest()[:16]


def hand_costs(obs, deck, observed=None):
    hand = [slot["value"] for slot in obs["hand"]]
    cards = hand + [obs["next_card"]["value"]]
    if len(set(cards)) != 5 or not set(cards) <= deck.keys():
        raise ValueError("expected five distinct cards from this player's deck")
    expected = [deck[name] for name in hand]
    if observed is None:
        if "variable" in expected:
            raise ValueError("supply --hand-costs for a variable-cost card in hand")
        return expected
    if (not isinstance(observed, list) or len(observed) != 4 or
            any(type(cost) is not int or not 0 <= cost <= 10 or fixed not in (cost, "variable")
                for cost, fixed in zip(observed, expected))):
        raise ValueError("expected four integer hand costs matching the deck")
    return observed


def affordable(obs, deck=HOG, observed=None):
    return [slot["value"] for slot, cost in zip(obs["hand"], hand_costs(obs, deck, observed))
            if cost <= obs["elixir"]["value"]]
