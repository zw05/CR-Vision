"""Suggest visible player card plays for review from time-ordered HUD readings."""

# Conservative timing and meter tolerances for the 10 Hz sampler.
MAX_PAIR_MS = 300
MAX_TRANSITION_MS = 1200
MIN_CONFIDENCE = 0.7
METER_TOLERANCE = 0.3


def _stable(samples, deck):
    """Require two successive clear readings of the same hand, draw and steady meter."""
    previous = None
    last_ms = -1
    for sample in samples:
        t = sample["t_ms"]
        if type(t) is not int or t <= last_ms:
            raise ValueError("expected strictly increasing nonnegative sample times")
        last_ms = t
        fields = [*sample["hand"], sample["next_card"]]
        cards = tuple(field["value"] for field in fields)
        amount = sample["elixir"]["value"]
        confidence = min(field["confidence"] for field in [*fields, sample["elixir"]])
        if (len(cards) != 5 or len(set(cards)) != 5 or not set(cards) <= deck.keys()
                or type(amount) not in (float, int) or not 0 <= amount <= 10
                or not MIN_CONFIDENCE <= confidence <= 1):
            previous = None
            continue
        if previous:
            prior, names, meter, quality = previous
            gap = t - prior["t_ms"]
            if (cards == names and gap <= MAX_PAIR_MS
                    and -METER_TOLERANCE <= amount - meter <= gap / 1000 + METER_TOLERANCE):
                yield prior, sample, cards, min(quality, confidence)
        previous = sample, cards, amount, confidence


def _matches_cost(cost, balance, spend, elapsed):
    if cost == "variable":
        return spend > METER_TOLERANCE
    # Allow up to one elixir per second of recharge between readings.
    return (balance >= cost and (cost == 0 or spend > METER_TOLERANCE)
            and cost - elapsed - METER_TOLERANCE <= spend <= cost + METER_TOLERANCE)


def detect(samples, deck):
    """Yield proposed actions. Never reconstruct the pre-play hand from later frames."""
    before = changed_at = None
    for first, current, cards, quality in _stable(samples, deck):
        if before and current["t_ms"] - before["t_ms"] <= MAX_TRANSITION_MS:
            balance = before["elixir"]["value"]
            spend = balance - first["elixir"]["value"]
            if cards == old:
                # The meter can fall before the slot animation even starts.
                if spend > METER_TOLERANCE:
                    changed_at = changed_at or first["t_ms"]
                    continue
            else:
                changed = [i for i in range(4) if old[i] != cards[i]]
                if len(changed) == 1 and cards[changed[0]] == old[4] and cards[4] not in old:
                    slot = changed[0]
                    cost = deck[old[slot]]
                    # If the hand settles first, wait only until a spend is visible.
                    if cost != 0 and spend <= METER_TOLERANCE:
                        changed_at = changed_at or first["t_ms"]
                        continue
                    elapsed = (first["t_ms"] - before["t_ms"]) / 1000
                    if _matches_cost(cost, balance, spend, elapsed):
                        yield dict(action=old[slot], slot=slot + 1, action_ms=changed_at or first["t_ms"],
                                   before=before, after=current, confidence=min(before_quality, quality))
        before, old, before_quality = current, cards, quality
        changed_at = None
