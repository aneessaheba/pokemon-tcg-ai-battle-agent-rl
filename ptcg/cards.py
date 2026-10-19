"""Card and attack lookups, read once from the engine library."""
import json
from functools import lru_cache


@lru_cache(maxsize=1)
def card_db() -> dict[int, dict]:
    from cg.sim import lib

    return {c["cardId"]: c for c in json.loads(lib.AllCard().decode())}


@lru_cache(maxsize=1)
def attack_db() -> dict[int, dict]:
    from cg.sim import lib

    return {a["attackId"]: a for a in json.loads(lib.AllAttack().decode())}


def load_deck(path: str) -> list[int]:
    with open(path) as f:
        deck = [int(line) for line in f.read().split() if line.strip()]
    if len(deck) != 60:
        raise ValueError(f"{path}: expected 60 cards, found {len(deck)}")
    return deck
