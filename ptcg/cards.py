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


