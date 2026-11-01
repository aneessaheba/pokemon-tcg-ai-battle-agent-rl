"""Turn an observation into arrays for the network.

A decision is encoded as one state (global numbers, 12 Pokémon slots, the hand)
plus one row per legal option, and a final "stop" row. Choosing several options
is done one pick at a time: already-picked options are flagged and masked, and
"stop" ends the selection once the minimum count is met. So every network
decision is a single choice among rows, whatever the engine asked for.
"""
import numpy as np

from ..consts import Area, CardType, Opt

N_SLOTS = 12       # my active, my 5 bench, opponent active, opponent 5 bench
SLOT_F = 11
HAND_MAX = 24
GLOBAL_F = 38
N_OPT_TYPES = 17
N_AREAS = 13
N_CARD_TYPES = 7
OPT_F = N_OPT_TYPES + N_AREAS + N_CARD_TYPES + 12
N_CONTEXTS = 64    # the engine may add contexts; ids are clipped to this
STATUS = ("poisoned", "burned", "asleep", "paralyzed", "confused")
ENERGY_TYPES = (CardType.BASIC_ENERGY, CardType.SPECIAL_ENERGY)


def effective_damage(h, attack_id: int, st: dict, me: int) -> tuple[float, bool]:
    """(damage after weakness/resistance, whether it knocks out the opposing active)."""
    dmg = h.attacks[attack_id]["damage"]
    mine, theirs = st["players"][me]["active"], st["players"][1 - me]["active"]
    if dmg <= 0 or not (mine and mine[0] and theirs and theirs[0]):
        return dmg, False
    my_type = h.cards[mine[0]["id"]]["energyType"]
    target = h.cards[theirs[0]["id"]]
    if target["weakness"] == my_type:
        dmg *= 2
    elif target["resistance"] == my_type:
        dmg = max(0, dmg - 30)
    return dmg, dmg >= theirs[0]["hp"]


def _slot(h, mon, ids, feats, i):
    if not mon:
        return
    ids[i] = mon["id"]
    ready = h.ready_damage(mon)
    feats[i] = (
        1.0, mon["hp"] / 300, mon["maxHp"] / 300, (mon["maxHp"] - mon["hp"]) / 300,
        len(mon["energies"]) / 5, max(ready, 0) / 300, float(ready >= 0),
        h.energy_need(mon) / 4, len(mon["tools"]), h.prize_value(mon["id"]) / 3,
        float(mon["appearThisTurn"]),
    )


def encode(h, obs: dict, picked: list[int]) -> dict:
    """Encode one (sub-)decision. `h` is a HeuristicAgent, used only for its card helpers."""
    sel, st = obs["select"], obs["current"]
    me = st["yourIndex"]
    my, op = st["players"][me], st["players"][1 - me]
    opts = sel["option"]
    k = len(opts)

    first = st["firstPlayer"]
    g = [
        st["turn"] / 30, float(first == me), float(first >= 0),
        float(st["supporterPlayed"]), float(st["stadiumPlayed"]),
        float(st["energyAttached"]), float(st["retreated"]), st["turnActionCount"] / 20,
        len(my["prize"]) / 6, len(op["prize"]) / 6, my["deckCount"] / 60, op["deckCount"] / 60,
        my["handCount"] / 10, op["handCount"] / 10, len(my["bench"]) / 5, len(op["bench"]) / 5,
        *(float(my[s]) for s in STATUS), *(float(op[s]) for s in STATUS),
        sel["minCount"] / 5, sel["maxCount"] / 5, len(picked) / 5, k / 20,
        float(bool(st["stadium"])), len(my["discard"]) / 30, len(op["discard"]) / 30,
        sel["type"] / 10, sel.get("remainDamageCounter", 0) / 10, sel.get("remainEnergyCost", 0) / 5,
        float(sel.get("deck") is not None), float(st.get("looking") is not None),
    ]
    assert len(g) == GLOBAL_F

    slot_ids = np.zeros(N_SLOTS, np.int64)
    slot_f = np.zeros((N_SLOTS, SLOT_F), np.float32)
    for base, p in ((0, my), (6, op)):
        _slot(h, p["active"][0] if p["active"] else None, slot_ids, slot_f, base)
        for j, mon in enumerate(p["bench"][:5]):
            _slot(h, mon, slot_ids, slot_f, base + 1 + j)

    hand = np.zeros(HAND_MAX, np.int64)
    for j, c in enumerate((my.get("hand") or [])[:HAND_MAX]):
        hand[j] = c["id"]

