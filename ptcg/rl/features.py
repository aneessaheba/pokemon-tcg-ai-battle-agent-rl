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

    # one row per option, plus the stop row
    opt_f = np.zeros((k + 1, OPT_F), np.float32)
    opt_ids = np.zeros((k + 1, 2), np.int64)
    misc = N_OPT_TYPES + N_AREAS + N_CARD_TYPES
    for i, o in enumerate(opts):
        t = o["type"]
        row = opt_f[i]
        row[min(t, N_OPT_TYPES - 1)] = 1
        row[N_OPT_TYPES + min(o.get("area") or 0, N_AREAS - 1)] = 1
        owner = o.get("playerIndex", me)
        card = target = None
        if t == Opt.ATTACK:
            card = my["active"][0] if my["active"] else None
            dmg, ko = effective_damage(h, o["attackId"], st, me)
            row[misc + 2], row[misc + 3] = dmg / 300, float(ko)
        elif t == Opt.SKILL:
            card = {"id": o.get("cardId") or 0}
        elif t == Opt.NUMBER:
            row[misc + 4] = o["number"] / 10
        elif "area" in o:
            card, owner = h.resolve(o, sel, st, me)
        if "inPlayArea" in o:
            lst = my["active"] if o["inPlayArea"] == Area.ACTIVE else my["bench"]
            target = lst[o["inPlayIndex"]] if o["inPlayIndex"] < len(lst) else None
            row[misc + 1] = float(o["inPlayArea"] == Area.ACTIVE)
        elif o.get("area") == Area.ACTIVE:
            row[misc + 1] = 1
        row[misc] = float(owner == me)
        cid = (card or {}).get("id") or 0
        if cid:
            opt_ids[i, 0] = cid
            ctype = h.cards[cid]["cardType"]
            row[N_OPT_TYPES + N_AREAS + ctype] = 1
            if target and ctype in ENERGY_TYPES:
                row[misc + 5] = float(h.score_attach_gain(target, cid))
        mon = target or (card if card and "hp" in card else None)
        if mon:
            if target:
                opt_ids[i, 1] = target["id"]
            row[misc + 6] = mon["hp"] / 300
            row[misc + 7] = float(h.ready_damage(mon) >= 0)
            row[misc + 8] = h.energy_need(mon) / 4
        row[misc + 9] = float(i in picked)
    opt_f[k, misc + 10] = 1  # stop row

    mask = np.ones(k + 1, bool)
    mask[list(picked)] = False
    mask[k] = len(picked) >= sel["minCount"]
    if len(picked) >= sel["maxCount"]:
        mask[:k] = False
    return {
        "g": np.asarray(g, np.float32), "ctx": np.int64(min(sel["context"], N_CONTEXTS - 1)),
        "slot_ids": slot_ids, "slot_f": slot_f, "hand": hand,
        "opt_f": opt_f, "opt_ids": opt_ids, "mask": mask,
    }


def collate(samples: list[dict]) -> dict:
    """Stack samples into padded arrays (options padded to the longest in the batch)."""
    b = len(samples)
    kmax = max(s["opt_f"].shape[0] for s in samples)
    out = {key: np.stack([s[key] for s in samples]) for key in ("g", "ctx", "slot_ids", "slot_f", "hand")}
    out["opt_f"] = np.zeros((b, kmax, OPT_F), np.float32)
    out["opt_ids"] = np.zeros((b, kmax, 2), np.int64)
    out["mask"] = np.zeros((b, kmax), bool)
    for i, s in enumerate(samples):
        n = s["opt_f"].shape[0]
        out["opt_f"][i, :n], out["opt_ids"][i, :n], out["mask"][i, :n] = s["opt_f"], s["opt_ids"], s["mask"]
    return out
