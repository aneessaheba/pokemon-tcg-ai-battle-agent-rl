"""Deck-agnostic rule-based agent.

Every legal option gets a score; the agent picks the best ones. In the main
phase the scores order a turn as: evolve, bench Pokémon, abilities, attach
energy, items, tools, stadium, supporter, then attack. Nothing here is tuned
to a particular deck: it reads costs, HP and card types from the card database.
"""
from ..cards import attack_db, card_db
from ..consts import Area, CardType, Ctx, Energy, Opt

MAX_ACTIONS_PER_TURN = 60  # guard against repeatable abilities looping forever

PLAY_SCORE = {
    CardType.POKEMON: 85,
    CardType.ITEM: 75,
    CardType.TOOL: 72,
    CardType.STADIUM: 60,
    CardType.SUPPORTER: 55,
}
ATTACK_BASE = 40

# Contexts where a chosen card of mine is lost, and one of the opponent's is a gain.
COSTLY = {Ctx.DISCARD, Ctx.TO_DECK, Ctx.TO_DECK_BOTTOM, Ctx.TO_PRIZE, Ctx.DEVOLVE, Ctx.DETACH_FROM}
HARMFUL = {Ctx.DAMAGE, Ctx.DAMAGE_COUNTER, Ctx.DAMAGE_COUNTER_ANY}
HEALING = {Ctx.HEAL, Ctx.REMOVE_DAMAGE_COUNTER}


def missing_energy(cost: list[int], have: list[int]) -> int:
    """How many more energy are needed to pay `cost` given attached `have`."""
    have = list(have)
    miss = colorless = 0
    for c in cost:
        if c == Energy.COLORLESS:
            colorless += 1
        elif c in have:
            have.remove(c)
        elif Energy.RAINBOW in have:
            have.remove(Energy.RAINBOW)
        else:
            miss += 1
    return miss + max(0, colorless - len(have))


class HeuristicAgent:
    def __init__(self, deck: list[int], go_first: bool = True):
        self.deck = list(deck)
        self.go_first = go_first
        self.cards = card_db()
        self.attacks = attack_db()
        self.fallbacks = 0  # times the scoring code failed and a safe default was used
        self.last_error: str | None = None
        # name -> deck cards that evolve from it
        self.evolutions: dict[str, list[int]] = {}
        for cid in set(self.deck):
            src = self.cards[cid].get("evolvesFrom")
            if src:
                self.evolutions.setdefault(src, []).append(cid)
        self._goal_cache: dict[int, tuple[int, list[int]]] = {}

    # ---------------------------------------------------------------- entry
    def __call__(self, obs: dict, config=None) -> list[int]:
        sel = obs["select"]
        if sel is None:
            return list(self.deck)
        try:
            picks = self.choose(obs)
            self._check(sel, picks)
            return picks
        except Exception as e:  # never crash a match
            self.fallbacks += 1
            self.last_error = repr(e)
            return list(range(max(sel["minCount"], min(1, sel["maxCount"]))))

    @staticmethod
    def _check(sel: dict, picks: list[int]) -> None:
        n = len(sel["option"])
        if not (sel["minCount"] <= len(picks) <= sel["maxCount"]):
            raise ValueError("pick count out of range")
        if len(set(picks)) != len(picks) or any(not (0 <= i < n) for i in picks):
            raise ValueError("invalid pick indices")

    def choose(self, obs: dict) -> list[int]:
        sel, st = obs["select"], obs["current"]
        me = st["yourIndex"]
        opts = sel["option"]
        if sel["context"] == Ctx.MAIN:
            scores = [self.score_main(o, opts, st, me) for o in opts]
            return [max(range(len(opts)), key=scores.__getitem__)]
        scores = [self.score_option(o, sel, st, me) for o in opts]
        order = sorted(range(len(opts)), key=lambda i: -scores[i])
        picks = [i for i in order if scores[i] > 0][: sel["maxCount"]]
        for i in order:  # forced picks: take the least bad
            if len(picks) >= sel["minCount"]:
                break
            if i not in picks:
                picks.append(i)
        return picks

    # ------------------------------------------------------------- helpers
    def goal_attack(self, card_id: int) -> tuple[int, list[int]]:
        """(damage, cost) of the strongest attack this Pokémon or its evolutions in my deck has."""
        if card_id not in self._goal_cache:
            best = (0, [])
            stack, seen = [card_id], set()
            while stack:
                cid = stack.pop()
                if cid in seen:
                    continue
                seen.add(cid)
                card = self.cards[cid]
                for aid in card["attacks"]:
                    a = self.attacks[aid]
                    cand = (a["damage"], a["energies"])
                    if (cand[0], len(cand[1])) > (best[0], len(best[1])):
                        best = cand
                stack.extend(self.evolutions.get(card["name"], []))
            self._goal_cache[card_id] = best
        return self._goal_cache[card_id]

    def energy_need(self, mon: dict) -> int:
        return missing_energy(self.goal_attack(mon["id"])[1], mon["energies"])

    def score_attach_gain(self, mon: dict, energy_card_id: int) -> bool:
        """Does attaching this energy card bring the Pokémon closer to its goal attack?"""
        cost = self.goal_attack(mon["id"])[1]
        etype = self.cards[energy_card_id]["energyType"]
        return missing_energy(cost, mon["energies"] + [etype]) < missing_energy(cost, mon["energies"])

    def ready_damage(self, mon: dict) -> int:
        """Best damage this Pokémon can deal right now, or -1 if it cannot attack."""
        best = -1
        for aid in self.cards[mon["id"]]["attacks"]:
            a = self.attacks[aid]
            if missing_energy(a["energies"], mon["energies"]) == 0:
                best = max(best, a["damage"])
        return best

    def prize_value(self, card_id: int) -> int:
        c = self.cards[card_id]
        return 3 if c["megaEx"] else 2 if c["ex"] else 1

    @staticmethod
    def field(player: dict) -> list[dict]:
        return [m for m in player["active"] + player["bench"] if m]

    def resolve(self, opt: dict, sel: dict, st: dict, me: int):
        """Return (card_or_pokemon_dict, owner_index) for an option that points at a card."""
        owner = opt.get("playerIndex", me)
        area, idx = opt.get("area"), opt.get("index")
        p = st["players"][owner]
        try:
            if area == Area.DECK:
                return (sel["deck"][idx] if sel.get("deck") else None), owner
            if area == Area.LOOKING:
                return st["looking"][idx], owner
            if area == Area.STADIUM:
                return st["stadium"][idx], owner
            key = {Area.HAND: "hand", Area.DISCARD: "discard", Area.ACTIVE: "active",
                   Area.BENCH: "bench", Area.PRIZE: "prize"}.get(area)
            return (p[key][idx] if key and p.get(key) else None), owner
        except (IndexError, TypeError):
            return None, owner

    def hand_value(self, card_id: int, st: dict, me: int) -> float:
        """How much I want this card in hand right now (higher = keep / fetch)."""
        c = self.cards[card_id]
        p = st["players"][me]
        hand_ids = [h["id"] for h in (p.get("hand") or [])]
        hand_types = {self.cards[i]["cardType"] for i in hand_ids}
        t = c["cardType"]
        if t == CardType.POKEMON:
            if c["evolvesFrom"]:
                on_field = any(self.cards[m["id"]]["name"] == c["evolvesFrom"] for m in self.field(p))
                v = 100 if on_field and card_id not in hand_ids else 55
                return v + 10 * self.prize_value(card_id)
            v = 60 if len(p["bench"]) < 3 else 30
            return v + (10 if c["name"] in self.evolutions else 0)
        if t == CardType.SUPPORTER:
            return 50 if CardType.SUPPORTER not in hand_types else 25
        if t in (CardType.BASIC_ENERGY, CardType.SPECIAL_ENERGY):
            has = CardType.BASIC_ENERGY in hand_types or CardType.SPECIAL_ENERGY in hand_types
            return 15 if has else 45
        return {CardType.ITEM: 35, CardType.TOOL: 30, CardType.STADIUM: 28}.get(t, 20)

    def attack_score(self, attack_id: int, st: dict, me: int) -> float:
        a = self.attacks[attack_id]
        dmg = a["damage"]
        mine = st["players"][me]["active"]
        theirs = st["players"][1 - me]["active"]
        score = ATTACK_BASE + min(dmg, 999) / 100
        if dmg > 0 and mine and mine[0] and theirs and theirs[0]:
            my_type = self.cards[mine[0]["id"]]["energyType"]
            target = self.cards[theirs[0]["id"]]
            if target["weakness"] == my_type:
                dmg *= 2
            elif target["resistance"] == my_type:
                dmg = max(0, dmg - 30)
            score = ATTACK_BASE + min(dmg, 999) / 100
            if dmg >= theirs[0]["hp"]:
                score += 100 * self.prize_value(theirs[0]["id"])
        return score

    # ---------------------------------------------------------- main phase
    def score_main(self, o: dict, opts: list[dict], st: dict, me: int) -> float:
        t = o["type"]
        p = st["players"][me]
        looping = st["turnActionCount"] > MAX_ACTIONS_PER_TURN
        if t == Opt.END:
            return 0
        if t == Opt.ATTACK:
            return self.attack_score(o["attackId"], st, me)
        if looping:
            return -1
        if t == Opt.EVOLVE:
            return 90
        if t == Opt.ABILITY:
            return 80
        if t == Opt.PLAY:
            card = p["hand"][o["index"]]
            return PLAY_SCORE.get(self.cards[card["id"]]["cardType"], 50)
        if t == Opt.ATTACH:
            return self.score_attach(o, st, me)
        if t == Opt.RETREAT:
            can_attack = any(x["type"] == Opt.ATTACK for x in opts)
            bench_ready = any(self.ready_damage(m) > 0 for m in p["bench"])
            return 50 if (not can_attack and bench_ready) else -1
        return -5  # Opt.DISCARD of a card in play, or anything unknown

    def score_attach(self, o: dict, st: dict, me: int) -> float:
        p = st["players"][me]
        card = p["hand"][o["index"]] if o.get("area") == Area.HAND else None
        target_list = p["active"] if o["inPlayArea"] == Area.ACTIVE else p["bench"]
        mon = target_list[o["inPlayIndex"]]
        is_active = o["inPlayArea"] == Area.ACTIVE
        if card is None or mon is None:
            return 20
        c = self.cards[card["id"]]
        if c["cardType"] not in (CardType.BASIC_ENERGY, CardType.SPECIAL_ENERGY):
            return 72 + (1 if is_active else 0)  # tool: prefer the active Pokémon
        cost = self.goal_attack(mon["id"])[1]
        before = missing_energy(cost, mon["energies"])
        after = missing_energy(cost, mon["energies"] + [c["energyType"]])
        if after < before:
            # prefer the active, then whoever is closest to attacking
            return 78 + (1 if is_active else 0) + 0.5 / before
        return 20

    # -------------------------------------------------------- other phases
    def score_option(self, o: dict, sel: dict, st: dict, me: int) -> float:
        t, ctx = o["type"], sel["context"]
        if t == Opt.NUMBER:
            return 1 + o["number"]
        if t in (Opt.YES, Opt.NO):
            want_yes = self.go_first if ctx == Ctx.IS_FIRST else True
            return 1 if (t == Opt.YES) == want_yes else 0
        if t == Opt.ATTACK:
            return self.attack_score(o["attackId"], st, me) if ctx != 36 else 1 + self.attacks[o["attackId"]]["damage"]
        if t in (Opt.ENERGY, Opt.ENERGY_CARD, Opt.TOOL_CARD):
            return 1 if o.get("playerIndex", me) != me else -1
        if t != Opt.CARD:
            return 1

        card, owner = self.resolve(o, sel, st, me)
        mine = owner == me
        if card is None:  # face-down or unknown: mildly positive if it is a gain for me
            return 0.5 if mine and ctx not in COSTLY else -0.5 if mine else 0.5
        cid = card["id"]
        is_mon_in_play = "hp" in card

        if ctx == Ctx.SETUP_ACTIVE:
            return 1 + self.cards[cid]["hp"]
        if ctx in (Ctx.SWITCH, Ctx.TO_ACTIVE) and is_mon_in_play:
            if mine:
                dmg = self.ready_damage(card)
                return 100 + dmg if dmg >= 0 else 50 - 10 * self.energy_need(card) + card["hp"] / 100
            return self.gust_score(card, st, me)
        if ctx in HARMFUL and is_mon_in_play:
            if mine:
                return -1 - self.prize_value(cid)
            return 10 * self.prize_value(cid) + 1000 / (10 + card["hp"])
        if ctx in HEALING and is_mon_in_play:
            lost = card["maxHp"] - card["hp"]
            return lost if mine else -lost - 1
        if ctx in COSTLY:
            v = (20 + card["hp"] / 10) if is_mon_in_play else self.hand_value(cid, st, me)
            return -v if mine else v
        if ctx in (Ctx.ATTACH_FROM, Ctx.EFFECT_TARGET, Ctx.EVOLVES_FROM) and is_mon_in_play:
            if not mine:
                return 1
            return 1 + 10 * self.energy_need(card) + self.goal_attack(cid)[0] / 100
        if is_mon_in_play:
            return 1 + card["hp"] / 1000
        # cards moving somewhere good for me: hand, bench, field, attach, look
        return self.hand_value(cid, st, me) if mine else -1

    def gust_score(self, target: dict, st: dict, me: int) -> float:
        """Which opposing Pokémon to drag active: a knock-out worth the most prizes, else the weakest."""
        mine = st["players"][me]["active"]
        dmg = self.ready_damage(mine[0]) if mine and mine[0] else -1
        prizes = self.prize_value(target["id"])
        if dmg >= target["hp"]:
            return 1000 * prizes
        return 10 * prizes + 1000 / (10 + target["hp"])
