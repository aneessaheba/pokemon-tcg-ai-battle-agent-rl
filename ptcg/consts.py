"""Integer codes used by the cabt engine's observations (mirrors cg/api.py enums)."""


class Area:
    DECK, HAND, DISCARD, ACTIVE, BENCH, PRIZE, STADIUM = 1, 2, 3, 4, 5, 6, 7
    ENERGY, TOOL, PRE_EVOLUTION, PLAYER, LOOKING = 8, 9, 10, 11, 12


class CardType:
    POKEMON, ITEM, TOOL, SUPPORTER, STADIUM, BASIC_ENERGY, SPECIAL_ENERGY = range(7)


class Energy:
    COLORLESS = 0
    RAINBOW = 10


class Opt:
    NUMBER, YES, NO, CARD, TOOL_CARD, ENERGY_CARD, ENERGY = range(7)
    PLAY, ATTACH, EVOLVE, ABILITY, DISCARD, RETREAT, ATTACK, END = range(7, 15)
    SKILL, SPECIAL_CONDITION = 15, 16


class Ctx:
    MAIN = 0
    SETUP_ACTIVE = 1
    SETUP_BENCH = 2
    SWITCH = 3
    TO_ACTIVE = 4
    TO_BENCH = 5
    TO_FIELD = 6
    TO_HAND = 7
    DISCARD = 8
    TO_DECK = 9
    TO_DECK_BOTTOM = 10
    TO_PRIZE = 11
    NOT_MOVE = 12
    DAMAGE_COUNTER = 13
    DAMAGE_COUNTER_ANY = 14
    DAMAGE = 15
    REMOVE_DAMAGE_COUNTER = 16
    HEAL = 17
    EVOLVES_FROM = 18
    EVOLVES_TO = 19
    DEVOLVE = 20
    ATTACH_FROM = 21
    ATTACH_TO = 22
    DETACH_FROM = 23
    LOOK = 24
    EFFECT_TARGET = 25
    IS_FIRST = 41
    MULLIGAN = 42
