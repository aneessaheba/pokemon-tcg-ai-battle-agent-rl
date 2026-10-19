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


