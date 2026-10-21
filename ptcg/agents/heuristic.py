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

