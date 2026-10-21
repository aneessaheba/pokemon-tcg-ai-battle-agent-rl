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


