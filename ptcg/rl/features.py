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


