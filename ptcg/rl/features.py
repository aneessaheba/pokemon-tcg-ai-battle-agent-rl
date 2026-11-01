"""Turn an observation into arrays for the network.

A decision is encoded as one state (global numbers, 12 Pokémon slots, the hand)
plus one row per legal option, and a final "stop" row. Choosing several options
is done one pick at a time: already-picked options are flagged and masked, and
"stop" ends the selection once the minimum count is met. So every network
decision is a single choice among rows, whatever the engine asked for.
"""
import numpy as np

from ..consts import Area, CardType, Opt

