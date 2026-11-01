"""Policy and value network.

The state is embedded once; every option row is scored against that embedding
(a pointer-style head), so the same network handles any number of options.
"""
import torch
import torch.nn as nn

from .features import GLOBAL_F, N_CONTEXTS, N_SLOTS, OPT_F, SLOT_F

N_CARDS = 2048  # card ids are below this; id 0 is "no card"


