"""Policy and value network.

The state is embedded once; every option row is scored against that embedding
(a pointer-style head), so the same network handles any number of options.
"""
import torch
import torch.nn as nn

from .features import GLOBAL_F, N_CONTEXTS, N_SLOTS, OPT_F, SLOT_F

N_CARDS = 2048  # card ids are below this; id 0 is "no card"


class PolicyNet(nn.Module):
    def __init__(self, emb: int = 24, slot: int = 48, hidden: int = 256):
        super().__init__()
        self.card = nn.Embedding(N_CARDS, emb, padding_idx=0)
        self.ctx = nn.Embedding(N_CONTEXTS, 8)
        self.slot = nn.Sequential(nn.Linear(emb + SLOT_F, slot), nn.ReLU())
        self.state = nn.Sequential(
            nn.Linear(GLOBAL_F + 8 + N_SLOTS * slot + emb, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.option = nn.Sequential(
            nn.Linear(OPT_F + 2 * emb + hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )
        self.value = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 1))

