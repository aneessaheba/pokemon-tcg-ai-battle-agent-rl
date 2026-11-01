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

    def forward(self, x: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (logits [B, K] with illegal rows at -inf, value [B])."""
        b = x["g"].shape[0]
        slots = self.slot(torch.cat([self.card(x["slot_ids"]), x["slot_f"]], -1)).reshape(b, -1)
        hand = self.card(x["hand"]).sum(1)
        s = self.state(torch.cat([x["g"], self.ctx(x["ctx"]), slots, hand], -1))
        k = x["opt_f"].shape[1]
        o = torch.cat([x["opt_f"], self.card(x["opt_ids"]).reshape(b, k, -1), s.unsqueeze(1).expand(-1, k, -1)], -1)
        logits = self.option(o).squeeze(-1).masked_fill(~x["mask"], float("-inf"))
        return logits, self.value(s).squeeze(-1)


def to_tensors(batch: dict, device: str = "cpu") -> dict:
    return {k: torch.as_tensor(v, device=device) for k, v in batch.items()}
