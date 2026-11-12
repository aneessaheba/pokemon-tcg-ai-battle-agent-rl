"""Agent that plays from the policy network (trained by imitation and PPO)."""
import os

import torch

from ..rl.features import collate, encode
from ..rl.model import PolicyNet, to_tensors
from .heuristic import HeuristicAgent

SHAPING = 0.1  # reward per prize of lead, used only as a potential during training


def load_model(weights: str) -> PolicyNet:
    for base in ("", "/kaggle_simulations/agent", os.getcwd()):
        path = os.path.join(base, weights)
        if os.path.exists(path):
            break
    else:
        raise FileNotFoundError(weights)
    model = PolicyNet()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.eval()


class NeuralAgent:
    def __init__(self, deck: list[int], weights: str | None = None, model: PolicyNet | None = None,
                 greedy: bool = True, record: bool = False):
        self.deck = list(deck)
        self.model = model if model is not None else load_model(weights or "weights.pt")
        self.greedy = greedy
        self.record = record
        self.h = HeuristicAgent(deck)  # card helpers, and the safe default if the network path fails
        self.traj: list[dict] = []     # recorded decisions when `record` is on
        self.fallbacks = 0
        self.last_error: str | None = None
        torch.set_num_threads(1)

