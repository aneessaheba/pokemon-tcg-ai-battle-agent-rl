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


