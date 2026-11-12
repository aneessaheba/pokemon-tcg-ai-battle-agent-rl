"""Agent that plays from the policy network (trained by imitation and PPO)."""
import os

import torch

from ..rl.features import collate, encode
from ..rl.model import PolicyNet, to_tensors
from .heuristic import HeuristicAgent

SHAPING = 0.1  # reward per prize of lead, used only as a potential during training


