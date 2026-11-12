"""Agent that plays from the policy network (trained by imitation and PPO)."""
import os

import torch

from ..rl.features import collate, encode
from ..rl.model import PolicyNet, to_tensors
from .heuristic import HeuristicAgent

