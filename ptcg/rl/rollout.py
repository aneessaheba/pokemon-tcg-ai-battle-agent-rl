"""Game playing for training: imitation data, PPO rollouts and quick evaluation.

Everything here runs inside worker processes. Decisions come back as "ragged"
arrays: option rows of all decisions are concatenated, with a count per decision.
"""
import io
import random

import numpy as np
import torch

from ..agents.heuristic import HeuristicAgent
from ..agents.neural import SHAPING, NeuralAgent
from ..engine import Game
from .features import encode
from .model import PolicyNet

STATE_KEYS = ("g", "ctx", "slot_ids", "slot_f", "hand")
OPTION_KEYS = ("opt_f", "opt_ids", "mask")


