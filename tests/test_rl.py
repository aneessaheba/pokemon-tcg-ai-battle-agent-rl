import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ptcg.agents.heuristic import HeuristicAgent  # noqa: E402
from ptcg.agents.neural import NeuralAgent  # noqa: E402
from ptcg.cards import load_deck  # noqa: E402
from ptcg.engine import Game  # noqa: E402
from ptcg.rl import rollout  # noqa: E402
from ptcg.rl.features import collate, encode  # noqa: E402
from ptcg.rl.model import PolicyNet, to_tensors  # noqa: E402
from ptcg.rl.train import state_bytes  # noqa: E402

DECK = load_deck(os.path.join(ROOT, "decks", "sample.csv"))


