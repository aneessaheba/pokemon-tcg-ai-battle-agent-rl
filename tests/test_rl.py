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


def test_mask_stop_rule():
    game = Game(DECK, DECK)
    h = HeuristicAgent(DECK)
    try:
        while not game.done:
            sel = game.obs["select"]
            k = len(sel["option"])
            x = encode(h, game.obs, [])
            assert x["mask"][k] == (sel["minCount"] == 0)   # stop only when nothing is required
            assert x["mask"][:k].all()
            if k > 1:
                x1 = encode(h, game.obs, [0])
                assert not x1["mask"][0]                    # a picked option cannot be picked again
            game.step(h(game.obs))
    finally:
        game.close()


