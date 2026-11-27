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


def test_untrained_network_plays_legal_games():
    torch.manual_seed(0)
    model = PolicyNet().eval()
    for i in range(6):
        agents = [NeuralAgent(DECK, model=model, greedy=False, record=True), HeuristicAgent(DECK)]
        assert rollout.play(agents, [DECK, DECK]) in (0, 1, 2)   # engine raises on an illegal pick
        assert agents[0].traj


def test_minibatch_matches_collate():
    torch.manual_seed(0)
    data, _ = rollout.collect_ppo(DECK, state_bytes(PolicyNet()), "self", 2, seed=0)
    n = len(data["act"])
    assert data["counts"].sum() == len(data["mask"])
    idx = np.array([n - 1, 0, n // 2])
    b = rollout.minibatch(data, idx)
    starts = np.cumsum(data["counts"]) - data["counts"]
    for row, i in enumerate(idx):
        c = data["counts"][i]
        assert (b["opt_f"][row, :c] == data["opt_f"][starts[i]:starts[i] + c]).all()
        assert not b["mask"][row, c:].any()
        assert b["mask"][row, b["act"][row]]                # the action taken was legal
    logits, value = PolicyNet()(to_tensors(b))
    assert logits.shape == b["mask"].shape and value.shape == (3,)
    # returns are bounded by the game result plus the shaping potential
    assert np.abs(data["ret"]).max() < 3


def test_shaped_rewards_sum_to_result():
    class Fake:
        traj = [dict(encode(HeuristicAgent(DECK), g.obs, []), act=0, logp=0.0, val=0.0, phi=p)
                for g in [Game(DECK, DECK)] for p in (0.0, 0.1, -0.2)]
    part = rollout._finish(Fake, result=1.0, gamma=1.0, lam=1.0)
    # with gamma = lambda = 1 and zero values, the first advantage is the total reward
    assert abs(part["adv"][0] - 1.0) < 1e-6
