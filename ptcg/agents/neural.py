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

    def __call__(self, obs: dict, config=None) -> list[int]:
        if obs["select"] is None:
            return list(self.deck)
        if self.record:  # training: let errors surface
            return self.select(obs)
        try:
            return self.select(obs)
        except Exception as e:
            self.fallbacks += 1
            self.last_error = repr(e)
            return self.h(obs)

    def select(self, obs: dict) -> list[int]:
        sel = obs["select"]
        k = len(sel["option"])
        if sel["minCount"] == sel["maxCount"] == k:
            return list(range(k))
        picked: list[int] = []
        while len(picked) < sel["maxCount"]:
            x = encode(self.h, obs, picked)
            legal = x["mask"].nonzero()[0]
            if len(legal) == 1:
                a = int(legal[0])
            else:
                with torch.inference_mode():
                    logits, value = self.model(to_tensors(collate([x])))
                if self.greedy:
                    a = int(logits[0].argmax())
                else:
                    dist = torch.distributions.Categorical(logits=logits[0])
                    a = int(dist.sample())
                if self.record:
                    st = obs["current"]
                    me = st["yourIndex"]
                    lead = len(st["players"][1 - me]["prize"]) - len(st["players"][me]["prize"])
                    logp = float(torch.log_softmax(logits[0], -1)[a])
                    self.traj.append({**x, "act": a, "logp": logp, "val": float(value[0]), "phi": SHAPING * lead})
            if a == k:  # stop
                break
            picked.append(a)
        return picked
