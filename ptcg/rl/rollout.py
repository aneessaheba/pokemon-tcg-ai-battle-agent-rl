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


def pack(samples: list[dict], extra: dict) -> dict:
    """Ragged batch from per-decision samples; `extra` holds per-decision arrays (act, ret, ...)."""
    out = {k: np.stack([s[k] for s in samples]) for k in STATE_KEYS}
    out["counts"] = np.array([s["opt_f"].shape[0] for s in samples], np.int64)
    for k in OPTION_KEYS:
        out[k] = np.concatenate([s[k] for s in samples])
    out.update({k: np.asarray(v) for k, v in extra.items()})
    return out


def merge(parts: list[dict]) -> dict:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def minibatch(data: dict, idx: np.ndarray) -> dict:
    """Padded batch for the decisions in `idx`."""
    counts = data["counts"][idx]
    starts = (np.cumsum(data["counts"]) - data["counts"])[idx]
    b, kmax, total = len(idx), int(counts.max()), int(counts.sum())
    rows = np.repeat(np.arange(b), counts)
    cols = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
    src = np.repeat(starts, counts) + cols
    out = {k: data[k][idx] for k in data if k not in OPTION_KEYS and k != "counts"}
    for k in OPTION_KEYS:
        arr = np.zeros((b, kmax) + data[k].shape[1:], data[k].dtype)
        arr[rows, cols] = data[k][src]
        out[k] = arr
    return out


def play(agents: list, decks: list[list[int]]) -> int:
    """Play one game; returns the winner (0, 1, or 2 for a draw)."""
    game = Game(decks[0], decks[1])
    try:
        while not game.done:
            game.step(agents[game.player](game.obs))
        return game.winner if game.obs["current"]["result"] >= 0 else 2
    finally:
        game.close()


def outcome(winner: int, seat: int) -> float:
    return 0.0 if winner == 2 else (1.0 if winner == seat else -1.0)


# ------------------------------------------------------------- imitation data
def label_substeps(h: HeuristicAgent, obs: dict, picks: list[int]) -> tuple[list[dict], list[int]]:
    """Turn one engine decision and the picks made into labelled one-at-a-time choices.

    Forced choices (a single legal row) carry no information and are skipped.
    """
    sel = obs["select"]
    k = len(sel["option"])
    samples, labels = [], []
    if sel["minCount"] == sel["maxCount"] == k:
        return samples, labels
    picked: list[int] = []
    for j in range(sel["maxCount"]):
        x = encode(h, obs, picked)
        label = picks[j] if j < len(picks) else k
        if x["mask"].sum() > 1:
            samples.append(x)
            labels.append(label)
        if label == k:
            break
        picked.append(label)
    return samples, labels


class Teacher:
    """Heuristic player that records its choices as labelled sub-decisions.

    With probability `eps` it plays a random legal move instead (still recording
    what the heuristic would have done), so the data covers states off its usual path.
    """

    def __init__(self, deck: list[int], eps: float, rng: random.Random):
        self.h = HeuristicAgent(deck)
        self.eps, self.rng = eps, rng
        self.samples: list[dict] = []
        self.labels: list[int] = []

    def __call__(self, obs: dict) -> list[int]:
        sel = obs["select"]
        k = len(sel["option"])
        picks = self.h(obs)
        samples, labels = label_substeps(self.h, obs, picks)
        self.samples += samples
        self.labels += labels
        if self.rng.random() < self.eps:
            n = self.rng.randint(sel["minCount"], sel["maxCount"])
            return self.rng.sample(range(k), n)
        return picks


def collect_imitation(deck: list[int], n_games: int, eps: float, seed: int) -> dict:
    rng = random.Random(seed)
    parts = []
    for _ in range(n_games):
        teachers = [Teacher(deck, eps, rng), Teacher(deck, eps, rng)]
        winner = play(teachers, [deck, deck])
        for seat, t in enumerate(teachers):
            if t.samples:
                ret = np.full(len(t.samples), outcome(winner, seat), np.float32)
                parts.append(pack(t.samples, {"act": np.array(t.labels, np.int64), "ret": ret}))
    return merge(parts)


def collect_replays(paths: list[str], team: str) -> tuple[dict | None, list[int]]:
    """Labelled decisions of `team` from Kaggle replay files, plus the deck they played.

    A replay stores, for every step, each player's observation and the action they
    then took, which is exactly the (state, choice) pair imitation needs.
    """
    import json

    parts, deck = [], []
    for path in paths:
        with open(path) as f:
            rep = json.load(f)
        names = rep["info"]["TeamNames"]
        if team not in names or names[0] == names[1]:
            continue
        seat = names.index(team)
        steps = rep["steps"]
        this_deck = steps[1][seat]["action"]
        if not isinstance(this_deck, list) or len(this_deck) != 60:
            continue
        deck = this_deck
        h = HeuristicAgent(deck)
        samples, labels = [], []
        for i in range(1, len(steps) - 1):
            cur = steps[i][seat]
            obs = cur["observation"]
            picks = steps[i + 1][seat]["action"]
            sel = obs.get("select")
            if cur["status"] != "ACTIVE" or not sel or not isinstance(picks, list):
                continue
            k = len(sel["option"])
            if not (sel["minCount"] <= len(picks) <= sel["maxCount"]) or any(not (0 <= a < k) for a in picks):
                continue
            x, y = label_substeps(h, obs, picks)
            samples += x
            labels += y
        if samples:
            ret = np.full(len(samples), float(rep["rewards"][seat] or 0), np.float32)
            parts.append(pack(samples, {"act": np.array(labels, np.int64), "ret": ret}))
    return (merge(parts) if parts else None), deck


# ------------------------------------------------------------------ PPO data
def _load(state_bytes: bytes) -> PolicyNet:
    model = PolicyNet()
    model.load_state_dict(torch.load(io.BytesIO(state_bytes), map_location="cpu"))
    return model.eval()


def _finish(agent: NeuralAgent, result: float, gamma: float, lam: float) -> dict | None:
    """Rewards, advantages (GAE) and returns for one player's decisions in one game."""
    traj = agent.traj
    agent.traj = []
    if not traj:
        return None
    n = len(traj)
    val = np.array([t["val"] for t in traj], np.float32)
    phi = np.array([t["phi"] for t in traj], np.float32)
    # potential-based shaping: the sum of rewards is still exactly the game result
    rew = np.append(phi[1:] - phi[:-1], result - phi[-1]).astype(np.float32)
    adv = np.zeros(n, np.float32)
    last = 0.0
    for t in reversed(range(n)):
        next_val = val[t + 1] if t + 1 < n else 0.0
        delta = rew[t] + gamma * next_val - val[t]
        last = delta + gamma * lam * last
        adv[t] = last
    extra = {"act": np.array([t["act"] for t in traj], np.int64),
             "logp": np.array([t["logp"] for t in traj], np.float32),
             "val": val, "adv": adv, "ret": adv + val}
    return pack(traj, extra)


def collect_ppo(deck: list[int], state: bytes, opponent, n_games: int, seed: int,
                gamma: float = 1.0, lam: float = 0.95) -> tuple[dict | None, list[float]]:
    """Play `n_games` with the current policy sampling its moves.

    `opponent` is "self" (both seats learn), "heuristic", or the saved weights of an
    older policy. Returns (decisions, results from the learner's side).
    """
    torch.manual_seed(seed)
    model = _load(state)
    parts, results = [], []
    for i in range(n_games):
        learner = NeuralAgent(deck, model=model, greedy=False, record=True)
        if opponent == "self":
            other = NeuralAgent(deck, model=model, greedy=False, record=True)
        elif opponent == "heuristic":
            other = HeuristicAgent(deck)
        else:
            other = NeuralAgent(deck, model=_load(opponent), greedy=False)
        seat = i % 2
        agents = [other, learner] if seat else [learner, other]
        winner = play(agents, [deck, deck])
        results.append(outcome(winner, seat))
        for s, a in enumerate(agents):
            if getattr(a, "record", False):
                part = _finish(a, outcome(winner, s), gamma, lam)
                if part:
                    parts.append(part)
    return (merge(parts) if parts else None), results


def evaluate(deck: list[int], state: bytes, n_games: int, seed: int) -> list[float]:
    """Greedy policy against the heuristic; results from the policy's side."""
    torch.manual_seed(seed)
    model = _load(state)
    results = []
    for i in range(n_games):
        agents = [NeuralAgent(deck, model=model), HeuristicAgent(deck)]
        seat = i % 2
        if seat:
            agents.reverse()
        results.append(outcome(play(agents, [deck, deck]), seat))
    return results
