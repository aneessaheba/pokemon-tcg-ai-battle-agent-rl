"""Training loops: imitation of the heuristic, then PPO self-play."""
import csv
import io
import os
import random
import time
from dataclasses import asdict, dataclass
from multiprocessing import get_context

import numpy as np
import torch
import torch.nn.functional as F

from ..arena import wilson
from ..cards import load_deck
from . import rollout
from .model import PolicyNet, to_tensors


def state_bytes(model: PolicyNet) -> bytes:
    buf = io.BytesIO()
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, buf)
    return buf.getvalue()


def split(n: int, parts: int) -> list[int]:
    return [c for c in (n // parts + (i < n % parts) for i in range(parts)) if c]


def score(results: list[float]) -> tuple[float, float, float]:
    """Match score (win 1, draw 0.5) with a Wilson 95% interval."""
    n = len(results)
    s = sum((r + 1) / 2 for r in results)
    lo, hi = wilson(s, n)
    return s / n, lo, hi


def eval_vs_heuristic(pool, deck, model, n_games: int, procs: int, seed: int):
    sb = state_bytes(model)
    jobs = [(deck, sb, c, seed + i) for i, c in enumerate(split(n_games, procs))]
    return score([r for part in pool.starmap(rollout.evaluate, jobs) for r in part])


# ------------------------------------------------------------------ imitation
@dataclass
class BCConfig:
    deck: str = "decks/sample.csv"
    games: int = 4000
    eps: float = 0.1
    epochs: int = 8
    batch: int = 1024
    lr: float = 1e-3
    value_coef: float = 0.5
    eval_games: int = 400
    procs: int = 6
    seed: int = 0
    out: str = "models/bc.pt"


def train_bc(cfg: BCConfig) -> PolicyNet:
    torch.manual_seed(cfg.seed)
    deck = load_deck(cfg.deck)
    with get_context("spawn").Pool(cfg.procs) as pool:
        t0 = time.time()
        jobs = [(deck, c, cfg.eps, cfg.seed + i) for i, c in enumerate(split(cfg.games, cfg.procs))]
        data = rollout.merge(pool.starmap(rollout.collect_imitation, jobs))
        n = len(data["act"])
        print(f"imitation data: {n} decisions from {cfg.games} games in {time.time() - t0:.0f}s", flush=True)

        rng = np.random.default_rng(cfg.seed)
        order = rng.permutation(n)
        held, train = order[: n // 20], order[n // 20:]
        model = PolicyNet()
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        for epoch in range(cfg.epochs):
            model.train()
            rng.shuffle(train)
            for i in range(0, len(train), cfg.batch):
                b = to_tensors(rollout.minibatch(data, train[i:i + cfg.batch]))
                logits, value = model(b)
                loss = F.cross_entropy(logits, b["act"]) + cfg.value_coef * F.mse_loss(value, b["ret"])
                opt.zero_grad()
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                b = to_tensors(rollout.minibatch(data, held))
                logits, _ = model(b)
                acc = (logits.argmax(-1) == b["act"]).float().mean().item()
            print(f"epoch {epoch + 1}/{cfg.epochs}: held-out agreement with heuristic {acc:.3f}", flush=True)
        s, lo, hi = eval_vs_heuristic(pool, deck, model, cfg.eval_games, cfg.procs, cfg.seed + 1000)
        print(f"imitation policy vs heuristic over {cfg.eval_games} games: {s:.3f} [95% CI {lo:.3f}, {hi:.3f}]")
    os.makedirs(os.path.dirname(cfg.out) or ".", exist_ok=True)
    torch.save(model.state_dict(), cfg.out)
    print(f"saved {cfg.out}")
    return model


# ------------------------------------------------------------------------ PPO
@dataclass
class PPOConfig:
    deck: str = "decks/sample.csv"
    init: str = "models/bc.pt"     # starting weights; "" trains from scratch
    iters: int = 100
    games: int = 300               # games per iteration
    frac_heuristic: float = 0.3    # share of games against the heuristic
    frac_past: float = 0.2         # share against older versions of the policy
    snapshot_every: int = 10
    max_snapshots: int = 8
    epochs: int = 3
    batch: int = 2048
    lr: float = 1e-4
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    gamma: float = 1.0
    lam: float = 0.95
    max_grad_norm: float = 0.5
    eval_every: int = 10
    eval_games: int = 400
    procs: int = 6
    seed: int = 0
    out: str = "models/ppo.pt"
    log: str = "outputs/ppo_log.csv"


