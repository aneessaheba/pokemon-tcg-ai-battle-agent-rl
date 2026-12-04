"""Training loops: imitation of the heuristic, then PPO self-play."""
import csv
import glob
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
def equivalent_rows(b: dict) -> torch.Tensor:
    """Rows indistinguishable from the labelled one (e.g. two copies of a card in hand).

    Which copy the teacher clicked is arbitrary, so imitation treats them all as correct.
    """
    idx = b["act"].view(-1, 1, 1)
    same_f = (b["opt_f"] == b["opt_f"].gather(1, idx.expand(-1, 1, b["opt_f"].shape[2]))).all(-1)
    same_id = (b["opt_ids"] == b["opt_ids"].gather(1, idx.expand(-1, 1, b["opt_ids"].shape[2]))).all(-1)
    return same_f & same_id & b["mask"]


def imitation_loss(logits: torch.Tensor, b: dict) -> torch.Tensor:
    logp = torch.log_softmax(logits, -1)
    return -torch.logsumexp(logp.masked_fill(~equivalent_rows(b), float("-inf")), -1).mean()


@dataclass
class BCConfig:
    deck: str = "decks/sample.csv"
    replays: str = ""              # folder of Kaggle replays; if set, imitate `team` instead of the heuristic
    team: str = ""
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
    with get_context("spawn").Pool(cfg.procs) as pool:
        t0 = time.time()
        if cfg.replays:
            files = sorted(glob.glob(os.path.join(cfg.replays, "*.json")))
            out = pool.starmap(rollout.collect_replays, [(files[i::cfg.procs], cfg.team) for i in range(cfg.procs)])
            data = rollout.merge([d for d, _ in out if d is not None])
            deck = next(dk for _, dk in out if dk)
            with open(cfg.deck, "w") as f:  # the deck the imitated team played
                f.write("\n".join(map(str, deck)) + "\n")
            source, teacher = f"{len(files)} replays of {cfg.team}", cfg.team
        else:
            deck = load_deck(cfg.deck)
            jobs = [(deck, c, cfg.eps, cfg.seed + i) for i, c in enumerate(split(cfg.games, cfg.procs))]
            data = rollout.merge(pool.starmap(rollout.collect_imitation, jobs))
            source, teacher = f"{cfg.games} heuristic games", "heuristic"
        n = len(data["act"])
        print(f"imitation data: {n} decisions from {source} in {time.time() - t0:.0f}s", flush=True)

        rng = np.random.default_rng(cfg.seed)
        # hold out the last 5% (whole games the model never trains on)
        held, train = np.arange(n - n // 20, n), np.arange(n - n // 20)
        model = PolicyNet()
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        for epoch in range(cfg.epochs):
            model.train()
            rng.shuffle(train)
            for i in range(0, len(train), cfg.batch):
                b = to_tensors(rollout.minibatch(data, train[i:i + cfg.batch]))
                logits, value = model(b)
                loss = imitation_loss(logits, b) + cfg.value_coef * F.mse_loss(value, b["ret"])
                opt.zero_grad()
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                b = to_tensors(rollout.minibatch(data, held))
                logits, _ = model(b)
                acc = equivalent_rows(b).gather(1, logits.argmax(-1, keepdim=True)).float().mean().item()
            print(f"epoch {epoch + 1}/{cfg.epochs}: held-out agreement with {teacher} {acc:.3f}", flush=True)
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


def ppo_update(model: PolicyNet, opt, data: dict, cfg: PPOConfig, rng) -> dict:
    n = len(data["act"])
    adv = data["adv"]
    data = {**data, "adv": (adv - adv.mean()) / (adv.std() + 1e-8)}
    stats = {"policy": 0.0, "value": 0.0, "entropy": 0.0, "clipped": 0.0}
    steps = 0
    model.train()
    for _ in range(cfg.epochs):
        order = rng.permutation(n)
        for i in range(0, n, cfg.batch):
            b = to_tensors(rollout.minibatch(data, order[i:i + cfg.batch]))
            logits, value = model(b)
            logp_all = torch.log_softmax(logits, -1)
            logp = logp_all.gather(1, b["act"].unsqueeze(1)).squeeze(1)
            ratio = torch.exp(logp - b["logp"])
            surr = torch.min(ratio * b["adv"], ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * b["adv"])
            probs = logp_all.exp()
            entropy = -(probs * logp_all.masked_fill(~b["mask"], 0.0)).sum(-1).mean()
            v_loss = F.mse_loss(value, b["ret"])
            loss = -surr.mean() + cfg.value_coef * v_loss - cfg.entropy_coef * entropy
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            opt.step()
            stats["policy"] += -surr.mean().item()
            stats["value"] += v_loss.item()
            stats["entropy"] += entropy.item()
            stats["clipped"] += ((ratio - 1).abs() > cfg.clip).float().mean().item()
            steps += 1
    model.eval()
    return {k: v / steps for k, v in stats.items()}


def train_ppo(cfg: PPOConfig) -> PolicyNet:
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    pyrng = random.Random(cfg.seed)
    deck = load_deck(cfg.deck)
    model = PolicyNet()
    if cfg.init:
        model.load_state_dict(torch.load(cfg.init, map_location="cpu"))
    model.eval()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    snapshots: list[bytes] = [state_bytes(model)]
    for path in (cfg.out, cfg.log):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fields = ["iter", "games", "decisions", "vs_self", "vs_heuristic_train", "vs_past", "policy", "value",
              "entropy", "clipped", "eval_score", "eval_lo", "eval_hi", "seconds"]
    best = -1.0
    t_start = time.time()
    print("config:", asdict(cfg), flush=True)

    with get_context("spawn").Pool(cfg.procs) as pool, open(cfg.log, "w", newline="") as f:
        log = csv.DictWriter(f, fieldnames=fields)
        log.writeheader()
        s, lo, hi = eval_vs_heuristic(pool, deck, model, cfg.eval_games, cfg.procs, cfg.seed + 10_000)
        print(f"iter 0: greedy vs heuristic {s:.3f} [{lo:.3f}, {hi:.3f}]", flush=True)
        log.writerow({"iter": 0, "eval_score": s, "eval_lo": lo, "eval_hi": hi, "seconds": 0})
        best = s
        torch.save(model.state_dict(), cfg.out)

        for it in range(1, cfg.iters + 1):
            sb = state_bytes(model)
            n_h = round(cfg.games * cfg.frac_heuristic)
            n_p = round(cfg.games * cfg.frac_past)
            plan = [("self", cfg.games - n_h - n_p), ("heuristic", n_h), ("past", n_p)]
            jobs, kinds = [], []
            for kind, total in plan:
                for c in split(total, max(1, round(cfg.procs * total / cfg.games))):
                    opp = pyrng.choice(snapshots) if kind == "past" else kind
                    jobs.append((deck, sb, opp, c, pyrng.randrange(1 << 30), cfg.gamma, cfg.lam))
                    kinds.append(kind)
            out = pool.starmap(rollout.collect_ppo, jobs)
            data = rollout.merge([d for d, _ in out if d is not None])
            res = {k: [r for (_, rs), kk in zip(out, kinds) if kk == k for r in rs] for k in ("self", "heuristic", "past")}
            stats = ppo_update(model, opt, data, cfg, rng)

            row = {"iter": it, "games": cfg.games, "decisions": len(data["act"]),
                   "vs_self": score(res["self"])[0] if res["self"] else "",
                   "vs_heuristic_train": score(res["heuristic"])[0] if res["heuristic"] else "",
                   "vs_past": score(res["past"])[0] if res["past"] else "",
                   **stats, "seconds": round(time.time() - t_start)}
            msg = (f"iter {it}: {row['decisions']} decisions | sampled vs heuristic {row['vs_heuristic_train'] or 0:.3f} "
                   f"vs past {row['vs_past'] or 0:.3f} | entropy {stats['entropy']:.3f} value loss {stats['value']:.3f}")
            if it % cfg.snapshot_every == 0:
                snapshots.append(state_bytes(model))
                snapshots[:] = snapshots[-cfg.max_snapshots:]
            if it % cfg.eval_every == 0 or it == cfg.iters:
                s, lo, hi = eval_vs_heuristic(pool, deck, model, cfg.eval_games, cfg.procs, cfg.seed + 10_000 + it)
                row.update(eval_score=s, eval_lo=lo, eval_hi=hi)
                msg += f" | greedy vs heuristic {s:.3f} [{lo:.3f}, {hi:.3f}]"
                torch.save(model.state_dict(), cfg.out.replace(".pt", "_last.pt"))
                if s > best:
                    best = s
                    torch.save(model.state_dict(), cfg.out)
                    msg += " (best, saved)"
            log.writerow(row)
            f.flush()
            print(msg + f" | {row['seconds']}s", flush=True)
    print(f"best greedy score vs heuristic during training: {best:.3f} -> {cfg.out}")
    return model
