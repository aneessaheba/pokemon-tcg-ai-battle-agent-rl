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


