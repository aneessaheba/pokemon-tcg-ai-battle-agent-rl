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


