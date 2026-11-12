"""Game playing for training: imitation data, PPO rollouts and quick evaluation.

Everything here runs inside worker processes. Decisions come back as "ragged"
arrays: option rows of all decisions are concatenated, with a count per decision.
"""
import io
import random

import numpy as np
import torch

