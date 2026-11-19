"""Train the neural agent.

    python scripts/train.py bc                  # imitate the heuristic -> models/bc.pt
    python scripts/train.py ppo --iters 100     # PPO self-play from models/bc.pt -> models/ppo.pt

Every setting of the chosen stage is available as a flag, e.g. --games 300 --lr 1e-4.
"""
import argparse
import dataclasses
import os
import sys

