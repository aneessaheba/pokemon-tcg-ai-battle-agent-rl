"""Direct, fast access to the cabt engine for training (about 10 ms per random game).

The arena uses kaggle_environments so results match the ladder; training talks
to the library directly to avoid that overhead. One game is one best-of-1 battle.
"""
import ctypes
import json

MAX_STEPS = 3000  # safety cap; a game that long is scored as a draw


class Game:
    def __init__(self, deck0: list[int], deck1: list[int]):
        from cg.sim import lib

