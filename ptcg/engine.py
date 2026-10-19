"""Direct, fast access to the cabt engine for training (about 10 ms per random game).

The arena uses kaggle_environments so results match the ladder; training talks
to the library directly to avoid that overhead. One game is one best-of-1 battle.
"""
import ctypes
import json

