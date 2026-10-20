import random


class RandomAgent:
    """Picks uniformly among the legal options."""

    def __init__(self, deck: list[int], seed: int | None = None):
        self.deck = list(deck)
        self.rng = random.Random(seed)

