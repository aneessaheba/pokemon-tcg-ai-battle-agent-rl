import random


class RandomAgent:
    """Picks uniformly among the legal options."""

    def __init__(self, deck: list[int], seed: int | None = None):
        self.deck = list(deck)
        self.rng = random.Random(seed)

    def __call__(self, obs: dict, config=None) -> list[int]:
        sel = obs["select"]
        if sel is None:
            return list(self.deck)
        n = self.rng.randint(sel["minCount"], sel["maxCount"])
        return self.rng.sample(range(len(sel["option"])), n)
