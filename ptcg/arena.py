"""Local arena: play two agents against each other and report a win rate with a confidence interval.

Matches run through kaggle_environments' own `cabt` environment, so the rules,
best-of-N handling and error handling match the ladder. Seats are swapped every
other match. The engine keeps one battle per process, so parallelism is by process.
"""
import math
import time
from dataclasses import dataclass, field
from multiprocessing import get_context


@dataclass
class AgentSpec:
    name: str
    deck_path: str
    kwargs: dict = field(default_factory=dict)

    def build(self):
        from .agents import make_agent
        from .cards import load_deck

        return make_agent(self.name, load_deck(self.deck_path), **self.kwargs)


@dataclass
class Result:
    wins: int = 0
    losses: int = 0
    draws: int = 0
    errors_a: int = 0  # matches A lost by crashing, timing out or playing illegally
    errors_b: int = 0
    fallbacks_a: int = 0  # times A's own code failed and it used its safe default
    fallbacks_b: int = 0
    seconds: float = 0.0

    @property
    def n(self) -> int:
        return self.wins + self.losses + self.draws

    @property
    def score(self) -> float:
        """A's match score: win = 1, draw = 0.5."""
        return (self.wins + 0.5 * self.draws) / self.n if self.n else float("nan")

    def interval(self, z: float = 1.96) -> tuple[float, float]:
        return wilson(self.wins + 0.5 * self.draws, self.n, z)

    def __add__(self, other: "Result") -> "Result":
        return Result(*(getattr(self, f) + getattr(other, f) for f in self.__dataclass_fields__))

