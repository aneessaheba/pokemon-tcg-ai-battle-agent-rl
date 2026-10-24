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


