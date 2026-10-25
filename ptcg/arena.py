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

    def summary(self) -> str:
        lo, hi = self.interval()
        return (f"A {self.wins}W {self.losses}L {self.draws}D of {self.n} | score {self.score:.3f} "
                f"[95% CI {lo:.3f}, {hi:.3f}] | errors A/B {self.errors_a}/{self.errors_b} "
                f"| fallbacks A/B {self.fallbacks_a}/{self.fallbacks_b} | {self.seconds:.0f}s")


def wilson(successes: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def play_matches(a: AgentSpec, b: AgentSpec, n: int, bo: int = 3, first_swapped: bool = False) -> Result:
    """Play `n` matches in this process."""
    from kaggle_environments import make

    res = Result()
    t0 = time.time()
    agent_a, agent_b = a.build(), b.build()
    for i in range(n):
        swapped = (i % 2 == 1) != first_swapped
        env = make("cabt", configuration={"bo": bo})
        env.run([agent_b, agent_a] if swapped else [agent_a, agent_b])
        last = env.steps[-1]
        sa, sb = (last[1], last[0]) if swapped else (last[0], last[1])
        ra, rb = sa.reward or 0, sb.reward or 0
        if ra > rb:
            res.wins += 1
        elif ra < rb:
            res.losses += 1
        else:
            res.draws += 1
        res.errors_a += sa.status != "DONE"
        res.errors_b += sb.status != "DONE"
    res.fallbacks_a = getattr(agent_a, "fallbacks", 0)
    res.fallbacks_b = getattr(agent_b, "fallbacks", 0)
    res.seconds = time.time() - t0
    return res


def _worker(args) -> Result:
    return play_matches(*args)


def run(a: AgentSpec, b: AgentSpec, n: int, bo: int = 3, procs: int = 1) -> Result:
    """Play `n` matches of A vs B, split over `procs` processes."""
    t0 = time.time()
    if procs <= 1:
        total = play_matches(a, b, n, bo)
    else:
        chunks = [n // procs + (i < n % procs) for i in range(procs)]
        # alternate which seat each chunk starts in so odd chunk sizes stay balanced
        jobs = [(a, b, c, bo, i % 2 == 1) for i, c in enumerate(chunks) if c]
        with get_context("spawn").Pool(len(jobs)) as pool:
            total = Result()
            for r in pool.imap_unordered(_worker, jobs):
                total = total + r
    total.seconds = time.time() - t0
    return total
