from .heuristic import HeuristicAgent
from .random_agent import RandomAgent


def _neural(deck, **kwargs):
    from .neural import NeuralAgent  # imported lazily so torch is only needed for this agent

    return NeuralAgent(deck, **kwargs)


REGISTRY = {"random": RandomAgent, "heuristic": HeuristicAgent, "neural": _neural}


def make_agent(name: str, deck: list[int], **kwargs):
    """Build an agent: a callable taking the observation dict and returning option indices."""
    if name not in REGISTRY:
        raise KeyError(f"unknown agent {name!r}; choose from {sorted(REGISTRY)}")
    return REGISTRY[name](deck, **kwargs)
