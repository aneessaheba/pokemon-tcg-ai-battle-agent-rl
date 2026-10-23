from .heuristic import HeuristicAgent
from .random_agent import RandomAgent


def _neural(deck, **kwargs):
    from .neural import NeuralAgent  # imported lazily so torch is only needed for this agent

    return NeuralAgent(deck, **kwargs)


REGISTRY = {"random": RandomAgent, "heuristic": HeuristicAgent, "neural": _neural}


