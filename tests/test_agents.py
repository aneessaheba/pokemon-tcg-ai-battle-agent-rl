import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ptcg.agents import make_agent  # noqa: E402
from ptcg.agents.heuristic import missing_energy  # noqa: E402
from ptcg.arena import AgentSpec, play_matches, wilson  # noqa: E402
from ptcg.cards import load_deck  # noqa: E402

DECK = os.path.join(ROOT, "decks", "sample.csv")


