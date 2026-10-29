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


@pytest.mark.parametrize("cost,have,expected", [
    ([3, 3, 0], [3, 3, 3], 0),
    ([3, 3, 0], [3], 2),
    ([3, 3], [1, 1], 2),      # wrong type does not pay a typed cost
    ([0, 0], [1], 1),         # any type pays colorless
    ([3], [10], 0),           # rainbow pays anything
    ([], [], 0),
])
def test_missing_energy(cost, have, expected):
    assert missing_energy(cost, have) == expected


def test_wilson_interval_contains_estimate():
    lo, hi = wilson(60, 100)
    assert lo < 0.6 < hi and 0.49 < lo and hi < 0.70


def test_deck_selection_returns_the_deck():
    deck = load_deck(DECK)
    for name in ("random", "heuristic"):
        assert make_agent(name, deck)({"select": None}) == deck


def test_heuristic_plays_legally_and_beats_random():
    res = play_matches(AgentSpec("heuristic", DECK), AgentSpec("random", DECK), n=30, bo=1)
    assert res.errors_a == 0 and res.errors_b == 0
    assert res.fallbacks_a == 0
    assert res.wins >= 24
