"""Play agent A against agent B locally.

Example:
    python scripts/run_arena.py --a heuristic --b random -n 200 --procs 6
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ptcg.arena import AgentSpec, run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", default="heuristic", help="agent A name")
    ap.add_argument("--b", default="random", help="agent B name")
    ap.add_argument("--deck-a", default="decks/sample.csv")
    ap.add_argument("--deck-b", default="decks/sample.csv")
    ap.add_argument("--weights-a", default="", help="network weights when A is 'neural'")
    ap.add_argument("--weights-b", default="", help="network weights when B is 'neural'")
    ap.add_argument("-n", type=int, default=100, help="number of matches")
    ap.add_argument("--bo", type=int, default=3, help="best-of (the ladder uses 3)")
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()

