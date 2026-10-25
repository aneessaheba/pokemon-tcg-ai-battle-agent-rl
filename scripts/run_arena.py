"""Play agent A against agent B locally.

Example:
    python scripts/run_arena.py --a heuristic --b random -n 200 --procs 6
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ptcg.arena import AgentSpec, run  # noqa: E402


