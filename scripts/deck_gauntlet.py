"""Round-robin between decks, all piloted by the same agent, to see which deck that agent plays best.

    python scripts/deck_gauntlet.py decks/*.csv --games 200
"""
import argparse
import itertools
import os
import sys
from multiprocessing import get_context

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ptcg.arena import wilson  # noqa: E402


def pairing(args) -> tuple[str, str, int, int, int]:
    path_a, path_b, n = args
    from ptcg.agents.heuristic import HeuristicAgent
    from ptcg.cards import load_deck
    from ptcg.rl.rollout import play

    da, db = load_deck(path_a), load_deck(path_b)
    wins = losses = 0
    for i in range(n):
        if i % 2:
            w = play([HeuristicAgent(db), HeuristicAgent(da)], [db, da])
            wins += w == 1
            losses += w == 0
        else:
            w = play([HeuristicAgent(da), HeuristicAgent(db)], [da, db])
            wins += w == 0
            losses += w == 1
    return path_a, path_b, wins, losses, n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("decks", nargs="+")
    ap.add_argument("--games", type=int, default=200, help="games per pairing")
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()

    name = lambda p: os.path.splitext(os.path.basename(p))[0]  # noqa: E731
    jobs = [(a, b, args.games) for a, b in itertools.combinations(args.decks, 2)]
    score = {d: [0.0, 0] for d in args.decks}
    table = {}
    with get_context("spawn").Pool(args.procs) as pool:
        for a, b, w, l, n in pool.imap_unordered(pairing, jobs):
            sa = (w + 0.5 * (n - w - l)) / n
            table[(a, b)], table[(b, a)] = sa, 1 - sa
            for d, s in ((a, sa), (b, 1 - sa)):
                score[d][0] += s * n
                score[d][1] += n
    order = sorted(args.decks, key=lambda d: -score[d][0] / score[d][1])
    print(f"{'deck':28s} score  95% interval    " + " ".join(f"{name(d)[:6]:>6s}" for d in order))
    for d in order:
        s, n = score[d]
        lo, hi = wilson(s, n)
        cells = " ".join("   -- " if o == d else f"{table[(d, o)]:6.2f}" for o in order)
        print(f"{name(d)[:28]:28s} {s / n:.3f}  [{lo:.3f}, {hi:.3f}]  {cells}")


if __name__ == "__main__":
    main()
