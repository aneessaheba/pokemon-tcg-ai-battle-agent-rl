"""Plot evaluation score against the heuristic over PPO training, from the training logs.

    python scripts/plot_training.py            # -> docs/training_curves.png

Each run is a label followed by one or more log files; a second file continues the first.
"""
import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RUNS = [
    ("Imitation of baseline + PPO, run 1", ["outputs/ppo_log.csv"], "#9aa5b1"),
    ("Imitation of baseline + PPO, run 2", ["outputs/ppo2_log.csv"], "#5b7c99"),
    ("Imitation of top team + PPO", ["outputs/clone_ppo_log.csv", "outputs/clone_ppo2_log.csv"], "#d1495b"),
]


def read(paths: list[str]) -> tuple[list[int], list[float], list[float], list[float]]:
    xs, ys, lo, hi = [], [], [], []
    offset = 0
    for path in paths:
        if not os.path.exists(path):
            continue
        last = 0
        with open(path) as f:
            for row in csv.DictReader(f):
                last = int(row["iter"])
                if not row["eval_score"] or (offset and last == 0):
                    continue
                xs.append(offset + last)
                ys.append(float(row["eval_score"]))
                lo.append(float(row["eval_lo"]))
                hi.append(float(row["eval_hi"]))
        offset += last
    return xs, ys, lo, hi


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="docs/training_curves.png")
    args = ap.parse_args()

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=160)
    for label, paths, color in RUNS:
        xs, ys, lo, hi = read(paths)
        if not xs:
            continue
        ax.fill_between(xs, lo, hi, color=color, alpha=0.15, linewidth=0)
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=3.5, label=label)
    ax.axhline(0.5, color="#444", linewidth=0.8, linestyle="--")
    ax.plot([], [], color="#444", linewidth=0.8, linestyle="--", label="Level with the baseline")
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)
    ax.set_xlabel("PPO iteration (400 games each)")
    ax.set_ylabel("Score against the rule-based baseline")
    ax.set_title("Greedy policy against the baseline during training (400 games, 95% interval)",
                 fontsize=10, loc="left")
    ax.set_ylim(0.35, 0.95)
    ax.set_xlim(left=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
