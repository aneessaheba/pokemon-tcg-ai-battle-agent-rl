"""Train the neural agent.

    python scripts/train.py bc                  # imitate the heuristic -> models/bc.pt
    python scripts/train.py ppo --iters 100     # PPO self-play from models/bc.pt -> models/ppo.pt

Every setting of the chosen stage is available as a flag, e.g. --games 300 --lr 1e-4.
"""
import argparse
import dataclasses
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ptcg.rl.train import BCConfig, PPOConfig, train_bc, train_ppo  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for name, cfg_cls in (("bc", BCConfig), ("ppo", PPOConfig)):
        p = sub.add_parser(name)
        for f in dataclasses.fields(cfg_cls):
            p.add_argument(f"--{f.name.replace('_', '-')}", type=type(f.default), default=f.default)
    args = vars(ap.parse_args())
    stage = args.pop("stage")
    if stage == "bc":
        train_bc(BCConfig(**args))
    else:
        train_ppo(PPOConfig(**args))


if __name__ == "__main__":
    main()
