# Pokémon TCG AI Battle Agent

Agents for The Pokémon Company's [PTCG AI Battle Challenge](https://www.kaggle.com/competitions/the-pokemon-company-ptcg-ai-battle-challenge-playground) on Kaggle: a two-player, hidden-information card game where an agent is given the game state and a list of legal options each decision and returns the options it picks.

The project builds up in stages, measuring each one against the last:

| Stage | Agent | Status |
|---|---|---|
| 1 | Rule-based baseline (`heuristic`) | Done |
| 2 | Local arena with confidence intervals | Done |
| 3 | Neural agent: imitation of the baseline, then PPO self-play | Done |
| 4 | Imitation of a top ladder team from public replays, then PPO | Done |
| 5 | Comparison and ladder results | Done |

## Results

![Score against the baseline during PPO training](docs/training_curves.png)

Starting PPO from an imitation of the top ladder team (red) keeps improving for about 200 iterations. Starting from an imitation of the project's own baseline (grey, blue) stalls just above level.

Local arena, best-of-3 matches, seats swapped every other match, both sides on the sample Mega Abomasnow ex deck.

| A | B | Matches | A's score | 95% interval |
|---|---|---|---|---|
| heuristic | random | 300 | 0.997 | 0.981 – 0.999 |
| heuristic | heuristic | 300 | 0.457 | 0.401 – 0.513 |
| neural, imitation only | heuristic | 600 | 0.478 | 0.439 – 0.518 |
| neural, PPO run 1 (lr 1e-4, 30% of games vs heuristic) | heuristic | 600 | 0.542 | 0.502 – 0.581 |
| neural, PPO run 2 (lr 3e-4, 50% of games vs heuristic) | heuristic | 600 | 0.588 | 0.549 – 0.627 |

The mirror match is the harness check: its interval contains 0.5, as it should.

### Learning from the top of the ladder

Kaggle replays record each player's observation and the choice they made. Training on 500 replays (83,052 decisions) of the top-ranked team, on that team's Mega Lucario ex deck, then fine-tuning with PPO:

| A (Lucario deck) | B | Matches | A's score | 95% interval |
|---|---|---|---|---|
| imitation of top team, 115 replays | heuristic, same deck | 600 games | 0.378 | 0.340 – 0.418 |
| imitation of top team, 500 replays | heuristic, same deck | 600 games | 0.540 | 0.500 – 0.579 |
| imitation + PPO (100 iterations) | heuristic, same deck | 600 | 0.812 | 0.778 – 0.841 |
| imitation + PPO (100 iterations) | heuristic, sample deck | 300 | 0.710 | 0.656 – 0.758 |
| imitation + PPO (250 iterations) | heuristic, same deck | 600 | 0.865 | 0.835 – 0.890 |
| imitation + PPO (250 iterations) | imitation + PPO (100 iterations) | 600 | 0.585 | 0.545 – 0.624 |

The imitation model agrees with the top team on about 68% of held-out decisions, counting interchangeable options (two copies of the same card) as the same choice. That is not enough to play well on its own, but it is a much better starting point for PPO than imitating the heuristic was: the score against the heuristic rose steadily through the first 100 iterations. A further 150 iterations, with more of the games played against itself and its own older versions, added a smaller gain and then levelled off.

A round-robin of eight top-team decks, all piloted by the heuristic (`scripts/deck_gauntlet.py`), showed that most of them do worse than the sample deck in its hands. The deck was not the bottleneck; the pilot was.

All of these numbers are relative to this project's own heuristic. They show the method improving, not ladder strength; the ladder is the outside check.

### On the ladder

Kaggle ladder ratings on 5 December 2026 (new agents start at 600; the top of the ladder is about 1550):

| Submission | Agent | Deck | Rating |
|---|---|---|---|
| `heuristic_v1` | rule-based baseline | sample | 277 |
| `ppo_v1` | imitation of baseline + PPO | sample | 336 |
| `heuristic_lucario` | rule-based baseline | Mega Lucario ex | 367 |
| `clone_ppo_v1` | imitation of top team + PPO, 100 iterations | Mega Lucario ex | 457 |

The ladder puts the agents in the same order as the local arena, so the local measurements point the right way. The absolute level is still low: every agent sits below the starting rating. Training only ever met this project's own baseline and copies of itself, and beating those 87% of the time says little about opponents that play a different, stronger game. The clear next step is a stronger and more varied set of training opponents.

### Notes on the first two stages

Imitation reproduces the baseline (97% agreement on held-out decisions) and plays level with it. PPO then adds a modest but real edge: run 2's interval sits clearly above 0.5. Each PPO row is the final model after 150 iterations of 400 games, not the best checkpoint, so the number is not inflated by picking a lucky evaluation. Gains flatten after about 50 iterations; both players use the same simple deck, where the draw decides many games.

## Setup

Requires Python 3.11+ and a Kaggle account that has joined the competition.

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python kaggle-environments kaggle six pytest torch numpy

# Competition files (engine bindings, card data, sample deck). Not redistributable, so not in this repo.
.venv/bin/kaggle competitions download -c the-pokemon-company-ptcg-ai-battle-challenge-playground -p data/raw
(cd data/raw && unzip -q *.zip)
cp -R data/raw/sample_submission/sample_submission/sample_submission/cg ./cg
mkdir -p decks && cp data/raw/sample_submission/sample_submission/sample_submission/deck.csv decks/sample.csv
```

## Usage

```bash
.venv/bin/python -m pytest                                              # tests
.venv/bin/python scripts/run_arena.py --a heuristic --b random -n 300   # measure A against B
.venv/bin/python scripts/build_submission.py --agent heuristic --name heuristic_v1

.venv/bin/python scripts/train.py bc                                    # imitate the baseline -> models/bc.pt
.venv/bin/python scripts/train.py ppo --lr 3e-4 --frac-heuristic 0.5    # PPO self-play -> models/ppo.pt
.venv/bin/python scripts/run_arena.py --a neural --weights-a models/ppo_last.pt --b heuristic -n 600

# imitate a ladder team from downloaded replays, then fine-tune
.venv/bin/python scripts/train.py bc --replays data/replays/expert --team <team name> --deck decks/expert.csv --epochs 30 --out models/clone.pt
.venv/bin/python scripts/train.py ppo --init models/clone.pt --deck decks/expert.csv --lr 3e-4 --frac-heuristic 0.5 --out models/clone_ppo.pt
.venv/bin/python scripts/deck_gauntlet.py decks/*.csv --games 200          # which deck does the heuristic pilot best?
.venv/bin/python scripts/plot_training.py                                  # training curves -> docs/training_curves.png
```

`build_submission.py` writes `submissions/<name>/submission.tar.gz`, then unpacks it into an empty folder and plays a full match from there, so a broken package fails locally instead of on the ladder.

## Layout

- `ptcg/agents/heuristic.py`: the rule-based agent. It scores every legal option and takes the best; nothing is tuned to one deck.
- `ptcg/agents/random_agent.py`: uniform random baseline.
- `ptcg/arena.py`: match runner on Kaggle's own `cabt` environment, with Wilson 95% intervals and counts of illegal moves and internal errors.
- `ptcg/agents/neural.py`: plays from the trained network.
- `ptcg/rl/features.py`: encodes a decision as a state plus one row per legal option. Multi-card choices are made one pick at a time with a "stop" row, so every decision is a single masked choice.
- `ptcg/rl/model.py`: policy and value network; each option is scored against the state embedding.
- `ptcg/rl/rollout.py`, `ptcg/rl/train.py`: imitation data, PPO rollouts with GAE, and the training loops.
- `ptcg/engine.py`: direct engine access for training (about 10 ms per game).
- `ptcg/cards.py`, `ptcg/consts.py`: card database access and the engine's integer codes.
- `scripts/`: command-line entry points.

## Licence note

The game engine, card data and sample submission belong to Pokémon/Nintendo/Creatures/GAME FREAK and are licensed for competition use only; they are deliberately excluded from this repository (`cg/`, `data/`, `submissions/`).
