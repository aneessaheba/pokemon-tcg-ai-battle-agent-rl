# Pokémon TCG AI Battle Agent

Agents for The Pokémon Company's [PTCG AI Battle Challenge](https://www.kaggle.com/competitions/the-pokemon-company-ptcg-ai-battle-challenge-playground) on Kaggle: a two-player, hidden-information card game where an agent is given the game state and a list of legal options each decision and returns the options it picks.

The project builds up in stages, measuring each one against the last:

| Stage | Agent | Status |
|---|---|---|
| 1 | Rule-based baseline (`heuristic`) | Done |
| 2 | Local arena with confidence intervals | Done |
| 3 | PPO self-play agent with action masking | Planned |
| 4 | Comparison write-up and ladder results | Planned |

## Results so far

Local arena, best-of-3 matches, seats swapped every other match, both sides on the sample Mega Abomasnow ex deck.

| A | B | Matches | A's score | 95% interval |
|---|---|---|---|---|
| heuristic | random | 300 | 0.997 | 0.981 – 0.999 |
| heuristic | heuristic | 300 | 0.457 | 0.401 – 0.513 |

The mirror match is the harness check: its interval contains 0.5, as it should.

## Setup

Requires Python 3.11+ and a Kaggle account that has joined the competition.

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python kaggle-environments kaggle six pytest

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
```

`build_submission.py` writes `submissions/<name>/submission.tar.gz`, then unpacks it into an empty folder and plays a full match from there, so a broken package fails locally instead of on the ladder.

## Layout

- `ptcg/agents/heuristic.py`: the rule-based agent. It scores every legal option and takes the best; nothing is tuned to one deck.
- `ptcg/agents/random_agent.py`: uniform random baseline.
- `ptcg/arena.py`: match runner on Kaggle's own `cabt` environment, with Wilson 95% intervals and counts of illegal moves and internal errors.
- `ptcg/cards.py`, `ptcg/consts.py`: card database access and the engine's integer codes.
- `scripts/`: command-line entry points.

## Credits and licence notes

The game engine, card data and sample submission belong to Pokémon/Nintendo/Creatures/GAME FREAK and are licensed for competition use only; they are deliberately excluded from this repository (`cg/`, `data/`, `submissions/`).

Design references: [kapitan05/ptcg-rl](https://github.com/kapitan05/ptcg-rl) (imitation → Transformer → PPO pipeline) and [Makkkelyie/pokemon-tcg-ai](https://github.com/Makkkelyie/pokemon-tcg-ai) (local match harness and submission packaging).
