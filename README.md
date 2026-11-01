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

