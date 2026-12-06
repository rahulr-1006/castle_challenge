# Castle Challenge

Game theory plus live measurement for Sequoia's No Limit Castle Challenge, a Colonel Blotto
tournament with about 6,000 entries. Final result: **#70 in Game 1** (score 9.25 vs. 9.29 for #1).

This was a team effort by Jay Katyan and Rahul Ramakrishnan.

## Results

| | Peak on the live board | Final rank | Final score | Final #1 score |
|---|---|---|---|---|
| **Game 1** (head to head) | **#16** | **#70** | 9.25 | 9.29 |
| **Game 2** (4-player groups) | **#160** | **#638** (team) | 5.19 (team) | 5.66 |

<p>
  <img src="docs/img/final_game1_rank70.png" alt="Final Game 1 card: #70, score 9.25" width="49%">
  <img src="docs/img/final_game2_rank638_team.png" alt="Final Game 2 card: #638, score 5.19" width="49%">
</p>

- **Game 1 held up.** The final split (4-7-35-47-7) finished 0.04 points below #1. It peaked at #16
  on the live board and slipped to #70 as late entries arrived.
- **Game 2 didn't.** The final pick (16-2-2-2-78) scored 5.62-5.70 on the live board but 5.18 in
  final scoring. Game 2 scores depend on random groupings and the final field, so live-board
  measurements didn't carry over. Our best Game 2 finish was Jay's entry at #638.

## The problem

Split 100 soldiers across five castles worth 1-5 points (15 total).

- **Game 1:** play head to head against every other entry. More soldiers wins a castle, ties split
  it. Score = average points per matchup.
- **Game 2:** random groups of four. Most soldiers takes each castle, players are ranked by points
  and paid 9 / 4 / 2 / 0.

There are 4,598,126 legal splits, and the best one depends entirely on what everyone else plays.

## Approach

**Phase 1: model the field (blind).** Game 1 score separates by castle, so the exact best response
to any assumed field is a five-castle knapsack, and every legal split can be scored.

- Built 180 candidate "worlds" from player models: habit players (round numbers), cognitive
  hierarchy (level-k), logit-noise players, and a fictitious-play equilibrium.
- Chose a split under uncertainty with Bayes, minimax-regret and maximin rules. Bayes picked
  8-17-30-44-1 (concede castle 5).
- For Game 2 (no closed form), used fictitious play with a search-based best response.

This got the shape right but missed by about 0.6 points: the real field bunches on exact numbers
that a smooth model can't see.

**Phase 2: measure the field.** The public leaderboard exposed every entry's score (not split) as
JSON, refreshed every 15-45 minutes.

- **Scraper** polled it every 5 minutes and stored snapshots.
- **Anchors:** entries whose split was known (published online, or our own test entries) give exact
  (split, score) pairs. Each world is refit to match them by exponential tilting (minimum-KL
  reweighting), then weighted by leave-one-out error.
- **Ensemble ranking:** candidates are scored across 12 fitted worlds and 300 scenarios of hidden late
  entrants.
- **One-soldier test entries:** because Game 1 is separable, a test entry one soldier away from a
  measured split measures that move exactly, with no model. Each test was also a real candidate,
  one step from the best measured split. This found 4-7-35-47-7.
- **Validation:** `live/validate.py` runs every method on synthetic leaderboards with a known field.
  The ensemble beat the simple baselines (median rank 161 vs. 241-368) but trailed the oracle (34),
  which is why final picks came from measurements rather than the model.

**After the deadline:** built a Bayesian posterior over *other* entries' splits from their scores
alone (`live/infer_splits.py`). An honest negative result: confidence is well calibrated, but the
field model is about 60x too coarse to name exact splits.

Full details, math, and every measured effect: **[docs/writeup.md](docs/writeup.md)**.
A log of every method, kept or dropped: [docs/everything_we_tried.md](docs/everything_we_tried.md).

## Takeaways

- Measure instead of model when the scoring allows it. Separable scoring turns each one-soldier test
  into an exact measurement.
- Use the model to choose the next test, not to make the final pick.
- Agreement inside an ensemble isn't evidence. All 12 worlds agreed and were wrong.
- A live-board edge only carries over if scoring is deterministic: Game 1's mostly did, Game 2's
  didn't.

## Run it

Requires Python 3 with numpy, pandas, matplotlib and pytest.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q                              # 87 tests
.venv/bin/python -m sim.experiments                        # phase 1 study -> results/simulation/
.venv/bin/python -m sim.experiments --quick                # fast smoke test
.venv/bin/python -m live.validate --trials 12              # synthetic validation -> results/live/validation.csv
.venv/bin/python -m live.scrape_leaderboard --once         # one snapshot -> data/snapshots/
.venv/bin/python -m live.strategy --once                   # needs data/anchors.csv
.venv/bin/python -m live.infer_splits --validate --infer   # ~30 min; needs data/anchors.csv
```

`data/` is gitignored. Raw snapshots contain thousands of students' names, and
`data/anchors.csv` (columns `board_id,game,label,alloc,source`) ties splits to named entries, so only
aggregates are published. The live commands need that local data; the tests, phase 1 study and
validation run from a clean clone.

## Repo layout

```
sim/                    offline study
  castles.py            rules, exact Game 1 best response, Game 2 payouts and search, player models
  experiments.py        the 180-world simulation study (phase 1)
live/                   leaderboard pipeline
  scrape_leaderboard.py snapshots of the public leaderboard JSON
  anchors.py            known splits matched to board entries
  board_fit.py          prior library of player types, exponential tilting to anchors
  robust.py             ensemble of worlds, late-entrant scenarios, candidate ranking
  newcomers.py          newcomer behavior from anchor score changes
  probes.py             model-free comparisons between test entries
  strategy.py           runs the pipeline on the newest snapshot
  game2.py              Game 2 anchor averaging and mixture fit
  validate.py           synthetic-leaderboard validation
  infer_splits.py       posterior over other entries' splits (after the deadline)
tests/                  pytest suite
docs/                   writeup.md (full write-up), everything_we_tried.md (method log)
  img/                  final leaderboard cards
results/simulation/     phase 1 outputs (baseline/ holds a more skeptical prior)
results/live/           measured splits and validation results
```

## What's next

- **Use cluster size as evidence.** The split-inference model ignores how many entries share an exact
  score. A large exact tie is almost certainly a copied chatbot or round-number split, which would
  sharpen reads on mid-board clusters.
- **Game 2 robustness.** Live-board gains didn't survive final scoring. The next step is choosing
  Game 2 splits against a distribution of final fields and groupings, rather than the live pool.

## Credits

Public splits and data used as anchors or populations:

- [blobberus/CASTLE](https://github.com/blobberus/CASTLE): chatbot answers to the prompt
- [AdenNowell/Allocation-Study-Sequoia](https://github.com/AdenNowell/Allocation-Study-Sequoia)
- [HaykGar/CastleChallengeCitadel](https://github.com/HaykGar/CastleChallengeCitadel)
- [lachlanspangler/CastleChallenge](https://github.com/lachlanspangler/CastleChallenge)
- [nischalon10/poker-bot-tournament](https://github.com/nischalon10/poker-bot-tournament)
- [qbeka/No-Limit-a-bot-building-tournament-simulations](https://github.com/qbeka/No-Limit-a-bot-building-tournament-simulations)
- [Mianmalol/No_Limit_Bot_Tournament](https://github.com/Mianmalol/No_Limit_Bot_Tournament)
