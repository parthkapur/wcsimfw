# wcsimfw

A small, fast World Cup simulation framework. Every match model gives a scoreline probability
matrix; the tournament plays the full format many times as batched tensors, on CPU or GPU with
the same code.

```text
data → strength → match (score matrix) → tournament → evaluation
```

## Install

```bash
uv sync            # Python 3.12; PyTorch runs on CPU on macOS, CUDA wheels on Linux
uv run pytest      # tests
uv run ruff check  # lint
```

## Data

`wcsimfw.data.fetch()` downloads a pinned revision of a Hugging Face dataset into a local cache.

| Variable | Meaning | Default |
|---|---|---|
| `WCSIMFW_DATA_REPO` | dataset id | `parthkapur/wcsimfw-data` (private) |
| `WCSIMFW_DATA_REVISION` | dataset commit to read | `wcsimfw.data.REVISION` |
| `WCSIMFW_DATA` | local cache folder | `~/.cache/wcsimfw` |

The dataset is laid out as `raw/<source>/...`, each source with a `SOURCE.md` (origin, dates,
licence) and a `MANIFEST.sha256`.

## Reference data

`wcsimfw.reference.load(name, tournament="wc2026")` returns the facts shipped with the package:

| Name | Content |
|---|---|
| `format` | groups, qualification, ranking criteria, knockout matches 73–104, FIFA Annexe C |
| `teams` | group, confederation, host, final group position, FIFA ranking releases |
| `results` | all 104 matches: goals after 90 minutes, after extra time, penalties |
| `elo` | World Football Elo ratings of 2026-06-04 (before kickoff) |

Each file records the raw files it was built from (path and sha256 in the dataset).

## Match models

Every model in `wcsimfw.match` returns a score matrix `[..., 11, 11]`: entry `[i, j]` is the
probability that home scores `i` and away scores `j` in 90 minutes, batched over pairs.

```python
import torch
from wcsimfw import match
from wcsimfw.reference import load

elo = load("elo")["ratings"]
m = match.elo_poisson(torch.tensor(elo["Spain"]), torch.tensor(elo["Argentina"]))
match.outcome(m)                       # P(home win), P(draw), P(away win)
rh, ra = match.elo_rates(torch.tensor(elo["Spain"]), torch.tensor(elo["Argentina"]))
x = match.EXTRA_TIME
match.advance(m, match.poisson(rh * x, ra * x))   # P(home goes through a knockout tie)
```

| Constant | Value | Meaning |
|---|---|---|
| `MU` | 1.30 | goals per team per match between equal sides (fixed) |
| `SLOPE` | 0.54 | log goal rate per 400 Elo points of gap (fixed) |
| `EXTRA_TIME` | 1/3 | extra-time goal rate as a share of the 90-minute rate (fixed) |
| `SHOOTOUT` | 0.5 | P(home wins a shootout) (fixed) |

## Tournament

`wcsimfw.tournament` plays the whole tournament `n` times as batched tensors: group matches from
the score matrices, tables ranked by the competition rules (points, then head-to-head, then goal
difference and goals; the FIFA ranking stands in for team conduct), the best thirds placed by
Annexe C, then the knockout. Matches already played keep their real result.

```python
import torch
from wcsimfw import match, tournament
from wcsimfw.reference import load

t = tournament.Tournament.load("wc2026")
elo = torch.tensor([load("elo")["ratings"][team] for team in t.teams], dtype=torch.float64)
full, adv = match.elo_pairs(elo)                    # all pairs: score matrix, P(goes through)
out = tournament.simulate(t, full, adv, n=100_000, after="md2")  # origin: after matchday 2
out["exact"]        # [48, 6] P(reach r32, r16, qf, sf, final, champion), order of t.teams
out["exact_se"]     # Monte Carlo standard error
```

Origins (`after`): `None` (kickoff), `md1`, `md2`, `md3`, `r32`, `r16`, `qf`, `sf`, `final`.
`mc` draws every knockout tie; `exact` computes the knockout by recursion over the bracket for each
simulated round-of-32 line-up. Both use the same line-ups and agree within Monte Carlo error;
`exact` has the smaller error. Give `match.elo_pairs` a `host=t.host_bonus(0.21)` and the host
nations play with a home bonus in their own country (every match knows its country). `exact[:, k] / exact[:, 0]` is P(reach stage k | left the group).

## Elo strength

`wcsimfw.elo` plays World Football Elo (eloratings.net rules: start 1500, home +100, K by
competition, goal-difference factor, shootout = draw) forward over a results history.

```python
from wcsimfw import elo
r = elo.ratings(elo.history("2026-06-11"))                    # every result before kickoff
r = elo.ratings(elo.tournament_matches(t.played("md2")), r)    # plus the played World Cup matches
```

`match.fit_elo_poisson(gap, home, goals_home, goals_away)` measures `mu`, `slope` and `home` (the
home bonus) by Poisson maximum likelihood, each with a standard error; with `cluster=` (a
tournament number per match) the error counts the matches of one tournament as one piece of
evidence (cluster-robust), as run configs do. `match.level(goals,
expected, prior)` is the goal level of a tournament under way: history counts as `prior` goals
already seen (a Gamma prior on Poisson goals); `match.fit_level` measures `prior` from past
tournaments.

## Players

`wcsimfw.pipelines.players` builds three processed tables from the raw data
(`$WCSIMFW_DATA/processed/players-v2/`, with a manifest): each tournament's registered squads with
every player's season match rating, minutes, minutes in the five big leagues and the Champions
League, and SoFIFA overall (all from before kickoff); club form matches before kickoff; and the
tournament matches. Processed tables are read from the local cache, else from the dataset, else
built; their folder name carries a version.

```bash
uv run python -m wcsimfw.pipelines.players   # build
```

`wcsimfw.players` turns a squad into team features: the eleven (goalkeeper and ten outfield
players), each player's value from `source` ("rating" or "sofifa"), with optional minutes prior
(`tau`), competition share (`top`), attack/defence split (`split`) and recency (`halflife`).
`players.residuals` keeps what a squad says beyond its rating, so it corrects the rating and cannot
replace it. `players.covariates` and `match.fit_poisson` fit the weights on all finals (a side
without a rated squad counts as its rating says); in the match model each team gets an attack and
a defence (`match.elo_pairs(..., attack=, defence=)`).

## Possession chain

`wcsimfw.pipelines.possessions` counts, from national-team event data, how each possession moved:
own third (B), middle (M), final third (F), shot (S), and how it ended (goal, miss, lost ball).
`wcsimfw.chain` fits these moves as an absorbing Markov chain whose probabilities depend on the
Elo gap, and gives P(goal | possession) from the fundamental matrix (I - Q)^-1. `chain.style` adds each side's own
past moves: the factor (K + seen) / (K + expected) per zone and next step, so a side plays as its
rating says until its own matches show otherwise.

```python
from wcsimfw import chain
p = chain.goal_per_possession(theta, gap=torch.tensor(200.0))  # a side 200 Elo points better
full, adv = chain.pairs(elo, theta, n=76.5, own_goals=1.04)    # same outputs as elo_pairs
```

Model `possession_chain` in a run config fits the chain on the tournaments before kickoff
(`configs/possession_chain.toml`). With `[model.players]` and a fitted `squad` param, a squad
better than its rating plays as if its Elo were higher: the chain fits the Elo points one squad
point is worth together with its moves (`configs/possession_players.toml`).

## Determinism

`wcsimfw.determinism` measures how much is decided by who is better, for any sport: `skill_share`
(share of the variance of results a forecast explains), `series` (best of n), and for a tournament
the `entropy` of its winner, `contenders` (2^entropy: as open as a cup between that many equal
sides) and `tournament_share` (1 - entropy / log2 of the number of entrants).

```python
from wcsimfw import determinism
p = out["exact"][:, 5]                 # P(champion) from tournament.simulate
determinism.contenders(p), determinism.tournament_share(p)
```

`determinism.margins` needs no ratings: only the scores of each edition of a competition. The
margin of a match is the gap in strength plus luck; it fits both spreads and gives the skill share
of the margin, P(the better side is ahead), the effective scoring events and the edge per event,
with errors from a bootstrap over editions.

```python
editions = [[("France", "Brazil", 2, 1), ...], ...]   # one list of matches per edition
determinism.margins(editions)["skill_share"]
```

`wcsimfw.pipelines.sports` builds these editions for many sports
(`$WCSIMFW_DATA/processed/sports-v1/`): the main men's international tournament of 12 team sports,
the men's, women's and rugby union World Cups since 1986, and NBA, NFL, NHL and MLB regular seasons
since 2010-11 (with each season's home margin taken out). Run it to get the margin model of every
sport:

```bash
uv run python -m wcsimfw.pipelines.sports
```

## Formats

`wcsimfw.formats` plays one field of teams as other competitions: groups drawn from pots,
knockouts (ties as best-of-n series), leagues, tables of random matches. `study` plays a 48-team
field in 13 formats and gives, for each, the matches played, P(the best side wins), P(a top-4
side wins), contenders and the mean rank of the winner.

```bash
uv run python -m wcsimfw.formats configs/elo_players.toml   # the field of a run config at kickoff
```

```python
from wcsimfw import formats, match
rate = match.pair_rates(elo)              # any goal rates [T, T]
formats.study(rate, n=20_000)             # list of rows, one per format
```

`formats.lever` plays the real format from kickoff with one thing changed: `k` matches' worth of
goals in one (a longer match, or a sport with k times as many scoring events), the field `spread`
times as wide, or knockout ties as best-of-n series. It gives P(favourite wins), contenders and
how often the better side wins a match.

```bash
uv run python -m wcsimfw.formats configs/elo_players.toml levers   # the three sweeps
```

## Held-out scores

`wcsimfw.validate.held_out` scores a model only on tournaments its fit has not seen: leave one
tournament out, or `prequential=True` (fit only on the tournaments before). Any fit and any
per-match score work; compare two models with `evaluate.paired` on the rows both scored.

```python
from wcsimfw import evaluate, match, validate
fit = lambda m: match.fit_poisson(gap[m], home[m], gh[m], ga[m])[0]
score = lambda th, m: match.poisson_nll(th, gap[m], home[m], gh[m], ga[m])
s = validate.held_out(tournament_of_each_match, fit, score)   # per-match goal log-loss
```

## Evaluation and run configs

`wcsimfw.evaluate` scores a forecast from one origin against the played tournament (all scores:
lower is better).

| Score | On what |
|---|---|
| `match_rps`, `brier`, `log_score` | 90-minute result (home win, draw, away win) of every group match not yet played and of the next knockout round once its line-up is known; exact probabilities from the score matrix |
| `match_rps_uniform` | the same matches forecast at 1/3 each |
| `stage_rps` | per team, mean squared error of P(reach r32, r16, qf, sf, final, champion) against what happened; mean over teams. Stages already decided stay in, so compare models at the same origin only |
| `*_se` | standard error over matches or teams: how far the score could move with other matches of the same kind. This decides whether a difference between models means anything |
| `stage_rps_mc_se` | Monte Carlo error of `stage_rps` (draws); far smaller than `stage_rps_se` |
| `calibration` | per probability bin: count, mean forecast, observed rate and z (gap in standard deviations if the forecasts were right). Read it at one origin |
| `champion_entropy` | how open the title is, in bits (not a score: higher is not worse) |
| `group_information` | bits of `champion_entropy` that the rest of the group stage is expected to settle: mutual information between the round-of-32 line-up and the champion; 0 once the groups are over |

Late origins have few open matches (8 after the group stage, 1 before the final); their `*_se`
shows that. Compare models mainly at kickoff and after matchdays 1 and 2.

```python
from wcsimfw import evaluate
e = evaluate.evaluate(t, full, adv, after="md1", n=100_000)
e["scores"]          # dict of the scores above
```

A run is one TOML file: tournament, origins, draws, seed, device, the model and its parameters,
each marked `fitted` or `fixed` with its `source`. See `configs/` (`elo_poisson.toml`: the dated
Elo table with hand-set numbers; `elo_fitted.toml`: Elo from the results history, with mu, slope,
host bonus and goal level measured on World Cup and continental finals before kickoff;
`elo_players.toml`: the same plus what each registered squad's SoFIFA eleven says beyond its
rating; `possession_chain.toml`: the possession chain with team style; `possession_players.toml`:
the same chain with the squad; `players_only.toml`: no team rating, the squads alone (attack
and defence from the eleven's season match ratings), the full player route; the last five need
the data).

```bash
uv run python -m wcsimfw.run configs/elo_poisson.toml   # writes runs/elo_poisson-<time>/
uv run python -m wcsimfw.run compare runs/A runs/B      # B - A per origin, paired, with errors
uv run python -m wcsimfw.run compare runs/A runs/B split  # match scores per matchday or round
```

`compare` gives two errors for each difference: `_se` takes matches (teams) as independent;
`_group_se` lets the matches and teams of one group share their luck (one surprise result moves
the whole table), clustered by group, each knockout match on its own.

The run folder holds the config, `meta.json` (git commit, sha256 of each input file, the data
revision when the data were read, fitted values with standard errors, versions, device, seconds
per origin) and Parquet tables `scores`, `stages`, `matches`, `calibration`.
