# FPL Predictor

A forecasting and decision system for Fantasy Premier League (FPL). Each
gameweek it estimates how many FPL points every Premier League player is
likely to score, then chooses a squad, starting XI, captain, transfers and
chip timing within the game's budget and squad rules.

The forecasts and decision rules are tested by replaying past seasons the
model never saw, under the game's real constraints, and every hypothesis is
logged in an [experiment ledger](fixes/EXPERIMENT_LEDGER.md) together with
its acceptance criterion, its result, and any later reversal. Most of the
ideas tested did not survive. The ledger records those too.

> **What FPL points are and are not.** FPL points follow a fixed scoring
> table (appearances, goals, assists, clean sheets, bonus). They reward
> attacking returns and availability, and say little about most of what a
> scout would assess: off-ball work, build-up play, defensive actions outside
> the scoring rules, tactical fit. Nothing here measures real-world ability or
> recruitment suitability. The transferable parts are the methods:
> availability modelling, chronological validation, and decisions made under a
> budget.

## At a glance

| | |
|---|---|
| **Predicts** | Expected FPL points per player per gameweek, built from separate models of minutes, scoring rates and team clean-sheet probability |
| **Decides** | 15-player squad within £100m, starting XI, captain, one transfer a week, when to play chips |
| **Data** | Ten Premier League seasons of player-gameweek records (2016-17 to 2025-26), the live 2026-27 season, Understat per-match xG and xA |
| **Tested on** | Up to eight held-out seasons, each forecast only from earlier data; differences judged against a measured noise floor and clustered by season |
| **Best-supported result** | Playing the chips with the shipped timing rule adds about **+120 points a season** (95% CI +27 to +213), positive in 7 of 8 seasons |
| **Main negative result** | 19 alternative models, including XGBoost and ensembles, did **not** beat the shipped component model; the rebuilt engine is **not distinguishable** from the older notebook it was meant to replace, on the project's own noise threshold |
| **Status** | Used for the author's own weekly decisions in 2026-27. Research code, not a packaged product |

## Example output

The live forecast for gameweek 16 of 2026-27, written on 2026-12-18 from
information up to gameweek 15 (before any GW16 match was played). Top ten by
expected points:

| Player | Pos | Price | P(start) | Exp. minutes | Goals/90 | Team clean sheet | xP |
|---|---|---:|---:|---:|---:|---:|---:|
| Erling Haaland | FWD | £15.8m | 0.97 | 83 | 0.60 | 0.37 | 5.47 |
| Dominic Calvert-Lewin | FWD | £6.4m | 0.98 | 81 | 0.46 | 0.48 | 4.63 |
| Bart Verbruggen | GK | £4.9m | 0.97 | 88 | 0.00 | 0.51 | 4.53 |
| James Trafford | GK | £5.2m | 0.96 | 86 | 0.00 | 0.48 | 4.43 |
| Morgan Gibbs-White | MID | £8.0m | 0.98 | 85 | 0.21 | 0.34 | 4.26 |
| Florian Wirtz | MID | £8.1m | 0.98 | 80 | 0.20 | 0.30 | 4.22 |
| Pascal Groß | MID | £6.3m | 0.95 | 83 | 0.18 | 0.51 | 4.19 |
| Bruno Fernandes | MID | £11.7m | 0.94 | 82 | 0.22 | 0.11 | 4.16 |
| Tarik Muharemović | DEF | £5.4m | 0.99 | 86 | 0.05 | 0.48 | 4.08 |
| Evanilson | FWD | £6.7m | 0.80 | 68 | 0.47 | 0.36 | 4.04 |

Given only that week's forecast and £100m, the optimiser picks a 3-4-3:
Verbruggen; Muharemović, Vušković, Struijk; Gibbs-White, Wirtz, Pedro Neto,
Ødegaard; Haaland (captain), Calvert-Lewin, Evanilson. Projected XI total 46.9
plus 5.5 from the armband. The real weekly decision starts from the squad
already owned and makes at most one free transfer, so this is an illustration
of the optimiser rather than a recommendation. Regenerate both with
[`docs/figures/example_output.py`](docs/figures/example_output.py).

How the previous week's forecast held up is in ledger entry **S76**: across
679 players the rank correlation with actual points was 0.68, inside the range
seen on held-out seasons (0.66 to 0.71). One gameweek is a description, not a
calibration test, and the entry says so.

## Data

| Source | Used for | In the repo |
|---|---|---|
| [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League) archive | Player-gameweek points, minutes, goals, assists, bonus, prices; 2016-17 to 2025-26 | 2022-23 to 2025-26 as [`data/historical_fpl.csv.gz`](data/historical_fpl.csv.gz) (113,582 rows); earlier seasons are downloaded, see [Reproducing](#reproducing) |
| Official FPL API | The live season, fixtures, availability flags, the user's own squad | No, fetched at run time |
| Understat (via `soccerdata`) | Per-match xG and xA for every season, used as the rate models' targets | No, scraped at run time |
| Wikipedia list of Premier League managers | Manager spells, for one experiment (S67/S68, rejected) | No |
| FBref, exported by hand | Championship priors for promoted players (G9, rejected) | No |

Everything is keyed on FPL's stable `player_code`, never on names: "Palmer"
is both Cole Palmer and an Ipswich goalkeeper (rule R12). FPL only publishes
xG and xA from 2022-23, so the rate models train on Understat's figures,
which cover all ten seasons. Fields a season never recorded stay missing
rather than zero: an earlier version let them default to zero, which left
five of eight test folds with no goal or assist model at all (M26).

## How it works

```mermaid
flowchart LR
    A[Historical + live<br/>player-gameweeks] --> B[Lagged features<br/>form, minutes, team strength]
    B --> M[Minutes model<br/>P appear, P start, P 60+, E minutes]
    B --> R[Per-90 rate models<br/>xG, xA, saves, bonus, cards<br/>one per position]
    B --> T[Team model<br/>goals conceded → P clean sheet]
    M --> S[FPL scoring rules]
    R --> S
    T --> S
    S --> X[Expected points<br/>per player-gameweek]
    X --> O[MILP squad optimiser<br/>£100m · 2/5/5/3 · max 3 per club]
    O --> D[XI · captain · transfer]
    X --> C[Chip policy]
    C --> D
```

### Forecasting: a component model

Rather than regress directly on points, the model predicts the quantities FPL
actually pays for and applies the published scoring table to them
([`model.py`](fpl2/fpl2/model.py)). The scoring code is checked by rebuilding
historical points from recorded events ([`test_scoring.py`](fpl2/tests/test_scoring.py)).

- **Minutes** ([`minutes.py`](fpl2/fpl2/minutes.py)) are modelled as a
  hierarchy: will he appear, will he start, will he pass 60 minutes, how long
  given that he plays. Minutes multiply every other component, so errors here
  propagate everywhere.
- **Scoring rates** ([`rates.py`](fpl2/fpl2/rates.py)) are Poisson GLMs per
  90 minutes, with minutes as exposure, fitted to xG and xA rather than goals
  and assists, which are noisier and predict future returns less well. A
  gradient-boosted version with Poisson loss tested level with it (S52). One
  model per position: pooling them cost 17.4 points a season (S52, p = 0.002).
- **Clean sheets** ([`team.py`](fpl2/fpl2/team.py)) come from a team-level
  goals-conceded model, so all eleven players in a team share one consistent
  probability.

### Decisions: exact optimisation under the real rules

- **Squad selection** ([`optimise.py`](fpl2/fpl2/optimise.py)) is a mixed-integer
  linear programme solved with SciPy's HiGHS interface: £100m budget, 2 GK /
  5 DEF / 5 MID / 3 FWD, at most three players per club.
- **Starting XI** is solved exactly by enumerating legal formations, and the
  tests check it against brute force over all C(15,11) subsets
  ([`test_optimise.py`](fpl2/tests/test_optimise.py)). Captain is the highest
  expected-points player in the XI. Seven alternative captain rules (upside
  weighting, form, most expensive) were tested and none did better (S53).
- **Transfers** follow a deliberately simple rule: one free transfer if it
  gains at least 0.3 expected points, no points hits. Changing the threshold
  had no measurable effect (S53).
- **Chips** ([`chips.py`](fpl2/fpl2/chips.py)) use a rolling policy that only
  looks four gameweeks ahead, because doubles and blanks are not announced
  further out than that. Earlier policies that read the whole season's fixture
  list were reading the future and were withdrawn (M17).

## How it was validated

**Chronological holdouts.** Each held-out season is forecast by a model
trained only on seasons before it, with features built strictly from earlier
gameweeks. Leakage is a test rather than a promise
([`test_leakage.py`](fpl2/tests/test_leakage.py)), because three separate
leaks were found during the project (M1, M14, M17). One of them had produced a
+196 points-a-season "improvement" that disappeared once removed (F10).

**Decisions, not just accuracy.** The main metric is points actually scored
by the decisions a forecast leads to, in a season simulator that applies the
real budget, squad and transfer rules ([`simulate.py`](fpl2/fpl2/simulate.py)).
Correlation and MAE are reported but not used to decide. Several times a
change improved a component metric and lost points (rule R31).

**A measured noise floor.** Before comparing anything, the forecast was
perturbed with random noise that carries no information and the season
simulation re-run. Noise of 0.1% moved a single season's total by up to 125
points; 1% moved it by up to 268. Two
lower-variance instruments were then built and calibrated with null and
known-signal tests ([`measure.py`](fpl2/fpl2/measure.py), S37/S38): one scores
XI and captain choices on fixed squads, the other averages season totals over
many starting squads.

**Season-clustered inference.** Thousands of player-gameweeks come from a
handful of seasons, so standard errors are clustered by season (G = 8, t-bar
2.36). Two results that looked significant under naive errors were withdrawn
when this was introduced (R32).

**Criteria declared before the run.** Each gate in the ledger states its
threshold before the result is computed. When a gate was relaxed after a
failure in the early notebook work, that is recorded as a mistake (R8). Where
a result was already known when a gate was written, the entry says the gate
was not blind (G1b).

**Negative controls.** Gains are compared against the same feature with its
values shuffled between players. Several apparent wins came from perturbing
the fit rather than from information (R26, F16, S60).

### Results

**Baselines and alternative models (S52).** On eight held-out seasons, every
forecast was handed the same fixed squads and judged on the points its XI and
captain choices actually scored. Transfers are not part of this comparison.
Intervals are rebuilt from the recorded mean and season-clustered t:

![Bake-off of 19 forecasting approaches against the shipped component model](docs/figures/model_bakeoff.png)

- A price-only ranking scores **62 points a season worse** than the model
  (CI excludes zero). Five- and ten-week form rankings are 62 to 69 points
  worse on average, but their intervals are wide enough to include zero at
  this sample size.
- No alternative model beat the component model. Direct XGBoost and a rank
  ensemble came closest, +7 and +8, with intervals of roughly ±17 to ±20.

**Rebuilt engine against the original notebook (G1b).** The `fpl2/` engine
was rebuilt from scratch to replace an older notebook pipeline. On a
two-sided test against a noise threshold measured beforehand, it is
indistinguishable, not better. The rule fixed in advance says an equivalent
result does not justify replacing the notebook. The 2026-27 live decisions
have nonetheless been made with the rebuilt engine, and this result gives no
evidence that doing so gains points.

![Rebuilt model minus legacy notebook, per season, against noise bands](docs/figures/rebuilt_vs_legacy.png)

**Chips (S50).** The strongest result in the project, and the only one that
grew under better measurement before being corrected down. Three seasons first
suggested +197; eight seasons give +120.

![Chip value per season across eight held-out seasons](docs/figures/chip_value_by_season.png)

### Diagnosed biases

| Finding | Evidence | Status |
|---|---|---|
| Clean sheets over-predicted for the strongest defences | Predicted 54%, observed 37% in the top bucket (S18) | Known. A correction improved calibration and **lost** points (F19), so it is off |
| Players whose role is shrinking are over-predicted | +0.12 pts/GW, 3/3 seasons, permutation p = 0.021 (S7) | Open |
| Arrivals from the Championship are under-rated | Forecast at 0.72 of their actual output in GW1-6, against 0.90 for arrivals from the big-five leagues (S9) | Hand-built priors improved calibration but not points (F16) |
| Minutes shrink too far towards the mean | Starters under-predicted 3-6%, rotated players over-predicted (S19) | A recency blend failed its gate and is off (F20) |

### Rejected approaches

A selection from [Part 2 of the ledger](fixes/EXPERIMENT_LEDGER.md#part-2--what-failed),
each against a criterion fixed before the run:

| Idea | Outcome |
|---|---|
| Train on recent gameweeks only | More data won; recency helped in 1 of 3 seasons (F4, re-confirmed S61) |
| Blend in recent form | Worse at every weight in every season (F5, S69) |
| Team style context (PPDA, deep completions) | No effect; a shuffled control did as well (F6, S60) |
| Look further ahead when transferring | The apparent +196 a season was look-ahead leakage; leak-free, every longer horizon was worse (F10) |
| Captain by upside instead of expected points | No rule beat expected points on a repaired signal (F9, F18, S53) |
| Fixture-aware wildcard squads | No effect once measured properly (F32, S40) |
| Ownership-weighted squads | Moved ownership as designed and scored worse (F34/S51) |
| Manager identity as a feature | Signal present, but no improvement beyond the club (S68) |

The ledger also records more than a dozen findings that were stated
confidently and later withdrawn (Part 3 and the M-series entries), usually because a
single draw from a noisy instrument had been read as a measurement.

## Limitations

- **FPL points are not football ability.** See the note at the top.
- **The rebuilt engine has not been shown to be better** than the notebook
  pipeline it replaces. What it adds is test coverage and an auditable
  record of experiments, not measured points.
- **Simulation simplifies the game.** One free transfer, no points hits, and
  prices fixed at their first value of the season. Live prices are current
  rather than historical, and selling prices are not exposed by the public API.
- **Eight held-out seasons is still few.** Season-to-season variation is
  large, one season can drive a result (2024-25 has repeatedly done so), and
  the chip estimate's interval runs from +27 to +213.
- **Many comparisons have been run.** With well over fifty, a few spurious
  "wins" are expected by chance (R3). Findings that held across eight seasons
  under clustering are the ones to rely on.
- **Not every historical number can be regenerated.** Some intermediate
  artefacts lived in temporary directories that were cleared, and the engine
  behind a few early results was never committed (O70 to O72). The ledger
  marks which results were re-run and which were not.
- **Single-author research code.** Much of the history is in long-form ledger
  entries rather than packaged APIs, and `fpl2/` contains around 120
  experiment scripts alongside the library.

## Reproducing

Tested with Python 3.12 on Linux.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements_fpl2.txt
```

**Tests.** Run from inside `fpl2/`, where the package resolves. Running from
the repository root fails to import `fpl2`.

```bash
cd fpl2 && ../.venv/bin/python -m pytest tests -q
```

On the author's machine all 363 tests passed on 2026-12-18 (about nine minutes). In a fresh
clone, checked on 2026-12-18, 346 pass and 14 fail or error because they
inspect caches that are not tracked: the live-season panel
(`data/cache/fpl2_live2627.pkl`, `fpl2_panel_us.pkl`) and the ten-season
data below. Those are integration checks on the working data rather than
unit tests, and they pass once the caches exist.

**Earlier seasons.** The ten-season experiments need 2016-17 to 2021-22 from
the public archive in `data/raw_extra/`:

```bash
mkdir -p data/raw_extra
for s in 2016-17 2017-18 2018-19 2019-20 2020-21 2021-22; do
  curl -fsSL -o data/raw_extra/merged_gw_$s.csv   https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/$s/gws/merged_gw.csv
  curl -fsSL -o data/raw_extra/players_raw_$s.csv https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/$s/players_raw.csv
done
```

**Key experiments.** Each script prints its result and writes to
`data/cache/` (not tracked):

| Script | Ledger entry |
|---|---|
| [`fpl2/run_noise_floor.py`](fpl2/run_noise_floor.py) | R1, noise floor |
| [`fpl2/run_gate_g1.py`](fpl2/run_gate_g1.py) | G1b, rebuilt vs legacy |
| [`fpl2/run_chips10.py`](fpl2/run_chips10.py) | S50, chip value |
| [`fpl2/run_bakeoff.py`](fpl2/run_bakeoff.py), [`run_bakeoff_score.py`](fpl2/run_bakeoff_score.py) | S52, model bake-off |
| [`fpl2/run_opt_bakeoff.py`](fpl2/run_opt_bakeoff.py) | S53, captain and transfer rules |
| [`fpl2/run_gw_review.py`](fpl2/run_gw_review.py) | S76, scoring a finished gameweek |
| [`docs/figures/make_figures.py`](docs/figures/make_figures.py) | The three figures above |

**Weekly use.** `fpl2/run_live_project.py` builds the forward forecast and
`fpl2/plan_gw.py` turns it into a decision for an existing team. Both read
the team ID from the environment, never from the code:

```bash
export FPL_ENTRY=<your FPL team id>
.venv/bin/python fpl2/run_live_project.py
.venv/bin/python fpl2/plan_gw.py
```

A one-command rebuild of every cache from a clean clone has not been
verified. The live and Understat steps depend on third-party sites being up
(`pull_understat.py` says which of the two failed: the site or the scraper).

## Repository structure

| Path | Contents |
|---|---|
| [`fpl2/fpl2/`](fpl2/fpl2) | The current engine: data panel, features, minutes / rates / team models, scoring, optimiser, simulator, chips, measurement and verification helpers |
| [`fpl2/tests/`](fpl2/tests) | Tests: scoring reconstruction, optimiser against brute force, leakage, data provenance |
| `fpl2/run_*.py` | One script per experiment, each named in the ledger |
| [`fixes/EXPERIMENT_LEDGER.md`](fixes/EXPERIMENT_LEDGER.md) | Every hypothesis, its gate, its result and any reversal. Part 0 lists the standing rules; Parts 1 to 3 summarise what survived, what failed and what was withdrawn |
| [`fixes/`](fixes) | The first phase: fixes and audits of the original notebook (v2.6), and its validation scripts |
| `FPL_Predictor_v2.1.ipynb`, `FPL_Predictor.ipynb` | The original notebook pipeline, v2.1 and v2.5 |
| `FPL_Predictor_v2.6.ipynb`, `FPL_Predictor_v2.6_executed.ipynb` | v2.5 with the v2.6 fixes applied (`./run.sh patch`), and an executed copy |
| [`docs/`](docs) | Figures, and archived documentation |
| [`outputs/`](outputs) | Diagnostic tables from the notebook phase |

### Further reading

| Document | About |
|---|---|
| [`docs/v2.6-mechanism-fixes.md`](docs/v2.6-mechanism-fixes.md) | The previous README: four mechanism fixes to the v2.5 notebook and how they were validated (archived; partly superseded) |
| [`fixes/INTEGRATION.md`](fixes/INTEGRATION.md) | Evidence and gate results for the v2.6 fixes |
| [`fixes/AUDIT_RESPONSE.md`](fixes/AUDIT_RESPONSE.md) | Point-by-point response to an audit of v2.6 |
| [`fixes/ML_AND_SEASON_POINTS.md`](fixes/ML_AND_SEASON_POINTS.md) | Why a direct gradient-boosted model was rejected in the notebook phase |
| [`fixes/CHIP_TIMING.md`](fixes/CHIP_TIMING.md) | First chip-timing analysis (since revised by S50) |
| [`fixes/PIPELINE_AUDIT.md`](fixes/PIPELINE_AUDIT.md) | End-to-end audit of the notebook pipeline |
| [`fixes/FINAL_STATE.md`](fixes/FINAL_STATE.md) | State of the notebook fixes at the end of that phase |
| [`fixes/FPL_Predictor_Audit_Decision_Log.md`](fixes/FPL_Predictor_Audit_Decision_Log.md) | Decision log from the notebook phase |
| [`fixes/GW6_POSTMORTEM.md`](fixes/GW6_POSTMORTEM.md), [`GW7_POSTMORTEM.md`](fixes/GW7_POSTMORTEM.md) | Post-mortems of two live gameweeks |
| [`fpl2/README.md`](fpl2/README.md) | Design notes for the rebuilt engine |
