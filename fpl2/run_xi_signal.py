#!/usr/bin/env python3
"""
S72 — does the XI/bench split carry signal, or is it noise with a ranking?

The decision nobody has tested. Chip timing has S25, transfers have S17,
captaincy has F18, the opening squad has S57. But choosing ELEVEN FROM
FIFTEEN happens every single week and has never been measured against
anything -- it has simply been assumed that sorting by xp is right.

What prompted it: over GW9-14 of 2026-27 the bench scored double figures in
five weeks of six, and the hindsight-perfect XI beat the chosen one by 50
points. That is six weeks against a 112-125 point noise floor, so it is an
anecdote. This is the experiment.

ARMS -- every one of them selects from the SAME fifteen, so only the ordering
differs. Scored on realised points, never on the signal that picked them.

    xp          the shipped forecast                     REFERENCE
    shuffle     a random legal XI, 5 independent draws   NEGATIVE CONTROL
    price       the eleven most expensive
    form3       trailing 3-gameweek mean points, lagged
    minutes3    trailing 3-gameweek mean minutes, lagged
    hindsight   realised points -- the CEILING, unplayable

WHAT EACH ARM IS FOR. `shuffle` is the entry condition: if xp cannot beat a
coin flip at picking 11 of 15, the ranking is worthless and nothing else in
the table matters. `price` and `minutes3` are the cheap heuristics -- a
manager with no model picks his expensive players, or the ones who actually
start. If xp cannot beat THOSE, the forecast is not earning its place in this
decision even if it beats noise. `hindsight` frames the gap: it says how much
of the available spread any ordering could ever capture.

PRE-REGISTERED PREDICTION, so this cannot be read after the fact: xp beats
shuffle comfortably; xp beats price; xp vs minutes3 is the genuinely open
one, because within a squad of fifteen players the manager already chose,
most of the variance left is who starts the match rather than who is good.

Metric 1 (path-free: identical squads for every arm, only the XI and armband
differ), paired on (squad, gameweek), season-clustered on G-1 df.
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scipy import stats                                          # noqa: E402
from fpl2 import (config as C, data, features, measure, model,   # noqa: E402
                  rates, team)
from fpl2 import verify                                          # noqa: E402  O81
from sklearn.pipeline import make_pipeline                       # noqa: E402
from sklearn.impute import SimpleImputer                         # noqa: E402
from sklearn.preprocessing import StandardScaler                 # noqa: E402
from sklearn.linear_model import PoissonRegressor                # noqa: E402

K_SQUADS = 12
N_SHUFFLE = 5
HOLDOUTS = ["2018-19", "2019-20", "2020-21", "2021-22",
            "2022-23", "2023-24", "2024-25", "2025-26"]


class _WP:
    def __init__(self, est):
        self.pre = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        self.est = est
    def fit(self, X, y, sample_weight=None):
        self.est.fit(self.pre.fit_transform(X), y, sample_weight=sample_weight); return self
    def predict(self, X): return self.est.predict(self.pre.transform(X))


def clustered(d, g, scale=1.0):
    """
    Season-clustered statistics. Delegates to `verify.clustered` (O81).

    This body was one of EIGHT copies -- `verify.py` plus seven run scripts
    -- each with its own signature, its own G < 2 behaviour and the same
    wrong MDE constant, so there was no single place to correct it. The
    signature here is preserved exactly; only the implementation moved.

    Note the returned `mde` is now G-aware (O80), so it is ~14% larger at
    G = 8 than the figure this script's ledger entry was written against.
    `mde_z` reproduces the old number.
    """
    return verify.clustered(d, g, scale=scale)


def main():
    t0 = time.time()
    rates._reg = lambda s=0: _WP(PoissonRegressor(alpha=1.0, max_iter=500))
    features.USE_UNDERSTAT_FEATURES = True
    panel = pd.read_pickle(C.cache("fpl2_panel_us.pkl"))
    raw = data.load_raw(extended=True)
    raw["kickoff"] = pd.to_datetime(raw["kickoff_time"], errors="coerce",
                                    utc=True, format="ISO8601")
    tf = team.team_fixtures(raw)
    feats, names = features.build(panel, tf)
    print(f"[{time.time()-t0:5.0f}s] setup", flush=True)

    shuffles = [f"shuffle{i}" for i in range(N_SHUFFLE)]
    arms = ["xp", "price", "form3", "minutes3"] + shuffles + ["hindsight"]
    rows = []
    for s in HOLDOUTS:
        out = model.walk_forward(feats, tf, names, s)
        g = data.with_blanks(panel, s).merge(
            out[["season", "gameweek", C.PLAYER_KEY, "xp"]],
            on=["season", "gameweek", C.PLAYER_KEY], how="left")
        g["xp"] = g["xp"].fillna(0.0)
        g = g.sort_values([C.PLAYER_KEY, "gameweek"])
        # strictly lagged: row t sees only rows < t
        for col, src, w in [("form3", "points", 3), ("minutes3", "minutes", 3)]:
            g[col] = (g.groupby(C.PLAYER_KEY)[src]
                      .transform(lambda x, w=w: x.shift(1).rolling(w, min_periods=1).mean())
                      .fillna(0.0))
        if "cost" not in g.columns:                      # fail loudly, not to NaN
            raise KeyError(f"no price column in the grid: {sorted(g.columns)[:40]}")
        g["price"] = pd.to_numeric(g["cost"], errors="coerce").fillna(0.0)
        g["hindsight"] = g["points"]
        rng = np.random.default_rng(20261207)
        for sh in shuffles:
            g[sh] = rng.random(len(g))
        for a in arms:
            g.loc[g["fixtures"] <= 0, a] = -1e9 if a in shuffles else 0.0

        squads = measure.neutral_squads(g, k=K_SQUADS, seed=7)
        if not squads:
            print(f"  {s}: no squads", flush=True); continue
        ref = None
        for a in arms:
            sc = measure.fixed_squad_score(g, squads, a).rename(columns={"value": a})
            ref = sc if ref is None else ref.merge(sc, on=["squad", "gameweek"])
        ref["season"] = s
        ref["shuffle"] = ref[shuffles].mean(axis=1)
        rows.append(ref)
        print(f'  {s}: xp {ref.xp.mean():.3f}  shuffle {ref["shuffle"].mean():.3f}  '
              f'minutes3 {ref.minutes3.mean():.3f}  ceiling {ref.hindsight.mean():.3f}'
              f'   [{time.time()-t0:.0f}s]', flush=True)

    R = pd.concat(rows, ignore_index=True)
    R.to_pickle(C.cache("fpl2_s72_xi_signal.pkl"))
    G = R.season.nunique()
    print("\n" + "=" * 80)
    print(f"S72 -- IS THE XI SPLIT A DECISION? (G={G}, n={len(R):,} squad-gameweeks)")
    print("=" * 80)
    print(f'\n{"arm":<12}{"per gw":>10}{"vs xp/season":>14}{"se":>8}{"t":>7}{"p":>8}{"MDE":>8}{"seasons":>9}')
    print(f'{"xp (ref)":<12}{R.xp.mean():>10.3f}{"reference":>14}')
    for a in ["shuffle", "price", "form3", "minutes3", "hindsight"]:
        r = clustered(R[a] - R["xp"], R.season, scale=38.0)
        print(f'{a:<12}{R[a].mean():>10.3f}{r["mean"]:>+14.1f}{r["se"]:>8.1f}'
              f'{r["t"]:>7.2f}{r["p"]:>8.4f}{r["mde"]:>8.1f}'
              f'{str(r["wins"])+"/"+str(r["G"]):>9}')

    print("\n  THE ENTRY CONDITION -- xp against a coin flip:")
    r = clustered(R["xp"] - R["shuffle"], R.season, scale=38.0)
    print(f'    xp - shuffle: {r["mean"]:+.1f} pts/season  t {r["t"]:.2f}  MDE {r["mde"]:.1f}  '
          f'{r["wins"]}/{r["G"]} seasons  -> '
          f'{"PASSES" if abs(r["mean"]) > r["mde"] and r["mean"] > 0 else "FAILS"}')
    sd = R[[f"shuffle{i}" for i in range(N_SHUFFLE)]].mean().std()
    print(f'    spread across the {N_SHUFFLE} independent shuffle draws: {sd:.4f} pts/gw '
          f'(a check that one draw was not a fluke)')

    print("\n  HOW MUCH OF THE AVAILABLE SPREAD DOES xp CAPTURE?")
    lo, hi, mid = R["shuffle"].mean(), R["hindsight"].mean(), R["xp"].mean()
    print(f'    random {lo:.3f}  ->  xp {mid:.3f}  ->  perfect {hi:.3f}  per gameweek')
    print(f'    xp captures {100*(mid-lo)/(hi-lo):.1f}% of the random-to-perfect span')
    print(f'    the span itself is {38*(hi-lo):.0f} pts/season -- that is the whole prize')

    print("\n  AGAINST THE CHEAP HEURISTICS (the question that decides if xp earns its place):")
    for a in ["price", "form3", "minutes3"]:
        r = clustered(R["xp"] - R[a], R.season, scale=38.0)
        print(f'    xp - {a:<9}: {r["mean"]:>+7.1f} pts/season  t {r["t"]:>5.2f}  '
              f'MDE {r["mde"]:>5.1f}  {r["wins"]}/{r["G"]}  '
              f'{"RESOLVABLE" if abs(r["mean"]) > r["mde"] else "not resolvable"}')
    print(f'\n  bar at G={G}: |t| > {stats.t.ppf(0.975, G-1):.2f}')
    print("\n  NOT MEASURED HERE: bench ORDER. `fixed_squad_score` does not model")
    print("  autosubs, so a non-playing starter scores 0 in every arm alike. The")
    print("  comparison between arms stays fair; the absolute level is understated")
    print("  for all of them, and the ordering of the four benched players is")
    print("  invisible to this instrument.")
    print(f"\ndone in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
