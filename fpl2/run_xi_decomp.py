#!/usr/bin/env python3
"""
S73 (O63, part one) — how much of S72 was the XI, and how much the armband?

S72 found the shipped signal worth +173.9 pts/season against a random legal
XI, 8/8 seasons. That number cannot be read as an XI result. `xi_value`
counts the captain TWICE and picked him with the same signal, so every arm
differed in both decisions at once and the doubled pick carries
disproportionate weight. The limitation was stated when S72 was recorded;
this removes it.

`measure.fixed_squad_score` now takes `captain_score`, which `xi_value` has
accepted since the captain work but which was never plumbed through. Three
measurements over the same arms and the same squads:

    combined   selection AND armband on the arm      -- reproduces S72
    xi_only    selection on the arm, ARMBAND PINNED to xp
    cap_only   selection PINNED to xp, armband on the arm

`xi_only` asks: having captained sensibly regardless, does choosing the
eleven matter? `cap_only` asks the reverse. If the two roughly sum to
`combined` the decisions are separable; if they do not, there is an
interaction and the honest answer is that neither can be quoted alone.

PRE-REGISTERED, before the run: the armband carries more than the XI. A
captain is one pick counted twice out of twelve scoring slots, and the spread
between the best and worst captain in a squad is far wider than the spread
between the 11th and 12th best player. Expect cap_only to exceed xi_only,
and expect both to be resolvable against shuffle.

Metric 1, paired on (squad, gameweek), season-clustered on G-1 df.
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
ARMS = ["price", "form3", "minutes3", "shuffle"]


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
    rows = []
    for s in HOLDOUTS:
        out = model.walk_forward(feats, tf, names, s)
        g = data.with_blanks(panel, s).merge(
            out[["season", "gameweek", C.PLAYER_KEY, "xp"]],
            on=["season", "gameweek", C.PLAYER_KEY], how="left")
        g["xp"] = g["xp"].fillna(0.0)
        g = g.sort_values([C.PLAYER_KEY, "gameweek"])
        for col, src, w in [("form3", "points", 3), ("minutes3", "minutes", 3)]:
            g[col] = (g.groupby(C.PLAYER_KEY)[src]
                      .transform(lambda x, w=w: x.shift(1).rolling(w, min_periods=1).mean())
                      .fillna(0.0))
        if "cost" not in g.columns:
            raise KeyError("no price column in the grid")
        g["price"] = pd.to_numeric(g["cost"], errors="coerce").fillna(0.0)
        rng = np.random.default_rng(20261207)
        for sh in shuffles:
            g[sh] = rng.random(len(g))
        for a in ["xp", "price", "form3", "minutes3"] + shuffles:
            g.loc[g["fixtures"] <= 0, a] = -1e9 if a in shuffles else 0.0

        squads = measure.neutral_squads(g, k=K_SQUADS, seed=7)
        if not squads:
            print(f"  {s}: no squads", flush=True); continue

        def score(sig, cap=None, nm=None):
            return (measure.fixed_squad_score(g, squads, sig, captain_score=cap)
                    .rename(columns={"value": nm}))

        ref = score("xp", None, "xp")
        for a in ARMS:
            cols = shuffles if a == "shuffle" else [a]
            for mode, sig_cap in [("combined", lambda c: (c, None)),
                                  ("xi_only", lambda c: (c, "xp")),
                                  ("cap_only", lambda c: ("xp", c))]:
                parts = []
                for c in cols:
                    sig, cap = sig_cap(c)
                    parts.append(score(sig, cap, "v").set_index(["squad", "gameweek"])["v"])
                ref[f"{a}_{mode}"] = pd.concat(parts, axis=1).mean(axis=1).values
        ref["season"] = s
        rows.append(ref)
        print(f'  {s}: xp {ref.xp.mean():.3f} | shuffle combined {ref.shuffle_combined.mean():.3f} '
              f'xi_only {ref.shuffle_xi_only.mean():.3f} cap_only {ref.shuffle_cap_only.mean():.3f}'
              f'   [{time.time()-t0:.0f}s]', flush=True)

    R = pd.concat(rows, ignore_index=True)
    R.to_pickle(C.cache("fpl2_s73_xi_decomp.pkl"))
    G = R.season.nunique()
    print("\n" + "=" * 86)
    print(f"S73 -- XI vs ARMBAND (G={G}, n={len(R):,} squad-gameweeks)")
    print("=" * 86)
    print("\n  every figure is pts/season BELOW the shipped xp signal (negative = xp wins)\n")
    print(f'{"arm":<11}{"combined":>11}{"t":>7}{"xi_only":>11}{"t":>7}{"cap_only":>11}{"t":>7}'
          f'{"xi+cap":>10}{"gap":>8}')
    for a in ARMS:
        r = {m: clustered(R[f"{a}_{m}"] - R["xp"], R.season, scale=38.0)
             for m in ("combined", "xi_only", "cap_only")}
        tot = r["xi_only"]["mean"] + r["cap_only"]["mean"]
        print(f'{a:<11}{r["combined"]["mean"]:>+11.1f}{r["combined"]["t"]:>7.2f}'
              f'{r["xi_only"]["mean"]:>+11.1f}{r["xi_only"]["t"]:>7.2f}'
              f'{r["cap_only"]["mean"]:>+11.1f}{r["cap_only"]["t"]:>7.2f}'
              f'{tot:>+10.1f}{r["combined"]["mean"]-tot:>+8.1f}')

    print("\n  THE HEADLINE -- S72's +173.9 against a random XI, split:")
    rc = clustered(R["xp"] - R["shuffle_combined"], R.season, scale=38.0)
    rx = clustered(R["xp"] - R["shuffle_xi_only"], R.season, scale=38.0)
    rp = clustered(R["xp"] - R["shuffle_cap_only"], R.season, scale=38.0)
    for nm, r in [("combined (reproduces S72)", rc), ("XI selection alone", rx),
                  ("armband alone", rp)]:
        print(f'    {nm:<28}{r["mean"]:>+8.1f} pts/season  t {r["t"]:>6.2f}  '
              f'MDE {r["mde"]:>5.1f}  {r["wins"]}/{r["G"]}  '
              f'{"RESOLVABLE" if abs(r["mean"]) > r["mde"] else "not resolvable"}')
    print(f'    {"xi_only + cap_only":<28}{rx["mean"]+rp["mean"]:>+8.1f}  '
          f'vs combined {rc["mean"]:+.1f}  -> interaction {rc["mean"]-rx["mean"]-rp["mean"]:+.1f}')
    print(f'\n    share of the combined effect: XI {100*rx["mean"]/rc["mean"]:.0f}%, '
          f'armband {100*rp["mean"]/rc["mean"]:.0f}%')
    print(f'\n  bar at G={G}: |t| > {stats.t.ppf(0.975, G-1):.2f}')
    print(f"\ndone in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
