#!/usr/bin/env python3
"""
S69 — re-test the form blend (F5) on the repaired model.

F5 blended xP with trailing 3-gameweek form and was REJECTED: "top-10
realised points worse at every weight in every season, best weight = 0.0".
F4, F20/F29 and O54 each rejected a different flavour of the same idea. The
prior is strong and it is against.

WHY RE-TEST. F5 was measured on THREE seasons against a model that no longer
exists. Since then M26 fixed a forecast of zero goals on 5 of 8 folds, M27
retracted a ceiling that clipped predictions to zero, S63 found the live path
served form through g-2 (+36.1 pts/season), and M34 found the decided week
reached the model with no opponent. S61 re-tested F4 after repairs and S57
re-tested the horizon; this is the same move.

NOTE WHAT IS BEING ASKED. The model ALREADY uses form -- every feature is a
lagged rolling window. The question is whether to OVER-weight recent points
beyond what the fitted model chose to:

    signal = (1 - w) * xp + w * k * form_r3

`form_r3` is the player's own mean points over the previous three gameweeks,
strictly lagged. `k` rescales it onto xp's units so `w` is a genuine blend
and not a change of scale masquerading as one.

w = 0 is the REFERENCE and must reproduce the shipped signal bit-for-bit.
Metric 1 (path-free: the same squads for every arm, only XI and captain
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
WEIGHTS = (0.0, 0.10, 0.20, 0.35, 0.50, 0.75)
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

    rows = []
    for s in HOLDOUTS:
        out = model.walk_forward(feats, tf, names, s)
        g = data.with_blanks(panel, s).merge(
            out[["season", "gameweek", C.PLAYER_KEY, "xp"]],
            on=["season", "gameweek", C.PLAYER_KEY], how="left")
        g["xp"] = g["xp"].fillna(0.0)
        g.loc[g["fixtures"] <= 0, "xp"] = 0.0
        # strictly lagged: row t sees only rows < t
        g = g.sort_values([C.PLAYER_KEY, "gameweek"])
        g["form_r3"] = (g.groupby(C.PLAYER_KEY)["points"]
                        .transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean())
                        .fillna(0.0))
        # put form on xp's scale so `w` blends rather than rescales
        k = (g["xp"].mean() / g["form_r3"].mean()) if g["form_r3"].mean() > 0 else 1.0
        squads = measure.neutral_squads(g, k=K_SQUADS, seed=7)
        if not squads:
            print(f"  {s}: no squads", flush=True); continue
        ref = None
        for w in WEIGHTS:
            col = f"sig_{w}"
            g[col] = (1 - w) * g["xp"] + w * k * g["form_r3"]
            g.loc[g["fixtures"] <= 0, col] = 0.0
            sc = measure.fixed_squad_score(g, squads, col)
            sc = sc.rename(columns={"value": col})
            ref = sc if ref is None else ref.merge(sc, on=["squad", "gameweek"])
        ref["season"] = s
        rows.append(ref)
        base = ref["sig_0.0"].mean()
        msg = "  ".join(f"w={w}:{ref[f'sig_{w}'].mean()-base:+.3f}" for w in WEIGHTS[1:])
        print(f"  {s}: base {base:.3f}/gw   {msg}   [{time.time()-t0:.0f}s]", flush=True)

    R = pd.concat(rows, ignore_index=True)
    R.to_pickle(C.cache("fpl2_s69_form.pkl"))
    print("\n" + "=" * 78)
    print("S69 -- FORM BLEND, re-tested on the repaired model")
    print("=" * 78)
    print(f"  n = {len(R):,} (squad, gameweek) pairs over G = {R.season.nunique()} seasons")
    print(f'\n{"weight":<10}{"per gw":>10}{"per season":>12}{"se":>8}{"t":>7}{"p":>8}{"MDE":>8}{"seasons":>9}')
    print(f'{"0.0 (ref)":<10}{R["sig_0.0"].mean():>10.3f}{"reference":>12}')
    for w in WEIGHTS[1:]:
        d = R[f"sig_{w}"] - R["sig_0.0"]
        r = clustered(d, R.season, scale=38.0)
        print(f'{w:<10}{R[f"sig_{w}"].mean():>10.3f}{r["mean"]:>+12.1f}{r["se"]:>8.1f}'
              f'{r["t"]:>7.2f}{r["p"]:>8.4f}{r["mde"]:>8.1f}'
              f'{str(r["wins"])+"/"+str(r["G"]):>9}')
    bar = stats.t.ppf(0.975, R.season.nunique() - 1)
    print(f'\n  bar at G={R.season.nunique()}: |t| > {bar:.2f}')
    best = max(WEIGHTS[1:], key=lambda w: (R[f"sig_{w}"] - R["sig_0.0"]).mean())
    rb = clustered(R[f"sig_{best}"] - R["sig_0.0"], R.season, scale=38.0)
    print(f'  best weight {best}: {rb["mean"]:+.1f} pts/season, '
          f'{"RESOLVABLE" if abs(rb["mean"]) > rb["mde"] else "not resolvable"}')
    print(f'\n  F5 found "worse at EVERY weight in EVERY season". Monotone here?')
    means = [float((R[f"sig_{w}"] - R["sig_0.0"]).mean()) for w in WEIGHTS[1:]]
    print(f'  per-gw deltas by weight: ' + ", ".join(f"{m:+.3f}" for m in means))
    print(f'  monotone decreasing: {all(means[i] >= means[i+1] for i in range(len(means)-1))}')
    print(f"\ndone in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
