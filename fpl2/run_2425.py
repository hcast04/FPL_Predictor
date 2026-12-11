#!/usr/bin/env python3
"""
S74 — why does XI selection invert in 2024-25, and is Salah the reason?

The season has now broken five results: S13 (seed instability), F20, F21,
O31 (every chip policy loses) and S73, where a RANDOM legal XI with a
sensible captain beat the model's XI by 78 pts/season -- the only season of
eight where XI selection loses, while its armband effect is the largest of
the eight.

The obvious story is Salah: 344 points, 108 clear of second, where every
other season's margin is 2-21. If one player is that far ahead, ordering the
other fourteen is nearly worthless (so the XI effect collapses) while getting
the armband right is everything (so the captain effect explodes).

THE CROSS-SEASON CORRELATION DOES NOT SUPPORT THIS AND MUST NOT BE QUOTED.
corr(margin, XI effect) = -0.875 over eight seasons looks decisive and is
entirely leverage: drop 2024-25 and it flips to +0.380, and the captain
correlation flips from +0.663 to -0.825. A line through one point five times
the range of the others is that point.

So: INTERVENE. Remove the player from the selectable pool and re-measure.
The forecast is NOT refitted -- the question is about squad composition and
XI choice, not about what the model learned -- so every arm reuses one
walk_forward per season and only the grid is filtered.

    base      the season as it is
    -top      the top scorer removed from the pool
    -second   the SECOND scorer removed            <- control

`-second` is the control that makes `-top` readable. If removing ANY high
scorer restores the XI effect, the finding is "thin squads are hard", not
"Salah". And 2023-24 is run through the same three arms as a season where
nothing is anomalous, so the effect of removing a top scorer is known in the
normal case before it is claimed in the odd one.

Metric 1, paired on (squad, gameweek), season-clustered where G allows.
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fpl2 import (config as C, data, features, measure, model,   # noqa: E402
                  rates, team)
from sklearn.pipeline import make_pipeline                       # noqa: E402
from sklearn.impute import SimpleImputer                         # noqa: E402
from sklearn.preprocessing import StandardScaler                 # noqa: E402
from sklearn.linear_model import PoissonRegressor                # noqa: E402

K_SQUADS = 12
N_SHUFFLE = 5
SEASONS = ["2024-25", "2023-24"]


class _WP:
    def __init__(self, est):
        self.pre = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        self.est = est
    def fit(self, X, y, sample_weight=None):
        self.est.fit(self.pre.fit_transform(X), y, sample_weight=sample_weight); return self
    def predict(self, X): return self.est.predict(self.pre.transform(X))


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
    print(f"[{time.time()-t0:5.0f}s] setup\n", flush=True)

    shuffles = [f"shuffle{i}" for i in range(N_SHUFFLE)]
    out_rows = []
    for s in SEASONS:
        out = model.walk_forward(feats, tf, names, s)
        base = data.with_blanks(panel, s).merge(
            out[["season", "gameweek", C.PLAYER_KEY, "xp"]],
            on=["season", "gameweek", C.PLAYER_KEY], how="left")
        base["xp"] = base["xp"].fillna(0.0)
        rng = np.random.default_rng(20261211)
        for sh in shuffles:
            base[sh] = rng.random(len(base))
        for a in ["xp"] + shuffles:
            base.loc[base["fixtures"] <= 0, a] = -1e9 if a in shuffles else 0.0

        tot = (base[base.minutes.gt(0)].groupby(C.PLAYER_KEY, as_index=False)
               .agg(pts=("points", "sum"), nm=("player_name", "first"))
               .sort_values("pts", ascending=False))
        top, second = tot.iloc[0], tot.iloc[1]
        print(f"  {s}: top {top.nm} {int(top.pts)}, second {second.nm} {int(second.pts)}"
              f"  (margin {int(top.pts-second.pts)})", flush=True)

        for arm, drop in [("base", None), ("-top", top[C.PLAYER_KEY]),
                          ("-second", second[C.PLAYER_KEY])]:
            g = base if drop is None else base[base[C.PLAYER_KEY].ne(drop)].copy()
            squads = measure.neutral_squads(g, k=K_SQUADS, seed=7)
            if not squads:
                print(f"    {arm}: no squads", flush=True); continue
            if drop is not None and any(drop in sq for sq in squads):
                raise RuntimeError(f"{arm}: removed player still in a squad")
            sc = measure.fixed_squad_score(g, squads, "xp").rename(columns={"value": "xp"})
            for mode, cap in [("xi_only", "xp"), ("cap_only", None)]:
                parts = []
                for c in shuffles:
                    sig, cp = (c, "xp") if mode == "xi_only" else ("xp", c)
                    parts.append(measure.fixed_squad_score(g, squads, sig, captain_score=cp)
                                 .set_index(["squad", "gameweek"])["value"])
                sc[mode] = pd.concat(parts, axis=1).mean(axis=1).values
            xi_eff = (sc.xp - sc.xi_only).mean() * 38
            cap_eff = (sc.xp - sc.cap_only).mean() * 38
            out_rows.append(dict(season=s, arm=arm, xp=sc.xp.mean(),
                                 xi_eff=xi_eff, cap_eff=cap_eff))
            print(f'    {arm:<8} xp {sc.xp.mean():6.2f}   XI effect {xi_eff:+7.1f}'
                  f'   armband effect {cap_eff:+7.1f}   [{time.time()-t0:.0f}s]', flush=True)
        print(flush=True)

    R = pd.DataFrame(out_rows)
    R.to_pickle(C.cache("fpl2_s74_2425.pkl"))
    print("=" * 74)
    print("S74 -- DOES REMOVING SALAH RESTORE XI SELECTION IN 2024-25?")
    print("=" * 74)
    print(f'\n{"season":<10}{"arm":<10}{"xp":>8}{"XI effect":>12}{"vs base":>10}{"armband":>10}{"vs base":>10}')
    for s in SEASONS:
        b = R[(R.season == s) & (R.arm == "base")].iloc[0]
        for _, r in R[R.season == s].iterrows():
            print(f'{r.season:<10}{r.arm:<10}{r.xp:>8.2f}{r.xi_eff:>+12.1f}'
                  f'{r.xi_eff-b.xi_eff:>+10.1f}{r.cap_eff:>+10.1f}{r.cap_eff-b.cap_eff:>+10.1f}')
        print()
    a = R[(R.season == "2024-25")]
    t_, s_ = (a[a.arm == "-top"].iloc[0], a[a.arm == "-second"].iloc[0])
    b_ = a[a.arm == "base"].iloc[0]
    print("  READING IT:")
    print(f'    removing the top scorer moves the XI effect by {t_.xi_eff-b_.xi_eff:+.1f}')
    print(f'    removing the second    moves it by             {s_.xi_eff-b_.xi_eff:+.1f}  <- control')
    print(f'    the claim "Salah explains it" needs the first to restore a POSITIVE')
    print(f'    XI effect AND the second not to. Anything else refutes it.')
    print(f"\ndone in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
