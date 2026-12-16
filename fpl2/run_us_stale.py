#!/usr/bin/env python3
"""
S70 — what does a STALE Understat cost the forecast?

understat.com went down on 2026-11-05 and has served one holding page since.
`understat.staleness` reports the gap honestly (panel GW12, Understat GW8 by
2026-12-01) and every live run prints a warning, but nobody has priced it.
"I have not measured it" has been the standing caveat for four weeks; this
measures it.

THE OUTAGE ITSELF CANNOT BE MEASURED -- there is no fresh data to compare
against. But the SHAPE can, on seasons where Understat is complete: freeze it
at a cutoff, forecast the weeks after, and compare against the same model
with Understat current. The distance past the freeze is the staleness.

    fresh    us_* as they really were
    frozen   us_* NaN for every gameweek after FREEZE
    none     USE_UNDERSTAT_FEATURES = False  -- the floor, and the bound that
             matters: however bad staleness gets, it cannot cost more than
             having no Understat at all

`none` is the control that makes the rest readable. If `frozen` lands at
`none`, the stale columns are contributing nothing and could be dropped; if
it lands at `fresh`, the outage is costing nothing and the warning can be
quieter.

Metric 1 (path-free: identical squads for every arm, only XI and captain
differ), paired on (squad, gameweek), season-clustered on G-1 df.
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scipy import stats                                          # noqa: E402
from fpl2 import (config as C, data, features, measure, model,   # noqa: E402
                  rates, team, understat)
from fpl2 import verify                                          # noqa: E402  O81
from sklearn.pipeline import make_pipeline                       # noqa: E402
from sklearn.impute import SimpleImputer                         # noqa: E402
from sklearn.preprocessing import StandardScaler                 # noqa: E402
from sklearn.linear_model import PoissonRegressor                # noqa: E402

K_SQUADS = 12
FREEZE = 20          # Understat stops updating after this gameweek
LOOK = 10            # gameweeks measured after the freeze
HOLDOUTS = ["2022-23", "2023-24", "2024-25", "2025-26"]   # expected stats exist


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


def forecast(panel, tf, season, use_us, freeze=None):
    """walk_forward for one season under one Understat regime."""
    features.USE_UNDERSTAT_FEATURES = use_us
    p = panel.copy()
    if freeze is not None:
        us_cols = [c for c in p.columns if c.startswith("us_")]
        late = p["season"].eq(season) & p["gameweek"].gt(freeze)
        p.loc[late, us_cols] = np.nan
    feats, names = features.build(p, tf)
    return model.walk_forward(feats, tf, names, season)


def main():
    t0 = time.time()
    rates._reg = lambda s=0: _WP(PoissonRegressor(alpha=1.0, max_iter=500))
    panel = pd.read_pickle(C.cache("fpl2_panel_us.pkl"))
    raw = data.load_raw(extended=True)
    raw["kickoff"] = pd.to_datetime(raw["kickoff_time"], errors="coerce",
                                    utc=True, format="ISO8601")
    tf = team.team_fixtures(raw)
    print(f"[{time.time()-t0:5.0f}s] setup. freeze at GW{FREEZE}, "
          f"measuring GW{FREEZE+1}-{FREEZE+LOOK}\n", flush=True)

    rows = []
    for s in HOLDOUTS:
        arms = {}
        for name, use_us, fz in [("fresh", True, None),
                                 ("frozen", True, FREEZE),
                                 ("none", False, None)]:
            o = forecast(panel, tf, s, use_us, fz)
            arms[name] = o[["season", "gameweek", C.PLAYER_KEY, "xp"]].rename(
                columns={"xp": name})
        g = data.with_blanks(panel, s)
        for name in arms:
            g = g.merge(arms[name], on=["season", "gameweek", C.PLAYER_KEY], how="left")
            g[name] = g[name].fillna(0.0)
            g.loc[g["fixtures"] <= 0, name] = 0.0
        squads = measure.neutral_squads(g.assign(xp=g["fresh"]), k=K_SQUADS, seed=11)
        if not squads:
            print(f"  {s}: no squads", flush=True); continue
        sc = None
        for name in arms:
            d = measure.fixed_squad_score(g, squads, name).rename(columns={"value": name})
            sc = d if sc is None else sc.merge(d, on=["squad", "gameweek"])
        sc["season"] = s
        sc = sc[(sc.gameweek > FREEZE) & (sc.gameweek <= FREEZE + LOOK)]
        sc["stale"] = sc["gameweek"] - FREEZE
        rows.append(sc)
        print(f"  {s}: fresh {sc.fresh.mean():.3f}  frozen {sc.frozen.mean():+.3f}  "
              f"none {sc.none.mean():+.3f}   [{time.time()-t0:.0f}s]", flush=True)

    R = pd.concat(rows, ignore_index=True)
    R.to_pickle(C.cache("fpl2_s70_us_stale.pkl"))
    print("\n" + "=" * 76)
    print(f"S70 -- COST OF A STALE UNDERSTAT (freeze GW{FREEZE}, G={R.season.nunique()})")
    print("=" * 76)
    print(f"  n = {len(R):,} (squad, gameweek) pairs\n")
    print(f'{"arm":<10}{"per gw":>10}{"vs fresh/gw":>13}{"per season":>12}{"se":>8}{"t":>7}{"MDE":>8}')
    print(f'{"fresh":<10}{R.fresh.mean():>10.3f}{"reference":>13}')
    for a in ("frozen", "none"):
        d = R[a] - R["fresh"]
        r = clustered(d, R.season, scale=38.0)
        print(f'{a:<10}{R[a].mean():>10.3f}{d.mean():>+13.3f}{r["mean"]:>+12.1f}'
              f'{r["se"]:>8.1f}{r["t"]:>7.2f}{r["mde"]:>8.1f}')
    print("\n  COST BY HOW STALE, in points per gameweek:")
    print(f'{"weeks past freeze":<20}{"n":>7}{"frozen - fresh":>17}{"none - fresh":>15}')
    for lo, hi, lab in [(1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"),
                        (5, 7, "5-7"), (8, 10, "8-10")]:
        sub = R[(R.stale >= lo) & (R.stale <= hi)]
        if sub.empty: continue
        print(f'{lab:<20}{len(sub):>7,}{(sub.frozen-sub.fresh).mean():>+17.3f}'
              f'{(sub.none-sub.fresh).mean():>+15.3f}')
    print("\n  `none` is the floor. If `frozen` tracks it, the stale columns are")
    print("  worth nothing; if it tracks `fresh`, the outage is costing nothing.")
    print(f"\ndone in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
