#!/usr/bin/env python3
"""
S71 — is masking a drifting feature better than letting it drift?

M39 found the mechanism. `rolling(w, min_periods=1).mean()` averages whatever
survives in the window, so when a source dies the feature keeps MOVING as old
observations slide off the back. Live, between GW11 and GW14 of 2026-27, with
not one new Understat observation in existence:

    Barnes   us_xg_r10  0.2359 -> 0.2610 -> 0.2953 -> 0.3360   (+42%)
    Semenyo  us_xg_r10  0.0596 -> 0.0609 -> 0.0476 -> 0.0388   (-35%)

`features.MAX_STALENESS` masks a row whose newest observation is older than N
gameweeks. WHETHER THAT HELPS IS NOT OBVIOUS and is the whole question: the
estimator's imputer replaces NaN with the training MEDIAN, so masking swaps a
wrong moving number for an average player. Either can be the lesser error.

S70's design, reused: freeze Understat at GW20 on seasons where it is
complete, forecast GW21-30, and vary only the masking.

    fresh       understat current, no masking            REFERENCE
    fresh_m3    understat current, MAX_STALENESS = 3
    frozen      understat frozen, no masking             what ships today
    frozen_m3   understat frozen, MAX_STALENESS = 3
    frozen_m5   understat frozen, MAX_STALENESS = 5
    none        no understat at all                      the floor

WHY `fresh_m3` IS NOT OPTIONAL. MAX_STALENESS masks every stale feature, not
only the understat ones -- an injured player's `points_r3` goes too. So
(frozen_m3 - frozen) mixes the effect we care about with that one. The
difference-in-differences

    (frozen_m3 - frozen) - (fresh_m3 - fresh)

isolates what masking is worth WHEN THE SOURCE IS DEAD, which is the live
question. Reporting the raw contrast alone would credit staleness-masking
with whatever ordinary-absence masking does.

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
                  rates, team)
from fpl2 import verify                                          # noqa: E402  O81
from sklearn.pipeline import make_pipeline                       # noqa: E402
from sklearn.impute import SimpleImputer                         # noqa: E402
from sklearn.preprocessing import StandardScaler                 # noqa: E402
from sklearn.linear_model import PoissonRegressor                # noqa: E402

K_SQUADS = 12
FREEZE = 20
LOOK = 10
HOLDOUTS = ["2022-23", "2023-24", "2024-25", "2025-26"]

# name -> (use_understat, freeze_after, max_staleness)
ARMS = {
    "fresh":     (True,  None,   0),
    "fresh_m3":  (True,  None,   3),
    "frozen":    (True,  FREEZE, 0),
    "frozen_m3": (True,  FREEZE, 3),
    "frozen_m5": (True,  FREEZE, 5),
    "none":      (False, None,   0),
}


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


def forecast(panel, tf, season, use_us, freeze, max_stale):
    features.USE_UNDERSTAT_FEATURES = use_us
    features.MAX_STALENESS = max_stale
    try:
        p = panel.copy()
        if freeze is not None:
            us_cols = [c for c in p.columns if c.startswith("us_")]
            late = p["season"].eq(season) & p["gameweek"].gt(freeze)
            p.loc[late, us_cols] = np.nan
        feats, names = features.build(p, tf)
        return model.walk_forward(feats, tf, names, season)
    finally:
        features.MAX_STALENESS = 0          # never leak the arm


def main():
    t0 = time.time()
    rates._reg = lambda s=0: _WP(PoissonRegressor(alpha=1.0, max_iter=500))
    panel = pd.read_pickle(C.cache("fpl2_panel_us.pkl"))
    raw = data.load_raw(extended=True)
    raw["kickoff"] = pd.to_datetime(raw["kickoff_time"], errors="coerce",
                                    utc=True, format="ISO8601")
    tf = team.team_fixtures(raw)
    print(f"[{time.time()-t0:5.0f}s] setup. freeze GW{FREEZE}, "
          f"measuring GW{FREEZE+1}-{FREEZE+LOOK}, {len(ARMS)} arms\n", flush=True)

    rows = []
    for s in HOLDOUTS:
        arms = {}
        for name, (use_us, fz, ms) in ARMS.items():
            o = forecast(panel, tf, s, use_us, fz, ms)
            arms[name] = o[["season", "gameweek", C.PLAYER_KEY, "xp"]].rename(
                columns={"xp": name})
            print(f"    {s} {name:<10} [{time.time()-t0:.0f}s]", flush=True)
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
        print(f"  {s}: " + "  ".join(
            f"{a} {sc[a].mean()-sc.fresh.mean():+.3f}" for a in ARMS if a != "fresh")
            + f"   [{time.time()-t0:.0f}s]", flush=True)

    R = pd.concat(rows, ignore_index=True)
    R.to_pickle(C.cache("fpl2_s71_stale_mask.pkl"))
    G = R.season.nunique()
    print("\n" + "=" * 78)
    print(f"S71 -- MASKING A DRIFTING FEATURE (freeze GW{FREEZE}, G={G})")
    print("=" * 78)
    print(f"  n = {len(R):,} (squad, gameweek) pairs\n")
    print(f'{"arm":<12}{"per gw":>10}{"per season":>12}{"se":>8}{"t":>7}{"p":>8}{"MDE":>8}{"seasons":>9}')
    print(f'{"fresh":<12}{R.fresh.mean():>10.3f}{"reference":>12}')
    for a in ARMS:
        if a == "fresh":
            continue
        r = clustered(R[a] - R["fresh"], R.season, scale=38.0)
        print(f'{a:<12}{R[a].mean():>10.3f}{r["mean"]:>+12.1f}{r["se"]:>8.1f}'
              f'{r["t"]:>7.2f}{r["p"]:>8.4f}{r["mde"]:>8.1f}'
              f'{str(r["wins"])+"/"+str(r["G"]):>9}')

    print("\n  THE QUESTION -- masking vs drifting, with the source dead:")
    for a in ("frozen_m3", "frozen_m5"):
        r = clustered(R[a] - R["frozen"], R.season, scale=38.0)
        print(f'    {a} - frozen: {r["mean"]:>+7.1f} pts/season  t {r["t"]:>5.2f}  '
              f'MDE {r["mde"]:>5.1f}  {"RESOLVABLE" if abs(r["mean"])>r["mde"] else "not resolvable"}')

    print("\n  DIFFERENCE-IN-DIFFERENCES (removes ordinary-absence masking):")
    did = (R["frozen_m3"] - R["frozen"]) - (R["fresh_m3"] - R["fresh"])
    r = clustered(did, R.season, scale=38.0)
    print(f'    (frozen_m3 - frozen) - (fresh_m3 - fresh): {r["mean"]:>+7.1f} pts/season'
          f'  t {r["t"]:>5.2f}  MDE {r["mde"]:>5.1f}  '
          f'{"RESOLVABLE" if abs(r["mean"])>r["mde"] else "not resolvable"}')
    rc = clustered(R["fresh_m3"] - R["fresh"], R.season, scale=38.0)
    print(f'    masking cost with the source ALIVE (fresh_m3 - fresh): '
          f'{rc["mean"]:>+7.1f}  t {rc["t"]:>5.2f}  MDE {rc["mde"]:>5.1f}')

    print("\n  BY HOW STALE, points per gameweek vs `frozen`:")
    print(f'{"weeks past freeze":<20}{"n":>7}{"frozen_m3":>12}{"frozen_m5":>12}{"none":>10}')
    for lo, hi, lab in [(1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"),
                        (5, 7, "5-7"), (8, 10, "8-10")]:
        sub = R[(R.stale >= lo) & (R.stale <= hi)]
        if sub.empty:
            continue
        print(f'{lab:<20}{len(sub):>7,}'
              + "".join(f'{(sub[a]-sub.frozen).mean():>+12.3f}'
                        for a in ("frozen_m3", "frozen_m5"))
              + f'{(sub.none-sub.frozen).mean():>+10.3f}')
    print(f'\n  bar at G={G}: |t| > {stats.t.ppf(0.975, G-1):.2f}')
    print(f"\ndone in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
