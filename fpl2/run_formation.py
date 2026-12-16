#!/usr/bin/env python3
"""
S75 — is 2024-25's XI inversion a FORMATION failure?

S73 found a random legal XI beat the model's in 2024-25 by ~65-78 pts/season,
the only season of eight where XI selection loses. Two explanations have been
killed already: Salah (S74 -- removing him moved the XI effect -9.7, inside
seed noise, and it had to move +65) and bad ranking (the model's rank
correlation is the BEST of eight seasons that year, 0.381, and it captures
22.9% of the marginal 11th-vs-12th decision, second best of eight).

What is left is the FORMATION. `best_xi` searches legal formations and takes
the highest xp total, so a position-level bias becomes a structural error
even when within-position ordering is perfect. And 2024-25 is pinned at a
corner of the legal space that no other season approaches:

    season     xp formation     truth would pick
    2024-25    4.87-2.13-3.00   3.95-3.27-2.78     <- 5 at the back, 2 in mid
    all others 3.4-3.8 DEF      within 0.2 of truth

THE TEST. Separate choosing the SHAPE from choosing the PLAYERS.

    free_*        best_xi picks formation AND players       -- what ships
    truthform_*   formation taken from the hindsight-best XI, filled by the arm
    f343_*        formation fixed at 3-4-3, filled by the arm

and within each, `_xp` fills by the forecast and `_rand` fills at random
(5 draws), with the ARMBAND PINNED TO xp everywhere so S73's conflation does
not come back.

    selection effect = *_xp - *_rand      does picking players work?
    formation cost   = free_xp - truthform_xp

If the inversion is a formation failure, the selection effect should be
NEGATIVE under `free` and POSITIVE under `truthform` in 2024-25, while the
other seasons barely move.

`truthform` USES HINDSIGHT and is not a playable arm -- it answers "if the
shape had been right, would selection work?", nothing more. `f343` is the
playable one: a fixed, dumb formation that needs no forecast at all.

Forecasts are reused from the cached diagnostic frame; nothing is refitted.
"""
from __future__ import annotations
import sys, time, collections
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scipy import stats                                          # noqa: E402
from fpl2 import config as C, data, measure, optimise            # noqa: E402
from fpl2 import verify                                          # noqa: E402  O81

K_SQUADS = 12
N_SHUFFLE = 5
HOLDOUTS = ["2018-19", "2019-20", "2020-21", "2021-22",
            "2022-23", "2023-24", "2024-25", "2025-26"]


def fill(rows: pd.DataFrame, score: str, d: int, m: int, f: int):
    """Top GK + top d DEF + top m MID + top f FWD by `score`. None if short."""
    need = {"GK": 1, "DEF": d, "MID": m, "FWD": f}
    parts = []
    for pos, k in need.items():
        pool = rows[rows["position"].eq(pos)].nlargest(k, score)
        if len(pool) < k:
            return None
        parts.append(pool)
    return pd.concat(parts)


def value(xi, actual="points", cap_score="xp"):
    if xi is None:
        return np.nan
    return float(xi[actual].sum()) + float(optimise.pick_captain(xi, cap_score)[actual])


def clustered(d, g, scale=38.0):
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
    fc = pd.read_pickle(C.cache("fpl2_diag_forecasts.pkl"))
    panel = pd.read_pickle(C.cache("fpl2_panel_us.pkl"))
    shuffles = [f"sh{i}" for i in range(N_SHUFFLE)]
    rows = []
    for s in HOLDOUTS:
        g = data.with_blanks(panel, s).merge(
            fc[fc.season.eq(s)][["season", "gameweek", C.PLAYER_KEY, "xp"]],
            on=["season", "gameweek", C.PLAYER_KEY], how="left")
        g["xp"] = g["xp"].fillna(0.0)
        g.loc[g["fixtures"] <= 0, "xp"] = 0.0
        rng = np.random.default_rng(20261211)
        for sh in shuffles:
            g[sh] = rng.random(len(g))
            g.loc[g["fixtures"] <= 0, sh] = -1e9
        squads = measure.neutral_squads(g, k=K_SQUADS, seed=7)
        for si, sq in enumerate(squads):
            held = g[g[C.PLAYER_KEY].isin(sq)]
            for gw, wk in held.groupby("gameweek"):
                truth = optimise.best_xi(wk, "points")
                if truth is None:
                    continue
                ct = collections.Counter(truth["position"])
                td, tm, tf_ = ct["DEF"], ct["MID"], ct["FWD"]
                r = {"season": s, "squad": si, "gameweek": int(gw)}
                r["free_xp"] = value(optimise.best_xi(wk, "xp"))
                r["truthform_xp"] = value(fill(wk, "xp", td, tm, tf_))
                r["f343_xp"] = value(fill(wk, "xp", 3, 4, 3))
                for nm, mk in [("free_rand", lambda c: optimise.best_xi(wk, c)),
                               ("truthform_rand", lambda c: fill(wk, c, td, tm, tf_)),
                               ("f343_rand", lambda c: fill(wk, c, 3, 4, 3))]:
                    vs = [value(mk(c)) for c in shuffles]
                    r[nm] = np.nanmean(vs) if np.isfinite(vs).any() else np.nan
                rows.append(r)
        print(f"  {s} [{time.time()-t0:.0f}s]", flush=True)

    R = pd.DataFrame(rows).dropna()
    R.to_pickle(C.cache("fpl2_s75_formation.pkl"))
    print("\n" + "=" * 80)
    print(f"S75 -- FORMATION vs SELECTION (G={R.season.nunique()}, n={len(R):,})")
    print("=" * 80)
    print("\n  SELECTION EFFECT (xp fill minus random fill), pts/season\n")
    print(f'{"season":<10}{"free":>12}{"truthform":>12}{"f343":>12}'
          f'{"formation cost":>17}')
    for s, g in R.groupby("season"):
        fr = (g.free_xp - g.free_rand).mean() * 38
        tfm = (g.truthform_xp - g.truthform_rand).mean() * 38
        f3 = (g.f343_xp - g.f343_rand).mean() * 38
        fc_ = (g.free_xp - g.truthform_xp).mean() * 38
        mark = "  <--" if s == "2024-25" else ""
        print(f'{s:<10}{fr:>+12.1f}{tfm:>+12.1f}{f3:>+12.1f}{fc_:>+17.1f}{mark}')
    print("\n  POOLED, season-clustered:")
    for nm, a, b in [("free", "free_xp", "free_rand"),
                     ("truthform", "truthform_xp", "truthform_rand"),
                     ("f343", "f343_xp", "f343_rand")]:
        r = clustered(R[a] - R[b], R.season)
        print(f'    selection under {nm:<10}: {r["mean"]:>+7.1f}  t {r["t"]:>6.2f}  '
              f'MDE {r["mde"]:>5.1f}  {r["wins"]}/{r["G"]}')
    r = clustered(R.free_xp - R.truthform_xp, R.season)
    print(f'    formation cost        : {r["mean"]:>+7.1f}  t {r["t"]:>6.2f}  '
          f'MDE {r["mde"]:>5.1f}  {r["wins"]}/{r["G"]}')
    r = clustered(R.f343_xp - R.free_xp, R.season)
    print(f'    f343_xp - free_xp     : {r["mean"]:>+7.1f}  t {r["t"]:>6.2f}  '
          f'MDE {r["mde"]:>5.1f}  {r["wins"]}/{r["G"]}   <- PLAYABLE')
    a = R[R.season.eq("2024-25")]
    print("\n  2024-25 SPECIFICALLY:")
    print(f'    selection, free formation      {(a.free_xp-a.free_rand).mean()*38:>+8.1f}')
    print(f'    selection, formation pinned    {(a.truthform_xp-a.truthform_rand).mean()*38:>+8.1f}')
    print(f'    selection, fixed 3-4-3         {(a.f343_xp-a.f343_rand).mean()*38:>+8.1f}')
    print(f'    cost of the formation choice   {(a.free_xp-a.truthform_xp).mean()*38:>+8.1f}')
    print(f'    3-4-3 instead of free          {(a.f343_xp-a.free_xp).mean()*38:>+8.1f}')
    print(f'\n  bar at G={R.season.nunique()}: |t| > {stats.t.ppf(0.975, R.season.nunique()-1):.2f}')
    print("\n  truthform USES HINDSIGHT and is a diagnostic, not a playable arm.")
    print(f"\ndone in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
