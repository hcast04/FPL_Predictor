#!/usr/bin/env python3
"""
O79 -- what hindsight regret does a WELL-CALIBRATED process generate?

S76 recorded, without interpretation, that over GW1-15 of 2026-27 the user's
captain was never the squad's top scorer and the XI was never optimal: 121
points of XI-selection regret and 134 of captaincy regret, 255 in all, 17.0
per gameweek. Those numbers look alarming and mean nothing on their own. No
process hits either target often.

**The shuffle null itself is NOT re-run here.** S72b already measured it on
eight seasons -- a random legal XI costs 207.0 pts/season against the shipped
xp ordering (t 11.75, 8/8), and S73b split that into XI 121.2 and armband
79.9. Whether the ordering carries signal is settled. What was never done is
the other half: taking the HINDSIGHT gap those runs also measured and asking
where a particular fifteen-gameweek stretch sits inside it.

So this script is a benchmark, not an experiment:

  1. COMBINED, free. `fpl2_s72_xi_signal.pkl` already holds `hindsight` and
     `xp` per (squad, gameweek) for eight seasons. The gap between them IS
     the regret statistic. Its distribution over 15-gameweek windows is the
     reference the observation needed.

  2. DECOMPOSED, re-scored. The cached frames carry no hindsight arm for the
     XI and armband separately, so the eight-season walk-forward is re-run
     and three quantities are scored per (squad, gameweek):

        xi_xp      points of the XI that xp picks        (no armband)
        xi_best    points of the best XI by realised points
        cap_xp     realised points of xp's captain
        cap_best   best realised points inside xi_best

     XI regret = xi_best - xi_xp, captaincy regret = cap_best - cap_xp.
     Defined EXACTLY as they were for the live squad in S76, so the two are
     comparable -- and deliberately needing no xp on the observed side,
     because the GW1-14 forecasts are gone (O76 only began archiving at
     GW15).

  3. OBSERVED. The same two quantities for the real squad, from the FPL API.

CAVEAT, AND IT BOUNDS EVERYTHING BELOW. The null is built from
`measure.neutral_squads` -- twelve simulator squads per season, not the
user's. Squad composition drives the hindsight gap: a squad of high-variance
differentials leaves more on the table than a template one, whoever picks
the XI. This says where the observation sits among PLAUSIBLE squads, not
among replicas of this one. It is a reference band, not a significance test.

    FPL_ENTRY=<id> OMP_NUM_THREADS=4 python fpl2/run_regret_bench.py [--combined-only]
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fpl2 import (config as C, data, features, measure,  # noqa: E402
                  model, optimise, rates, team)

API = "https://fantasy.premierleague.com/api"
HDR = {"User-Agent": "Mozilla/5.0"}
ENTRY = int(os.environ.get("FPL_ENTRY") or 0)   # export FPL_ENTRY=<your team id>
S72_CACHE = C.cache("fpl2_s72_xi_signal.pkl")
OUT = C.cache("fpl2_regret_bench.pkl")
K_SQUADS = 12
HOLDOUTS = ["2018-19", "2019-20", "2020-21", "2021-22",
            "2022-23", "2023-24", "2024-25", "2025-26"]
WINDOW = 15                      # the length of the stretch being judged
POS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}


def get(u):
    return json.load(urllib.request.urlopen(
        urllib.request.Request(u, headers=HDR), timeout=60))


class _WP:
    """
    Poisson wrapper. Copied VERBATIM from `run_xi_signal.py`, because the
    null this script benchmarks against is the one that script produced --
    a different preprocessing pipeline is a different model and the two
    would not be comparable.

    The median imputer is not decoration: written from memory without it,
    the first run of this script died on
    `ValueError: Input X contains NaN` after 35 seconds of setup.
    """

    def __init__(self, est):
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        self.pre = make_pipeline(SimpleImputer(strategy="median"),
                                 StandardScaler())
        self.est = est

    def fit(self, X, y, sample_weight=None):
        self.est.fit(self.pre.fit_transform(X), y, sample_weight=sample_weight)
        return self

    def predict(self, X):
        return self.est.predict(self.pre.transform(X))


def windows(df, value: str, by=("season", "squad"), n: int = WINDOW,
            start_at: int | None = None):
    """Mean of `value` over every run of `n` consecutive gameweeks."""
    out = []
    for key, g in df.groupby(list(by)):
        g = g.sort_values("gameweek")
        v, gw = g[value].to_numpy(), g["gameweek"].to_numpy()
        for i in range(len(v) - n + 1):
            if start_at is not None and int(gw[i]) != start_at:
                continue
            out.append({"season": key[0], "squad": key[1],
                        "start": int(gw[i]), "mean": float(v[i:i + n].mean())})
    return pd.DataFrame(out)


def place(obs: float, d: pd.Series, label: str):
    pct = float((d < obs).mean() * 100)
    z = (obs - d.mean()) / d.std()
    print(f"    {label:<22} n={len(d):>5}  mean {d.mean():6.2f}  sd {d.std():5.2f}"
          f"   ->  percentile {pct:5.1f}   z {z:+.2f}")
    return pct, z


# ---------------------------------------------------------------- combined
def combined_null() -> pd.DataFrame:
    R = pd.read_pickle(C.require(S72_CACHE, "run_xi_signal.py"))
    R = R.copy()
    R["gap"] = R["hindsight"] - R["xp"]
    print(f"  S72b cache: {len(R):,} squad-gameweeks over "
          f"{R.season.nunique()} seasons")
    print(f"  hindsight - xp : mean {R.gap.mean():.2f}  sd {R.gap.std():.2f}"
          f"  median {R.gap.median():.2f}  (points per gameweek)")
    print("\n  per season:")
    print(R.groupby("season").gap.agg(["mean", "std", "size"]).round(2).to_string())
    return R


# -------------------------------------------------------------- decomposed
def _regret_rows(g: pd.DataFrame, squads: list) -> pd.DataFrame:
    rows = []
    for si, squad in enumerate(squads):
        held_all = g[g[C.PLAYER_KEY].isin(squad)]
        for gw, week in held_all.groupby("gameweek", sort=True):
            xi_xp = optimise.best_xi(week, "xp")
            xi_best = optimise.best_xi(week, "points")
            if xi_xp is None or xi_best is None:
                continue
            cap_xp = float(xi_xp.loc[xi_xp["xp"].idxmax(), "points"])
            rows.append({
                "squad": si, "gameweek": int(gw),
                "xi_xp": float(xi_xp["points"].sum()),
                "xi_best": float(xi_best["points"].sum()),
                "cap_xp": cap_xp,
                "cap_best": float(xi_best["points"].max()),
            })
    return pd.DataFrame(rows)


def decomposed_null() -> pd.DataFrame:
    t0 = time.time()
    from sklearn.linear_model import PoissonRegressor
    rates._reg = lambda s=0: _WP(PoissonRegressor(alpha=1.0, max_iter=500))
    features.USE_UNDERSTAT_FEATURES = True
    panel = pd.read_pickle(C.require(C.cache("fpl2_panel_us.pkl"),
                                     "run_live_chip.py"))
    raw = data.load_raw(extended=True)
    raw["kickoff"] = pd.to_datetime(raw["kickoff_time"], errors="coerce",
                                    utc=True, format="ISO8601")
    tf = team.team_fixtures(raw)
    feats, names = features.build(panel, tf)
    print(f"  [{time.time()-t0:5.0f}s] setup", flush=True)

    frames = []
    for s in HOLDOUTS:
        out = model.walk_forward(feats, tf, names, s)
        g = data.with_blanks(panel, s).merge(
            out[["season", "gameweek", C.PLAYER_KEY, "xp"]],
            on=["season", "gameweek", C.PLAYER_KEY], how="left")
        g["xp"] = g["xp"].fillna(0.0)
        g.loc[g["fixtures"] <= 0, ["xp", "points"]] = 0.0
        # seed 7 and k 12 reproduce S72b's squads exactly
        squads = measure.neutral_squads(g, k=K_SQUADS, seed=7)
        if not squads:
            print(f"  {s}: no squads", flush=True)
            continue
        r = _regret_rows(g, squads)
        r["season"] = s
        frames.append(r)
        print(f"  {s}: XI regret {(r.xi_best-r.xi_xp).mean():5.2f}  "
              f"captaincy regret {(r.cap_best-r.cap_xp).mean():5.2f}"
              f"   [{time.time()-t0:.0f}s]", flush=True)
    if not frames:
        raise RuntimeError("no season produced squads; nothing to benchmark")
    D = pd.concat(frames, ignore_index=True)
    D["xi_regret"] = D.xi_best - D.xi_xp
    D["cap_regret"] = D.cap_best - D.cap_xp
    D["total_regret"] = D.xi_regret + D.cap_regret
    D.to_pickle(OUT)
    C.stamp(OUT, "run_regret_bench.py", seasons=HOLDOUTS, squads=K_SQUADS,
            rows=int(len(D)))
    return D


# ---------------------------------------------------------------- observed
def observed(last_gw: int):
    boot = get(f"{API}/bootstrap-static/")
    EP = {e["id"]: (e["web_name"], POS[e["element_type"]]) for e in boot["elements"]}
    rows = []
    for gw in range(1, last_gw + 1):
        pk = get(f"{API}/entry/{ENTRY}/event/{gw}/picks/")
        lv = {e["id"]: e["stats"]["total_points"]
              for e in get(f"{API}/event/{gw}/live/")["elements"]}
        d = pd.DataFrame([{"position": EP[p["element"]][1],
                           "mult": p["multiplier"],
                           "points": lv.get(p["element"], 0)}
                          for p in pk["picks"]])
        xi = d[d.mult > 0]
        cap = d[d.mult >= 2]
        xi_best = optimise.best_xi(d.assign(**{C.PLAYER_KEY: range(len(d))}),
                                   "points")
        rows.append({"gameweek": gw, "season": "2026-27", "squad": 0,
                     "chip": pk.get("active_chip") or "",
                     "xi_xp": float(xi.points.sum()),
                     "xi_best": float(xi_best["points"].sum()),
                     "cap_xp": float(cap.points.iloc[0]) if len(cap) else 0.0,
                     "cap_best": float(xi_best["points"].max())})
    O = pd.DataFrame(rows)
    O["xi_regret"] = O.xi_best - O.xi_xp
    O["cap_regret"] = O.cap_best - O.cap_xp
    O["total_regret"] = O.xi_regret + O.cap_regret
    return O


def main():
    combined_only = "--combined-only" in sys.argv
    print("=" * 72)
    print("1. COMBINED NULL -- hindsight minus xp, from the S72b cache")
    print("=" * 72)
    R = combined_null()

    print("\n" + "=" * 72)
    print(f"2. REFERENCE BAND for a {WINDOW}-gameweek stretch")
    print("=" * 72)
    W = windows(R, "gap")
    E = windows(R, "gap", start_at=1)
    for lab, d in (("any start", W["mean"]), ("GW1-15 only", E["mean"])):
        q = np.percentile(d, [5, 25, 50, 75, 95])
        print(f"  {lab:<12} n={len(d):>5}  mean {d.mean():6.2f}  sd {d.std():5.2f}"
              f"   5/25/50/75/95: {np.round(q, 2)}")

    D = None
    if not combined_only:
        print("\n" + "=" * 72)
        print("3. DECOMPOSED NULL -- XI and armband separately, 8 seasons")
        print("=" * 72)
        D = decomposed_null()
        print(f"\n  pooled: XI {D.xi_regret.mean():.2f}  "
              f"captaincy {D.cap_regret.mean():.2f}  "
              f"total {D.total_regret.mean():.2f} pts/gameweek")
        print(f"  share:  XI {100*D.xi_regret.mean()/D.total_regret.mean():.1f}%"
              f"  captaincy "
              f"{100*D.cap_regret.mean()/D.total_regret.mean():.1f}%")

        # NEGATIVE CONTROL ON THE HARNESS. This re-score reaches the same
        # quantity as the cached S72b frame by a different route -- there,
        # `optimise.xi_value` scored XI and armband together; here they are
        # scored apart and added. If the two disagree, the decomposition is
        # not a decomposition of the thing being benchmarked and nothing
        # below means anything.
        delta = abs(D.total_regret.mean() - R.gap.mean())
        print(f"\n  additivity vs the S72b cache: "
              f"{D.total_regret.mean():.4f} vs {R.gap.mean():.4f}  "
              f"|diff| {delta:.4f}")
        if delta > 1e-6:
            raise RuntimeError(
                f"the decomposition does not reproduce the combined "
                f"instrument (|diff| {delta:.6f}). XI + captaincy must equal "
                f"hindsight - xp by construction; it does not, so one of the "
                f"two is measuring something else and the percentiles below "
                f"would be meaningless.")
        print("    -> exact. The split is a split OF the benchmarked quantity.")

    if not ENTRY:
        print("\n(no FPL_ENTRY set -- observed section skipped)")
        return
    boot = get(f"{API}/bootstrap-static/")
    last = max((e["id"] for e in boot["events"]
                if e.get("finished") and e.get("data_checked")), default=0)
    print("\n" + "=" * 72)
    print(f"4. OBSERVED -- your squad, GW1-{last}")
    print("=" * 72)
    O = observed(last)
    n = len(O)
    print(f"  XI regret        {O.xi_regret.sum():6.0f} total "
          f"({O.xi_regret.mean():5.2f}/gw)")
    print(f"  captaincy regret {O.cap_regret.sum():6.0f} total "
          f"({O.cap_regret.mean():5.2f}/gw)")
    print(f"  TOTAL            {O.total_regret.sum():6.0f} total "
          f"({O.total_regret.mean():5.2f}/gw)")

    print("\n  COMBINED, against the reference band:")
    place(O.total_regret.mean(), W["mean"], "any 15-gw window")
    place(O.total_regret.mean(), E["mean"], "GW1-15 windows")

    if D is not None:
        print("\n  DECOMPOSED:")
        for col, lab in (("xi_regret", "XI regret"),
                         ("cap_regret", "captaincy regret")):
            w = windows(D, col, n=n)
            place(O[col].mean(), w["mean"], lab)
    print("\n  A percentile is NOT a p-value. The null is built from neutral\n"
          "  simulator squads, not yours, and squad composition drives the\n"
          "  hindsight gap. This is a reference band.")


if __name__ == "__main__":
    main()
