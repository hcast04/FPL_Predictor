#!/usr/bin/env python3
"""
O83: how often does the greedy transfer policy face an EXACT tie, and what is
the most that breaking those ties better could possibly be worth?

MOTIVATION. Replaying the GW15 decision (see O83 in the ledger) showed three
swaps sharing the top gain to machine precision -- `Muharemovic -> Thiaw`,
`Truffert -> Thiaw`, `N.Williams -> Thiaw`, all at +1.1836. `plan_gw.py` takes
`T.iloc[0]` after `sort_values("gain")`, and pandas' sort is stable, so the
winner was decided by squad iteration order. The GW15-18 horizon column
spanned +1.39 to +2.11 across those three, a range the tie-break is blind to.

WHAT THIS MEASURES, AND WHAT IT DOES NOT. The bench here is
`simulate.simulate_season`, whose greedy scores a swap as
`top[signal] - out[signal]`: a per-player difference. `plan_gw.py` scores it
as a RE-OPTIMISED XI+captain total, where ties are structural -- swapping a
bench player does not move the XI, so every such swap gains exactly the same.
These are different statistics and they tie at different rates. A null result
here therefore says nothing about `plan_gw.py` (R27, R109). Porting the
XI+captain objective into the simulator is a separate, larger experiment.

THE CEILING ARGUMENT. Rather than design a tie-break and test it, this runs an
ORACLE: among tied swaps, take whichever ends up scoring most, with full
hindsight over the rest of the season. No real rule can beat the oracle, so if
the oracle does not clear the bar, every real rule is refuted at once and none
needs to be built. The oracle is a max over branches, so it is non-negative by
construction and biased upward -- which is exactly what makes it safe to
refute with and useless to confirm with.

CONTROL. `run_season(panel, {})` must reproduce `simulate.simulate_season`'s
season total AND its transfer log, every season. The first draft of this file
debited the bank with the season-first cost instead of the week's cost; that
control caught it at +109 points in 2018-19 before any figure was reported.
`tests/test_tiebreak.py` pins it.
"""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fpl2 import (config as C, data, features, model,                # noqa: E402
                  optimise, rates, simulate, team, verify)
from sklearn.impute import SimpleImputer                             # noqa: E402
from sklearn.linear_model import PoissonRegressor                    # noqa: E402
from sklearn.pipeline import make_pipeline                           # noqa: E402
from sklearn.preprocessing import StandardScaler                     # noqa: E402

HOLDOUTS = ["2018-19", "2019-20", "2020-21", "2021-22",
            "2022-23", "2023-24", "2024-25", "2025-26"]
GRIDS = C.cache("fpl2_tiebreak_grids.pkl")
MIN_GAIN = 0.30                     # simulate.simulate_season's default
LEAF_CAP = 400                      # DFS budget per season
FLOOR = 150.0                       # R1 season-total noise floor

# Exact equality is the whole point: a "tie" here means two swaps whose gains
# are bit-identical, not merely close. A loose tolerance would manufacture
# ties that the sort never actually faced.
TIE_ATOL = 1e-12


class _WP:
    """Poisson wrapper, copied verbatim from `run_xi_signal.py`.

    Copied rather than imported because the bench must be the SAME model the
    8-season results were measured on; the median imputer is load-bearing
    (O79 lost an afternoon to retyping this one from memory and dropping it).
    """

    def __init__(self, est):
        self.pre = make_pipeline(SimpleImputer(strategy="median"),
                                 StandardScaler())
        self.est = est

    def fit(self, X, y, sample_weight=None):
        self.est.fit(self.pre.fit_transform(X), y, sample_weight=sample_weight)
        return self

    def predict(self, X):
        return self.est.predict(self.pre.transform(X))


# --------------------------------------------------------------------------
# the grids
# --------------------------------------------------------------------------
def _usable(grids) -> bool:
    """O77: a cache hit is only a hit if the thing in it is the thing wanted."""
    if not isinstance(grids, dict) or set(grids) != set(HOLDOUTS):
        return False
    need = {"gameweek", "cost", "position", "team", "xp", "points",
            "fixtures", C.PLAYER_KEY}
    return all(isinstance(g, pd.DataFrame) and not g.empty
               and need <= set(g.columns) for g in grids.values())


def build_grids(verbose: bool = True) -> dict:
    """Walk-forward forecasts for the eight holdout seasons.

    Setup mirrors `run_xi_signal.py` -- panel_us, understat features on,
    Poisson rates -- because that is the 8-season bench every other result in
    this family was measured on.
    """
    if GRIDS.exists():
        try:
            cached = pickle.load(open(GRIDS, "rb"))
        except Exception as e:                                   # noqa: BLE001
            print(f"! DISCARDING unreadable {GRIDS.name}: {type(e).__name__}")
        else:
            if _usable(cached):
                return cached
            print(f"! DISCARDING {GRIDS.name}: present but not the eight "
                  f"holdout grids this script needs; rebuilding.")

    t0 = time.time()
    rates._reg = lambda s=0: _WP(PoissonRegressor(alpha=1.0, max_iter=500))
    features.USE_UNDERSTAT_FEATURES = True
    panel = pd.read_pickle(C.require(
        C.cache("fpl2_panel_us.pkl"), produced_by="run_live_chip.py"))
    raw = data.load_raw(extended=True)
    raw["kickoff"] = pd.to_datetime(raw["kickoff_time"], errors="coerce",
                                    utc=True, format="ISO8601")
    tf = team.team_fixtures(raw)
    feats, names = features.build(panel, tf)

    grids = {}
    for s in HOLDOUTS:
        out = model.walk_forward(feats, tf, names, s)
        g = data.with_blanks(panel, s).merge(
            out[["season", "gameweek", C.PLAYER_KEY, "xp"]],
            on=["season", "gameweek", C.PLAYER_KEY], how="left")
        g["xp"] = g["xp"].fillna(0.0)
        # A blanked player scores exactly 0.0, which is what makes ties
        # possible at all: two blanked players are indistinguishable to a
        # policy that ranks on the signal alone.
        g.loc[g["fixtures"] <= 0, "xp"] = 0.0
        grids[s] = g
        if verbose:
            print(f"[{time.time()-t0:5.0f}s] {s}: {len(g):,} rows, "
                  f"{g.gameweek.nunique()} gw", flush=True)

    if not grids:
        raise RuntimeError("no grids were built; REFUSING to write an empty "
                           "cache (O77).")
    with open(GRIDS, "wb") as fh:
        pickle.dump(grids, fh)
    C.stamp(GRIDS, "run_tiebreak.py", seasons=HOLDOUTS,
            rows={s: int(len(g)) for s, g in grids.items()})
    return grids


# --------------------------------------------------------------------------
# the policy, instrumented
# --------------------------------------------------------------------------
def legal_swaps(nxt, squad, bank, cost, club, signal="xp"):
    """Every legal one-for-one swap, scored exactly as `simulate_season` does.

    Returns `(gain, out_code, in_code, cost_out, cost_in)` per swap.

    `cost_in` is read off the GAMEWEEK ROW, not from the season-first `cost`
    series. Those differ whenever a player's price moved, and using the
    season-first value hands the policy a bank it never had -- worth +109
    points in 2018-19 the one time this was wrong.
    """
    owned = nxt[nxt[C.PLAYER_KEY].isin(squad)]
    counts = club.reindex(squad).value_counts()
    out_rows = []
    for _, o in owned.iterrows():
        budget_for = bank + float(cost.get(o[C.PLAYER_KEY], 4.0))
        cand = nxt[nxt["position"].eq(o["position"])
                   & ~nxt[C.PLAYER_KEY].isin(squad)
                   & nxt["cost"].le(budget_for)]
        if cand.empty:
            continue
        top = cand.loc[cand[signal].idxmax()]
        if (top["team"] != o["team"]
                and counts.get(top["team"], 0) >= C.MAX_PER_CLUB):
            continue
        out_rows.append((float(top[signal]) - float(o[signal]),
                         o[C.PLAYER_KEY], top[C.PLAYER_KEY],
                         float(cost.get(o[C.PLAYER_KEY], 4.0)),
                         float(top["cost"])))
    return out_rows


def tied_at_top(cands, min_gain: float = MIN_GAIN):
    """The swaps sharing the best gain, or `[]` if none clears `min_gain`.

    Sorted by `(out, in)` so branching is reproducible. The SHIPPED pick is
    not this list's first element -- it is the first in iteration order --
    so callers that want to reproduce the shipped choice must ask for it.
    """
    if not cands:
        return []
    best = max(c[0] for c in cands)
    if best <= min_gain:
        return []
    return sorted([c for c in cands if np.isclose(c[0], best, rtol=0,
                                                  atol=TIE_ATOL)],
                  key=lambda c: (c[1], c[2]))


def shipped_pick(cands, min_gain: float = MIN_GAIN):
    """What `simulate_season` takes: the first swap, in iteration order, that
    attains the best gain. `gain > best_gain` is strict, so a later equal
    does not displace an earlier one."""
    tied = tied_at_top(cands, min_gain)
    if not tied:
        return None
    best = tied[0][0]
    return next(c for c in cands
                if np.isclose(c[0], best, rtol=0, atol=TIE_ATOL))


def run_season(panel, forced: dict, signal="xp", actual="points",
               budget=C.BUDGET, swaps_fn=None, rng=None):
    """One season of the greedy policy.

    `forced` maps a tie's ordinal (0, 1, 2, ...) to the index into
    `tied_at_top(...)` to take there. An absent ordinal takes the shipped
    pick, so `run_season(panel, {})` IS the shipped policy.

    `swaps_fn` supplies the GAIN FUNCTION and defaults to `legal_swaps`, the
    simulator's own `top[signal] - out[signal]`. O84 passes the planner's
    re-optimised XI+captain gain here instead. Everything else -- the squad,
    the bank, the club cap, the threshold, the scoring -- is held fixed, so
    a difference between two runs is a difference between gain functions and
    nothing else.

    Returns `(total, tie_sizes, transfer_log)`.
    """
    swaps_fn = legal_swaps if swaps_fn is None else swaps_fn
    # `rng` resolves unforced ties by COIN FLIP instead of iteration order.
    # It is the null for any tie-break claim: an oracle is a max over
    # branches and is therefore positive even when the branches carry no
    # information, so the spread of random tie-breaking is what says how
    # much of a ceiling is luck (O84).
    sq = simulate._opening_squad(panel, signal, 1, budget, 1.0)
    if sq is None or len(sq) != C.SQUAD_SIZE:
        return None
    squad = sq[C.PLAYER_KEY].tolist()
    cost = panel.groupby(C.PLAYER_KEY)["cost"].first()
    club = panel.groupby(C.PLAYER_KEY)["team"].first()
    bank = budget - float(cost.reindex(squad).sum())
    total, tie_sizes, log, k = 0.0, [], [], 0

    for gw in sorted(panel["gameweek"].unique()):
        week = panel[panel["gameweek"].eq(gw)]
        held = week[week[C.PLAYER_KEY].isin(squad)]
        value = optimise.xi_value(held, signal, actual=actual,
                                  captain_score=None)
        if np.isfinite(value):
            total += value

        nxt = panel[panel["gameweek"].eq(gw + 1)]
        if nxt.empty:
            continue
        cands = swaps_fn(nxt, squad, bank, cost, club, signal)
        tied = tied_at_top(cands)
        if not tied:
            continue
        if len(tied) > 1:
            tie_sizes.append(len(tied))
            if k in forced:
                pick = tied[forced[k]]
            elif rng is not None:
                pick = tied[int(rng.integers(len(tied)))]
            else:
                pick = shipped_pick(cands)
            k += 1
        else:
            pick = tied[0]
        _, a, b, ca, cb = pick
        squad = [b if x == a else x for x in squad]
        bank += ca - cb
        log.append((int(gw) + 1, a, b))
    return total, tie_sizes, log


def search(panel, leaf_cap: int = LEAF_CAP, swaps_fn=None):
    """DFS over every tied option, including ties an earlier choice creates.

    Returns `(best_total, leaves, capped)`. A capped search is a LOWER bound
    on the ceiling -- still enough to refute, never enough to confirm.
    """
    best, leaves, capped, seen = -np.inf, 0, False, set()
    stack = [{}]
    while stack:
        if leaves >= leaf_cap:
            capped = True
            break
        forced = stack.pop()
        key = tuple(sorted(forced.items()))
        if key in seen:
            continue
        seen.add(key)
        r = run_season(panel, forced, swaps_fn=swaps_fn)
        if r is None:
            continue
        total, tie_sizes, _ = r
        leaves += 1
        best = max(best, total)
        for i, n in enumerate(tie_sizes):
            if i in forced:
                continue
            for j in range(1, n):
                nf = dict(forced)
                nf[i] = j
                stack.append(nf)
            break
    return best, leaves, capped


# --------------------------------------------------------------------------
def main():
    t0 = time.time()
    grids = build_grids()
    print(f"[{time.time()-t0:5.0f}s] grids ready\n", flush=True)

    rows, census, ok = [], [], True
    for s in HOLDOUTS:
        g = grids[s]
        ship = simulate.simulate_season(g, "xp")
        base, tie_sizes, log = run_season(g, {})
        ship_log = [(gw, a, b) for gw, a, b, _ in ship.transfer_log]
        same = np.isclose(base, ship.total, atol=1e-9) and log == ship_log
        ok &= same
        if not same:
            print(f"  {s}: *** CONTROL FAILED *** replay {base:.1f} vs shipped "
                  f"{ship.total:.1f}, logs equal {log == ship_log}", flush=True)
            continue
        best, leaves, capped = search(g)
        rows.append(dict(season=s, shipped=ship.total, oracle=best,
                         gain=best - ship.total, ties=len(tie_sizes),
                         transfers=len(log), leaves=leaves, capped=capped))
        census.extend(tie_sizes)
        print(f"[{time.time()-t0:5.0f}s] {s}: shipped {ship.total:7.1f} | "
              f"oracle {best:7.1f} | {best-ship.total:+6.1f} | "
              f"{len(tie_sizes)} tie(s) in {len(log)} transfers | "
              f"{leaves} leaves{' CAPPED' if capped else ''}", flush=True)

    if not ok:
        print("\nCONTROL FAILED: the instrumented replay does not reproduce "
              "simulate_season.\nIts tie counts describe a different policy. "
              "REFUSING to report them.")
        return 1

    R = pd.DataFrame(rows)
    n_tf = int(R.transfers.sum())
    print("\n" + "=" * 74)
    print("CONTROL PASSED: replay reproduces the shipped season total and "
          "transfer\nlog exactly, in all eight seasons.")
    print("=" * 74)
    print(R[["season", "shipped", "oracle", "gain", "ties", "transfers"]]
          .to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    print("\nTIE CENSUS")
    print(f"  committed transfers          : {n_tf}")
    print(f"  decisions facing a tie       : {len(census)} "
          f"({100*len(census)/n_tf:.1f}%)")
    for k in (2, 3):
        n = sum(1 for c in census if (c == k if k < 3 else c >= 3))
        print(f"  {'exactly 2' if k == 2 else '3 or more'} tied options  "
              f"       : {n}")

    d = R.gain.values
    G = len(R)
    st = verify.clustered(pd.Series(d), pd.Series(R.season.values))
    print("\nORACLE CEILING (hindsight; no real rule can beat it)")
    print(f"  mean {d.mean():+.1f} pts/season  (sd {d.std(ddof=1):.1f}, "
          f"range {d.min():+.1f}..{d.max():+.1f}, {int((d>0).sum())}/{G} "
          f"seasons improved)")
    print(f"  clustered se {st['se']:.1f} | t {st['t']:.2f} | p {st['p']:.3f}")
    print(f"  MDE (t-bar, {G-1} df) {st['mde']:.1f}    "
          f"[the old 2.8 bar: {st['mde_z']:.1f}]")
    print(f"  R1 season-total noise floor  {FLOOR:.1f}")
    verdict = ("REFUTED -- the ceiling is below the noise floor"
               if d.mean() < FLOOR else
               "NOT refuted -- the ceiling clears the floor; build a real rule")
    print(f"  -> {verdict}")
    if R.capped.any():
        print("  !! search capped in " + ", ".join(R[R.capped].season)
              + " -- those are LOWER bounds on the ceiling")

    print("\nSCOPE. This is the SIMULATOR's gain (top_xp - out_xp). "
          "`plan_gw.py`\nuses a re-optimised XI+captain gain, which ties far "
          "more often. This\nresult does not transfer to it (R109).")
    out = C.cache("fpl2_tiebreak.pkl")
    R.to_pickle(out)
    C.stamp(out, "run_tiebreak.py", seasons=HOLDOUTS,
            transfers=n_tf, ties=len(census),
            oracle_mean=float(d.mean()), floor=FLOOR)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
