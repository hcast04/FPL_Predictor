#!/usr/bin/env python3
"""
O86 control: is G3's gate movement about the TAIL, or about perturbing the
training targets at all?

G3 re-run on the current engine (`run_g3.py`) passed criterion 1 (3/3) and
moved the G1 margin from -67 to +33, a ~100-point swing. It did this while
its own stated mechanism did NOTHING: predicted xG/90 and xA/90 maxima are
byte-identical between arms, because the shipped sustained-rate ceiling (G6)
already clips predictions far below where G3's target cap sits.

A 100-point swing with no working mechanism is the shape of an artefact.
This measures it.

THE NULL. `rates.WINSOR_MODE = "random"` removes the SAME TOTAL MASS from the
targets as the declared winsorisation, from a random subset, by proportional
shrink -- leaving the upper tail INTACT. It matches the real intervention on
the one quantity that could plausibly drive a refit (how much target mass
moved) and differs on the one property G3's argument rests on (that the rows
touched are the extreme ones).

Five seeds, so the null has a SPREAD rather than a point. The question is not
"is the null's mean zero" but "is +33 inside the range an information-free
perturbation of the same size produces".

WHAT THE NULL CANNOT MATCH. Count. The tail arm clips 495 xG rows; the null
needs 3,960 to shed the same mass without flooring, because the mass is not
spread across the distribution -- it sits in a handful of rows with values
like 81.3 that no non-tail row can absorb. Two earlier null designs failed on
exactly this (subtracting the reductions at random rows moved 51 of 954 units
of mass; routing each reduction to a row able to absorb it reached ~68%).
Matching mass and count simultaneously is not possible here, and mass is the
one that drives a refit.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fpl2 import (config as C, data, features, legacy, model,       # noqa: E402
                  rates, simulate, team)
from run_g3 import captain_added, NOISE_FLOOR                       # noqa: E402

SEEDS = (0, 1, 2, 3, 4)
OUT = C.cache("fpl2_g3_null.pkl")


def main():
    t0 = time.time()
    panel = pd.read_pickle(C.require(C.cache("fpl2_panel_us.pkl"),
                                     produced_by="run_live_chip.py"))
    raw = data.load_raw(extended=True)
    raw["kickoff"] = pd.to_datetime(raw["kickoff_time"], errors="coerce",
                                    utc=True, format="ISO8601")
    tf = team.team_fixtures(raw)
    features.USE_UNDERSTAT_FEATURES = True
    feats, names = features.build(panel, tf)
    print(f"[{time.time()-t0:5.0f}s] setup", flush=True)

    arms = [("baseline", False, "tail", 0), ("tail", True, "tail", 0)]
    arms += [(f"random{s}", True, "random", s) for s in SEEDS]

    rows, outs = [], {}
    for arm, flag, mode, seed in arms:
        rates.WINSOR_TARGETS, rates.WINSOR_MODE, rates.WINSOR_SEED = \
            flag, mode, seed
        for s in C.HOLDOUT_SEASONS:
            out = model.walk_forward(feats, tf, names, s)
            g = data.with_blanks(panel, s).merge(
                out[["season", "gameweek", C.PLAYER_KEY, "xp"]],
                on=["season", "gameweek", C.PLAYER_KEY], how="left")
            g["xp"] = g["xp"].fillna(0.0)
            g.loc[g["fixtures"] <= 0, "xp"] = 0.0
            outs[(arm, s)] = g[["season", "gameweek", C.PLAYER_KEY, "xp",
                                "fixtures", "points"]].copy()
            rows.append(dict(arm=arm, season=s, cap_added=captain_added(g)))
            print(f"[{time.time()-t0:5.0f}s] {arm:9s} {s}: captain-added "
                  f"{rows[-1]['cap_added']:6.0f}", flush=True)
    rates.WINSOR_TARGETS, rates.WINSOR_MODE, rates.WINSOR_SEED = \
        False, "tail", 0                       # leave the module as shipped

    # ---- G1 margins, every arm on identical rows -------------------------
    marg = []
    for s in C.HOLDOUT_SEASONS:
        grid = legacy.attach(data.with_blanks(panel, s)).rename(
            columns={"xp": "xp_legacy"})
        for arm, *_ in arms:
            nx = outs[(arm, s)][["season", "gameweek", C.PLAYER_KEY, "xp"]]
            grid = grid.merge(nx.rename(columns={"xp": f"xp_{arm}"}),
                              on=["season", "gameweek", C.PLAYER_KEY],
                              how="left")
            grid[f"xp_{arm}"] = grid[f"xp_{arm}"].fillna(0.0)
        blank = grid["fixtures"] <= 0
        for c in [f"xp_{a[0]}" for a in arms] + ["xp_legacy"]:
            grid.loc[blank, c] = 0.0
        leg = simulate.simulate_season(grid, "xp_legacy").total
        row = {"season": s, "legacy": leg}
        for arm, *_ in arms:
            row[arm] = simulate.simulate_season(grid, f"xp_{arm}").total - leg
        marg.append(row)
        print(f"[{time.time()-t0:5.0f}s] G1 {s}: " +
              "  ".join(f"{a[0]} {row[a[0]]:+.0f}" for a in arms), flush=True)

    M = pd.DataFrame(marg)
    R = pd.DataFrame(rows)

    print("\n" + "=" * 78)
    print("CRITERION 1 -- captain-added points, per season")
    print("=" * 78)
    piv = R.pivot(index="season", columns="arm", values="cap_added")
    base = piv["baseline"]
    delta = piv.drop(columns="baseline").sub(base, axis=0)
    print(delta.to_string(float_format=lambda x: f"{x:+.0f}"))
    nulls = [f"random{s}" for s in SEEDS]
    nd = delta[nulls].to_numpy().ravel()
    print(f"\n  tail arm wins 3/3                   : "
          f"{'YES' if (delta['tail'] > 0).all() else 'NO'}")
    print(f"  null arms winning 3/3               : "
          f"{sum(int((delta[n] > 0).all()) for n in nulls)}/{len(nulls)}")
    print(f"  tail mean delta                     : {delta['tail'].mean():+.1f}")
    print(f"  null delta: mean {nd.mean():+.1f}, sd {nd.std(ddof=1):.1f}, "
          f"range {nd.min():+.0f}..{nd.max():+.0f}")

    print("\n" + "=" * 78)
    print("CRITERION 2 -- G1 margin vs legacy, per season")
    print("=" * 78)
    print(M.to_string(index=False, float_format=lambda x: f"{x:+.0f}"))
    tail_m = float(M["tail"].mean())
    base_m = float(M["baseline"].mean())
    nm = np.array([float(M[n].mean()) for n in nulls])
    print(f"\n  baseline mean margin  {base_m:+.1f}")
    print(f"  tail     mean margin  {tail_m:+.1f}   "
          f"(swing {tail_m-base_m:+.1f})")
    print(f"  null     mean margin  {nm.mean():+.1f} "
          f"(sd {nm.std(ddof=1):.1f}, range {nm.min():+.1f}..{nm.max():+.1f})")
    print(f"           null swings  " +
          ", ".join(f"{x-base_m:+.0f}" for x in nm))
    print(f"  R1 season-total noise floor {NOISE_FLOOR:.0f}")

    inside = nm.min() - 1e-9 <= tail_m <= nm.max() + 1e-9
    print()
    if inside:
        print("  => The tail arm's margin sits INSIDE the range an "
              "information-free\n     perturbation of the same mass produces. "
              "The ~100-point swing is\n     NOT evidence for the tail "
              "mechanism.")
    else:
        print("  => The tail arm's margin sits OUTSIDE the null range. The "
              "swing is not\n     explained by perturbation size alone.")
    print("     (G3's verdict is unchanged either way: criterion 2 needs "
          "3/3 and\n      a mean margin above +148.)")

    pd.concat([R.assign(kind="cap_added"),
               M.melt(id_vars=["season", "legacy"], var_name="arm",
                      value_name="margin").assign(kind="g1")],
              ignore_index=True).to_pickle(OUT)
    C.stamp(OUT, "run_g3_null.py", seeds=list(SEEDS),
            tail_margin=tail_m, baseline_margin=base_m,
            null_margin_mean=float(nm.mean()),
            null_margin_range=[float(nm.min()), float(nm.max())],
            tail_inside_null=bool(inside))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
