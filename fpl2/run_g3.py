#!/usr/bin/env python3
"""
G3 reimplemented (O86): winsorise the per-90 rate TRAINING TARGETS.

G3 was declared 2026-10-20, recorded as a FAIL, and its implementing code was
never committed. O71 listed it among seven frozen gates -- six of them FAILs,
which is R93's asymmetric loss: a rejected idea nobody can re-check.

THE GATE, COPIED FROM THE LEDGER, NOT RESTATED:

  Change: winsorise each per-90 training target at the 99th percentile of the
  same quantity computed among players with >= 60 minutes. Nothing else
  changes.

  PASS requires, in order:
    1. Component gate: captain-added points improve in ALL THREE holdout
       seasons on a frozen shared squad.
    2. Then G1 unchanged: beat legacy in all three seasons, mean margin > +148.

  Declared in advance: the winsorising quantile is 0.99 and the minutes
  threshold is 60. If the idea only works after tuning those, that is a FAIL.

`rates.WINSOR_TARGETS` implements exactly that and nothing else. Both
constants are the declared ones and this script does not sweep them.

THIS IS A FRESH TEST, NOT A REPRODUCTION (R94). Three things differ from
2026-10-20 and all three are material:

  * No Python was committed before 2026-10-23 (O70), so the engine that
    produced the recorded FAIL no longer exists.
  * The engine now trains on xG/90 and xA/90 (G4's change), not goals/90 and
    assists/90. "The per-90 training targets" therefore means something else
    than it did when G3 was written.
  * The engine now CLIPS PREDICTIONS at a per-position sustained-rate ceiling
    (`rates.rate_caps`, G6). That is precisely the defect recorded as G3's
    second cause of death -- "capping targets does not cap predictions" --
    and it has since been fixed independently. G3's mechanism is being
    re-tested on an engine that already has the thing it lacked.

So a FAIL here is not a confirmation of the 2026-10-20 FAIL, and a PASS would
not overturn it. Both would be statements about the current engine.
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

NOISE_FLOOR = 148.0                 # G1's declared bar, unchanged
OUT = C.cache("fpl2_g3.pkl")


def captain_added(out: pd.DataFrame) -> float:
    """Points scored by argmax(xp), summed over the season.

    The "frozen shared squad" of the declaration: no transfers, no budget --
    the armband is read off the whole pool, so the number isolates the signal
    at the top of the ranking, which is what G3 was aimed at. Copied in shape
    from `run_family_sweep.metrics` so it is the project's existing
    definition rather than a new one.
    """
    t = out[out["fixtures"] > 0]
    pts = []
    for gw, g in t.groupby("gameweek"):
        if len(g) < 50:
            continue
        pts.append(float(g.loc[g["xp"].idxmax(), "points"]))
    return float(np.sum(pts))


def tail(out: pd.DataFrame) -> dict:
    """The mechanism numbers the declaration argued from."""
    t = out[out["fixtures"] > 0]
    return {
        "xg90_max": float(pd.to_numeric(t.get("pred_xg_per90"),
                                        errors="coerce").max()),
        "xa90_max": float(pd.to_numeric(t.get("pred_xa_per90"),
                                        errors="coerce").max()),
        "goals90_max": float(pd.to_numeric(t.get("pred_goals_per90"),
                                           errors="coerce").max()),
        "assists90_max": float(pd.to_numeric(t.get("pred_assists_per90"),
                                             errors="coerce").max()),
        "xp_max": float(pd.to_numeric(t["xp"], errors="coerce").max()),
    }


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

    # ---- what the declared cap actually is, and whether it binds ----------
    train = panel[panel["season"].lt(min(C.HOLDOUT_SEASONS))]
    caps = rates.target_caps(train)
    base_t = rates.build_targets(train, _winsor=False)
    sel = base_t[(base_t["fixtures"] > 0)
                 & (pd.to_numeric(base_t["minutes"], errors="coerce")
                    >= rates.WINSOR_MIN_MINUTES)]
    print("\nTHE DECLARED CAP, AND HOW OFTEN IT BINDS")
    print(f"  quantile {rates.WINSOR_QUANTILE}, minutes >= "
          f"{rates.WINSOR_MIN_MINUTES:.0f}, pooled (as declared)")
    for name, cap in caps.items():
        v = pd.to_numeric(base_t.get(name), errors="coerce")
        n_over = int((v > cap).sum())
        n_tot = int(v.notna().sum())
        print(f"    {name:14s} cap {cap:7.3f}   clips {n_over:6,} of "
              f"{n_tot:7,} training rows ({100*n_over/max(n_tot,1):.2f}%)")
    rc = rates.rate_caps(train)
    print("  for contrast, the SHIPPED sustained ceiling applied to "
          "PREDICTIONS (G6):")
    for pos in sorted(rc):
        bits = "  ".join(f"{k}={rc[pos][k]:.3f}" for k in sorted(rc[pos])
                         if k in ("xg_per90", "xa_per90"))
        print(f"    {pos}: {bits}")

    # ---- the two arms ----------------------------------------------------
    rows, outs = [], {}
    for arm, flag in (("baseline", False), ("winsorised", True)):
        rates.WINSOR_TARGETS = flag
        for s in C.HOLDOUT_SEASONS:
            out = model.walk_forward(feats, tf, names, s)
            g = data.with_blanks(panel, s).merge(
                out[["season", "gameweek", C.PLAYER_KEY, "xp",
                     "pred_xg_per90", "pred_xa_per90",
                     "pred_goals_per90", "pred_assists_per90"]],
                on=["season", "gameweek", C.PLAYER_KEY], how="left")
            g["xp"] = g["xp"].fillna(0.0)
            g.loc[g["fixtures"] <= 0, "xp"] = 0.0
            outs[(arm, s)] = g[["season", "gameweek", C.PLAYER_KEY, "xp",
                                "fixtures", "points"]].copy()
            rows.append(dict(arm=arm, season=s, cap_added=captain_added(g),
                             **tail(g)))
            print(f"[{time.time()-t0:5.0f}s] {arm:10s} {s}: "
                  f"captain-added {rows[-1]['cap_added']:6.0f} | "
                  f"xp max {rows[-1]['xp_max']:5.2f} | "
                  f"xg90 max {rows[-1]['xg90_max']:.3f} | "
                  f"xa90 max {rows[-1]['xa90_max']:.3f}", flush=True)
    rates.WINSOR_TARGETS = False            # leave the module as shipped

    R = pd.DataFrame(rows)
    print("\n" + "=" * 74)
    print("MECHANISM -- the tail the declaration argued from")
    print("=" * 74)
    print(R.pivot(index="season", columns="arm",
                  values=["xg90_max", "xa90_max", "xp_max"])
          .to_string(float_format=lambda x: f"{x:.3f}"))

    # ---- criterion 1: the component gate ---------------------------------
    piv = R.pivot(index="season", columns="arm", values="cap_added")
    piv["delta"] = piv["winsorised"] - piv["baseline"]
    wins = int((piv["delta"] > 0).sum())
    c1 = wins == len(C.HOLDOUT_SEASONS)
    print("\n" + "=" * 74)
    print("CRITERION 1 (component gate) -- captain-added points, frozen pool")
    print("=" * 74)
    print(piv.to_string(float_format=lambda x: f"{x:+.0f}"))
    print(f"\n  improves in all three seasons : {'YES' if c1 else 'NO'} "
          f"({wins}/{len(C.HOLDOUT_SEASONS)})")

    # ---- criterion 2: G1, only if 1 passes -------------------------------
    print("\n" + "=" * 74)
    print("CRITERION 2 (G1) -- beat legacy 3/3, mean margin > +148")
    print("=" * 74)
    if not c1:
        print("  NOT EVALUATED. The gate is ordered: criterion 1 gates "
              "criterion 2.\n  Running G1 anyway and reporting it would be "
              "the gate-tuning this\n  ledger forbids -- a second chance at "
              "a bar the idea already missed.")
        g1 = None
    else:
        # Built exactly as run_gate_g1.build_comparison_panels does: legacy
        # is attached to a CLEAN panel and the arm's signal merged in under
        # its own name. Attaching legacy to a frame that already carries an
        # `xp` column collides and leaves neither signal addressable.
        marg = []
        for s in C.HOLDOUT_SEASONS:
            grid = legacy.attach(data.with_blanks(panel, s)).rename(
                columns={"xp": "xp_legacy"})
            row = {"season": s}
            for arm in ("baseline", "winsorised"):
                nx = outs[(arm, s)][["season", "gameweek", C.PLAYER_KEY,
                                     "xp"]].rename(columns={"xp": f"xp_{arm}"})
                grid = grid.merge(nx, on=["season", "gameweek", C.PLAYER_KEY],
                                  how="left")
                grid[f"xp_{arm}"] = grid[f"xp_{arm}"].fillna(0.0)
            blank = grid["fixtures"] <= 0
            for c in ("xp_legacy", "xp_baseline", "xp_winsorised"):
                grid.loc[blank, c] = 0.0
            leg = simulate.simulate_season(grid, "xp_legacy").total
            for arm in ("baseline", "winsorised"):
                row[arm] = simulate.simulate_season(grid, f"xp_{arm}").total
                row[f"margin_{arm}"] = row[arm] - leg
            row["legacy"] = leg
            marg.append(row)
            print(f"  {s}: legacy {leg:7.0f} | baseline {row['baseline']:7.0f} "
                  f"({row['margin_baseline']:+6.0f}) | winsorised "
                  f"{row['winsorised']:7.0f} ({row['margin_winsorised']:+6.0f})",
                  flush=True)
        M = pd.DataFrame(marg)
        g1 = (bool((M.margin_winsorised > 0).all())
              and float(M.margin_winsorised.mean()) > NOISE_FLOOR)
        print(f"\n  winsorised wins 3/3 : "
              f"{'YES' if (M.margin_winsorised>0).all() else 'NO'}"
              f"   mean margin {M.margin_winsorised.mean():+.0f} vs bar "
              f"{NOISE_FLOOR:+.0f}")
        print(f"  (baseline, for context: "
              f"{int((M.margin_baseline>0).sum())}/3, mean "
              f"{M.margin_baseline.mean():+.0f})")

    verdict = "PASS" if (c1 and g1) else "FAIL"
    print("\n" + "=" * 74)
    print(f"  => G3 {verdict}")
    print("=" * 74)
    print("  This judges the CURRENT engine. The 2026-10-20 FAIL was measured")
    print("  on an engine that no longer exists, trained on different targets,")
    print("  and without the prediction-side ceiling G3 was missing (R94).")

    R.to_pickle(OUT)
    C.stamp(OUT, "run_g3.py", quantile=rates.WINSOR_QUANTILE,
            min_minutes=rates.WINSOR_MIN_MINUTES, caps=caps,
            criterion_1=bool(c1), criterion_2=g1, verdict=verdict)
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
