#!/usr/bin/env python3
"""
G4+G5: xG/xA attacking targets and an xGC team model. Logs per season.

TWO KINDS OF NUMBER ARE ANNOTATED BELOW, AND O69/O70 CONFLATED THEM.

MECHANISM 2's `a90max 0.289, xp max 5.04` are the LEGACY MODEL's values --
a comparison reference, which is why the label reads "legacy:". They were
never a baseline this script was meant to reproduce. G4's declared gate is
that predicted assists/90 max falls to ~0.44 (the sustained xA ceiling 0.315
scaled by the 1.39 conversion factor) and that xP max drops materially from
~11. Measured 2026-12-11: a90max 0.473-0.489, xp max 8.50-10.02 -- near the
0.44 target and well down from ~11. The legacy reference is kept below
BECAUSE it is the comparison, not because it is a target.

MECHANISM 1's `was 0.6036/0.6177/0.6177` IS a stale baseline, from a run
predating this engine. `fpl2` was first committed 2026-10-23 and this file
entered the repo 2026-10-29; no Python was committed before 2026-10-23, so
that engine is gone (O70). Current values are annotated alongside it.
"""
import pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fpl2 import config as C, data, features, model, rates, team   # noqa: E402
from sklearn.metrics import roc_auc_score                # noqa: E402

def main():
    t0 = time.time()
    # O69: `fpl2_features.pkl`/`fpl2_featnames.pkl` were READ here and
    # WRITTEN by nothing in the repo, so this script could not be run at all
    # once /tmp was cleared. They are exactly what `features.build` returns.
    # The recipe is INFERRED from how the frame is consumed, not recovered --
    # figures from this script may not reproduce ones recorded before the
    # artefact was lost.
    raw = data.load_raw()
    tf = team.team_fixtures(raw)
    feats, names = features.build_cached(data.build_panel(raw), tf)
    print(f"[{time.time()-t0:5.0f}s] team fixtures built", flush=True)

    print("\nMECHANISM 1 — clean-sheet model on xGC "
          "(pre-engine was 0.6036/0.6177/0.6177; "
          "fpl2 2026-12-11: 0.5923/0.6286/0.6246)", flush=True)
    for s in C.HOLDOUT_SEASONS:
        p = team.walk_forward(tf, s).dropna(subset=["conceded"])
        m = team.TeamModel().fit(tf[tf.season < s])
        print(f"  {s}: AUC {roc_auc_score((p.conceded==0).astype(int), p.clean_sheet_prob):.4f}"
              f"  CS pred {p.clean_sheet_prob.mean():.3f} actual {(p.conceded==0).mean():.3f}"
              f"  scale {m.scale:.3f}   [{time.time()-t0:5.0f}s]", flush=True)

    print("\nMECHANISM 2 — rate tails and xP tail "
          "(legacy: a90max 0.289, xp max 5.04; G4 target a90max ~0.44, "
          "xp max well below ~11)", flush=True)
    P = rates.RateModel.PREFIX
    res = {}
    for s in C.HOLDOUT_SEASONS:
        out = model.walk_forward(feats, tf, names, s)
        res[s] = out[["season","gameweek","player_code","position","team",
                      "cost","fixtures","points","xp","xp_raw"]]
        t = out[out.fixtures > 0]; hi = t[t.expected_minutes >= 60]
        print(f"  {s}: ratio {t.xp.sum()/t.points.sum():5.3f}"
              f"  spearman {t.xp.corr(t.points, method='spearman'):.4f}"
              f"  g90max {hi[P+'goals_per90'].max():.3f}"
              f"  a90max {hi[P+'assists_per90'].max():.3f}"
              f"  xp q99 {hi.xp.quantile(.99):5.2f} max {hi.xp.max():5.2f}"
              f"   [{time.time()-t0:5.0f}s]", flush=True)
    pickle.dump(res, open(C.cache("fpl2_xp.pkl"), "wb"))
    C.stamp(C.cache("fpl2_xp.pkl"), "run_g4.py")   # O73: the slot is shared
    print(f"\n[{time.time()-t0:5.0f}s] forecasts cached -> "
          f"{C.cache('fpl2_xp.pkl')}", flush=True)

if __name__ == "__main__":
    main()
