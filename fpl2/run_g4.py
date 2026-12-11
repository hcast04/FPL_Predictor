#!/usr/bin/env python3
"""
G4+G5: xG/xA attacking targets and an xGC team model. Logs per season.

The figures this script used to carry as its baseline -- clean-sheet AUC
0.6036/0.6177/0.6177, a90max 0.289, xp max 5.04 -- were measured 2026-10-20
by the PREDECESSOR ENGINE. `fpl2` was first committed 2026-10-23 and this
file entered the repo 2026-10-29, nine days after the numbers annotated in
it. No Python was ever committed before 2026-10-23, so that engine is gone
and those figures cannot be reproduced here by any configuration (O70).

They have been replaced below by values measured on this engine 2026-12-11.
Do not compare a run of this script to anything dated before 2026-10-23.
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
          "(fpl2 2026-12-11: 0.5923/0.6286/0.6246)", flush=True)
    for s in C.HOLDOUT_SEASONS:
        p = team.walk_forward(tf, s).dropna(subset=["conceded"])
        m = team.TeamModel().fit(tf[tf.season < s])
        print(f"  {s}: AUC {roc_auc_score((p.conceded==0).astype(int), p.clean_sheet_prob):.4f}"
              f"  CS pred {p.clean_sheet_prob.mean():.3f} actual {(p.conceded==0).mean():.3f}"
              f"  scale {m.scale:.3f}   [{time.time()-t0:5.0f}s]", flush=True)

    print("\nMECHANISM 2 — rate tails and xP tail "
          "(fpl2 2026-12-11: a90max 0.473-0.489, xp max 8.50-10.02)", flush=True)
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
    print(f"\n[{time.time()-t0:5.0f}s] forecasts cached -> "
          f"{C.cache('fpl2_xp.pkl')}", flush=True)

if __name__ == "__main__":
    main()
