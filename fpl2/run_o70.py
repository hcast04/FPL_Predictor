#!/usr/bin/env python3
"""
O70: can ANY feature recipe reproduce run_g4.py's recorded baseline?

`run_g4.py` annotates a baseline it no longer reproduces (O69):

    clean-sheet AUC  0.6036/0.6177/0.6177  ->  0.5923/0.6286/0.6246
    a90max           0.289                 ->  0.473/0.489/0.484
    xp max           5.04                  ->  9.67/10.02/8.50

The features behind the recorded run came from `fpl2_features.pkl`, which
nothing in the repo produced and /tmp has since cleared, so the recipe is
unknown. This asks whether a recipe exists that would close the gap.

TWO QUESTIONS, deliberately separated:

1. MECHANISM 1 IS FEATURE-INDEPENDENT. It consumes only `tf` and `team.*`;
   `feats`/`names` are never passed to it. If its AUC still diverges, that
   divergence is DATA-level and NO feature recipe can account for it. This
   arm asserts the independence rather than assuming it: the AUC is computed
   under both feature recipes and must come out bit-identical.

2. DOES UNDERSTAT EXPLAIN THE RATE TAILS? `USE_UNDERSTAT_FEATURES` defaults
   True today. If the lost artefact predates it, turning it off should move
   a90max toward 0.289 and xp max toward 5.04.

Writes nothing to the cache: `features.build` is called directly so the
O69 artefacts are left alone.
"""
from __future__ import annotations
import sys, time
from pathlib import Path

import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fpl2 import config as C, data, features, model, rates, team   # noqa: E402
from sklearn.metrics import roc_auc_score                          # noqa: E402

RECORDED_AUC = {"2023-24": 0.6036, "2024-25": 0.6177, "2025-26": 0.6177}
RECORDED_A90MAX, RECORDED_XPMAX = 0.289, 5.04


def mechanism1(tf):
    """Feature-independent by construction -- takes no feats, no names."""
    out = {}
    for s in C.HOLDOUT_SEASONS:
        p = team.walk_forward(tf, s).dropna(subset=["conceded"])
        out[s] = float(roc_auc_score((p.conceded == 0).astype(int),
                                     p.clean_sheet_prob))
    return out


def mechanism2(feats, names, tf, t0):
    P = rates.RateModel.PREFIX
    rows = []
    for s in C.HOLDOUT_SEASONS:
        out = model.walk_forward(feats, tf, names, s)
        t = out[out.fixtures > 0]
        hi = t[t.expected_minutes >= 60]
        rows.append({"season": s,
                     "ratio": float(t.xp.sum() / t.points.sum()),
                     "g90max": float(hi[P + "goals_per90"].max()),
                     "a90max": float(hi[P + "assists_per90"].max()),
                     "xp_q99": float(hi.xp.quantile(.99)),
                     "xp_max": float(hi.xp.max())})
        print(f"      {s} done [{time.time()-t0:4.0f}s]", flush=True)
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    raw = data.load_raw()
    panel = data.build_panel(raw)
    tf = team.team_fixtures(raw)
    print(f"[{time.time()-t0:4.0f}s] panel {panel.shape}  tf {tf.shape}",
          flush=True)

    results = {}
    for label, flag in (("understat ON", True), ("understat OFF", False)):
        features.USE_UNDERSTAT_FEATURES = flag
        feats, names = features.build(panel, tf)          # NOT build_cached
        print(f"\n[{time.time()-t0:4.0f}s] {label}: feats {feats.shape} "
              f"names {len(names)}", flush=True)
        auc = mechanism1(tf)
        print(f"    M1 AUC {' '.join(f'{v:.4f}' for v in auc.values())}",
              flush=True)
        results[label] = {"auc": auc, "m2": mechanism2(feats, names, tf, t0),
                          "n_names": len(names)}

    print("\n" + "=" * 70)
    print("Q1 — IS MECHANISM 1 FEATURE-INDEPENDENT?")
    print("=" * 70)
    a_on, a_off = results["understat ON"]["auc"], results["understat OFF"]["auc"]
    same = all(a_on[s] == a_off[s] for s in C.HOLDOUT_SEASONS)
    for s in C.HOLDOUT_SEASONS:
        print(f"  {s}: ON {a_on[s]:.6f}  OFF {a_off[s]:.6f}  "
              f"recorded {RECORDED_AUC[s]:.4f}  delta vs recorded "
              f"{a_on[s]-RECORDED_AUC[s]:+.4f}")
    print(f"\n  identical across feature recipes: {'YES' if same else 'NO'}")
    print(f"  feature names differ: {results['understat ON']['n_names']} vs "
          f"{results['understat OFF']['n_names']}")
    if same:
        print("  => Mechanism 1's divergence from the recorded baseline is"
              "\n     DATA-level. No feature recipe can account for it.")

    print("\n" + "=" * 70)
    print("Q2 — DOES UNDERSTAT EXPLAIN THE RATE TAILS?")
    print("=" * 70)
    for label in ("understat ON", "understat OFF"):
        d = results[label]["m2"]
        print(f"\n  {label}  (names: {results[label]['n_names']})")
        print(d.round(3).to_string(index=False))
        print(f"    a90max {d.a90max.min():.3f}-{d.a90max.max():.3f} "
              f"vs recorded {RECORDED_A90MAX}")
        print(f"    xp_max {d.xp_max.min():.2f}-{d.xp_max.max():.2f} "
              f"vs recorded {RECORDED_XPMAX}")

    on, off = results["understat ON"]["m2"], results["understat OFF"]["m2"]
    d_on = abs(on.a90max.mean() - RECORDED_A90MAX)
    d_off = abs(off.a90max.mean() - RECORDED_A90MAX)
    print(f"\n  a90max distance to recorded: ON {d_on:.3f}  OFF {d_off:.3f}")
    print(f"  turning understat off moves it "
          f"{'CLOSER' if d_off < d_on else 'FURTHER'}")
    print(f"\n[{time.time()-t0:4.0f}s] done -- cache untouched", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
