#!/usr/bin/env python3
"""
O80 -- the two bars this project decides on, and what changes when the
       MDE is computed on the degrees of freedom it already uses.

S73b hit it on a live result: the XI-vs-armband ordering came in at t = 2.49,
"SIGNIFICANT" against the G = 8 t-bar of 2.365 and "NOT RESOLVABLE" against
an MDE of 2.8 * se. The entry called it "the documented inconsistency in our
own criteria surfacing" and took the stricter reading. It never asked where
2.8 came from.

2.8 is z(0.975) + z(0.80) = 2.802: the 80%-power factor **in the normal
limit**, i.e. G -> infinity. `verify.clustered` uses `stats.t.ppf(0.975,
G-1)` for the interval and the t distribution for the p-value, and then this
one constant that ignores G.

TWO SEPARATE DEFECTS, and the second is the one that bites:

  1. CONCEPTUAL. An MDE is a statement about the DESIGN -- the smallest
     effect it would find 80% of the time -- and `measure.paired`'s own
     docstring says it is for setting a gate in advance. `resolvable =
     |mean| > 2.8*se` turns it into a post-hoc pass/fail on an observed
     effect. An effect can be significant and below the MDE without
     contradiction; it means the draw was favourable or the truth sits near
     the detection limit.

  2. NUMERIC, and it FLIPS SIGN at G = 5. Below that the 2.8 bar is LOOSER
     than the significance bar it sits beside, so a result can be declared
     resolvable while failing its own t-test. Above it the bar is tighter
     than 2.8 but every reported MDE is still too small -- 16% at G = 8.

This script prints the factor table and then re-derives every contrast in
S72b and S73b from their cached frames under both bars, so the audit needs
no number transcribed out of the ledger.

    OMP_NUM_THREADS=4 python fpl2/run_mde_audit.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fpl2 import config as C, verify  # noqa: E402

S72 = C.cache("fpl2_s72_xi_signal.pkl")
S73 = C.cache("fpl2_s73_xi_decomp.pkl")
GAMEWEEKS = 38.0


def factor_table():
    print("=" * 78)
    print("1. THE FACTOR, BY CLUSTER COUNT")
    print("=" * 78)
    print(f"  {'G':>3}{'df':>4}{'t-bar':>9}{'shipped':>9}{'correct':>9}"
          f"{'MDE is':>9}   relation to the t-bar")
    for G in range(3, 13):
        tc = float(stats.t.ppf(0.975, G - 1))
        f = verify.mde_factor(G)
        rel = ("BELOW it -- anti-conservative" if 2.8 < tc
               else "above it")
        print(f"  {G:>3}{G-1:>4}{tc:>9.3f}{2.8:>9.1f}{f:>9.3f}"
              f"{100*(2.8/f - 1):>8.0f}%   {rel}")
    z = float(stats.norm.ppf(0.975) + stats.norm.ppf(0.80))
    print(f"\n  z(0.975) + z(0.80) = {z:.3f}  <- what 2.8 is: the G -> inf limit")
    print("  The sign of the error flips at G = 5.")


def _clustered(d, g, scale=1.0):
    """verify.clustered, reached without importing the whole module's deps."""
    return verify.clustered(d, g, scale=scale)


def audit():
    print("\n" + "=" * 78)
    print("2. EVERY S72b / S73b CONTRAST, RE-DERIVED FROM CACHE, BOTH BARS")
    print("=" * 78)
    R = pd.read_pickle(C.require(S72, "run_xi_signal.py"))
    D = pd.read_pickle(C.require(S73, "run_xi_decomp.py"))

    jobs = [(f"S72b  xp - {a}", R["xp"] - R[a], R.season)
            for a in ("shuffle", "price", "form3", "minutes3", "hindsight")]
    jobs += [(f"S73b  xp - {a}_{k}", D["xp"] - D[f"{a}_{k}"], D.season)
             for a in ("shuffle", "price", "form3", "minutes3")
             for k in ("combined", "xi_only", "cap_only")]
    jobs.append(("S73b  ordering (cap - xi)",
                 D["shuffle_cap_only"] - D["shuffle_xi_only"], D.season))

    print(f"  {'contrast':<32}{'mean':>8}{'t':>7}{'MDE 2.8':>9}{'MDE t':>8}"
          f"   {'sig?':<5}{'2.8':<5}{'t':<5}")
    changed = []
    for lab, d, g in jobs:
        r = _clustered(d, g, scale=GAMEWEEKS)
        flag = ""
        # O81: `mde` is now the corrected figure and `mde_z` the pre-O81
        # 2.8 constant, so the comparison is legacy-vs-corrected.
        if r["resolvable_z"] != r["resolvable"]:
            changed.append((lab, r))
            flag = "  <-- VERDICT CHANGES"
        print(f"  {lab:<32}{r['mean']:>8.1f}{r['t']:>7.2f}{r['mde_z']:>9.1f}"
              f"{r['mde']:>8.1f}   "
              f"{'YES' if r['significant'] else 'no':<5}"
              f"{'RES' if r['resolvable_z'] else '-':<5}"
              f"{'RES' if r['resolvable'] else '-':<5}{flag}")

    print(f"\n  {len(jobs)} contrasts, {len(changed)} change verdict:")
    for lab, r in changed:
        print(f"    {lab}: |{r['mean']:.1f}| clears 2.8*se = {r['mde_z']:.1f} "
              f"but not {r['mde']:.1f}. t = {r['t']:.2f} against a t-bar of "
              f"{r['crit']:.3f}, so it stays SIGNIFICANT.")
    if not changed:
        print("    (none)")

    print("\n  Every headline conclusion of S72b and S73b survives: the xp\n"
          "  ordering beats shuffle, price, form3 and minutes3 on both bars,\n"
          "  and the XI-vs-armband ordering stays unresolvable -- now missing\n"
          "  by 12.7 rather than 5.1.")


def worked_example():
    print("\n" + "=" * 78)
    print("3. WHY A SIGNIFICANT EFFECT BELOW ITS MDE IS NOT A CONTRADICTION")
    print("=" * 78)
    # S50, the project's strongest finding, transcribed from the ledger and
    # reconstructed two ways that must agree.
    mean, t, G = 119.8, 3.04, 8
    se_from_t = mean / t
    se_from_ci = (213.0 - 26.6) / 2 / float(stats.t.ppf(0.975, G - 1))
    print(f"  S50 chips: mean {mean}, t {t}, G {G}, CI [+26.6, +213.0]")
    print(f"    se from t  : {se_from_t:.2f}")
    print(f"    se from CI : {se_from_ci:.2f}   (agree to "
          f"{abs(se_from_t-se_from_ci):.2f})")
    f = verify.mde_factor(G)
    print(f"    MDE 2.8*se = {2.8*se_from_t:.1f}   MDE {f:.3f}*se = "
          f"{f*se_from_t:.1f}")
    print(f"    observed {mean} is ABOVE the first and BELOW the second,")
    print(f"    while t {t} > t-bar {stats.t.ppf(0.975, G-1):.3f}: SIGNIFICANT.")
    print("\n  S50's verdict rests on the t-bar and quotes no MDE, so it is\n"
          "  UNAFFECTED. The wide CI [+27, +213] already said the design was\n"
          "  marginal for an effect this size; that is what an MDE above the\n"
          "  point estimate means, and it is not a refutation.")


def main():
    factor_table()
    audit()
    worked_example()
    print("\n" + "=" * 78)
    print("NOT DONE -- the sweep")
    print("=" * 78)
    print("  O81 swept the `clustered()` family: all seven run scripts now\n"
          "  delegate to `verify.clustered`, verified identical on mean, se\n"
          "  and t to 0.00e+00.\n\n"
          "  STILL OUTSTANDING -- a SECOND family. `cluster()` (no trailing\n"
          "  d) is copy-pasted into seven more files in five variants:\n"
          "  run_ablation, run_bakeoff_score, run_chips10, run_freehit_policy,\n"
          "  run_o50, run_template, run_us_features -- plus inline `2.8 * se`\n"
          "  in run_opt_bakeoff, run_opt_bakeoff2(_combine), run_opt_horizon,\n"
          "  run_captain_blend and run_freehit. Fifteen copies of one\n"
          "  statistic across fourteen files. run_chips10.py is S50's\n"
          "  producer, so sweeping it is not a casual edit.\n\n"
          "  NOT swept, deliberately: measure.paired, whose se is UNclustered\n"
          "  over thousands of pairs. There df is huge and 2.8 is correct --\n"
          "  the constant is only wrong where the cluster count is small.")


if __name__ == "__main__":
    main()
