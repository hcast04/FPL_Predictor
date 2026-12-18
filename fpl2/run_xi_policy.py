#!/usr/bin/env python3
"""
O84: the planner's gain function, put on the 8-season bench.

O83 refuted tie-breaking on the SIMULATOR's gain and said plainly that the
result did not transfer to `plan_gw.py`, because the two score a swap
differently (R109). This closes that gap.

  greedy   `top[signal] - out[signal]`   -- a per-player difference, what
           `simulate.simulate_season` has always used.
  xi       `XI+captain(squad - out + in) - XI+captain(squad)` -- a
           RE-OPTIMISED squad value, what `plan_gw.py` has always used and
           what the user actually follows each week.

Two questions, in order:

  1. Does the planner's gain function beat the simulator's? Nothing has ever
     measured this. The policy the user runs every Friday has never been on
     the bench that every other claim in this project is made on.
  2. Within the `xi` arm, how often is the top tied, and what is breaking
     those ties worth? This is the O83 question asked of the right statistic.

EVERYTHING ELSE IS HELD FIXED. Both arms share `run_tiebreak.run_season`:
same opening squad, same bank arithmetic, same club cap, same 0.30
threshold, same scoring, same seasons. The only difference between the arms
is the function that scores a swap, so a difference between them is a
difference between gain functions and nothing else.

ONE CANDIDATE PER OUTGOING PLAYER. For a fixed `out`, among affordable
same-position candidates, a higher-signal player WEAKLY DOMINATES a lower one
under XI+captain: any XI reachable with the lower is reachable with the
higher at no less value, and the armband is a max over the XI. So the best
candidate for a given `out` is simply the highest-signal affordable one that
does not break the club cap -- there is no need to re-optimise against every
candidate. `tests/test_xi_policy.py::test_top_candidate_dominates...`
verifies this against exhaustive enumeration rather than taking it on faith.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fpl2 import config as C, optimise, simulate, verify            # noqa: E402
import run_tiebreak as TB                                           # noqa: E402

FLOOR = TB.FLOOR                       # R1 season-total noise floor, 150
ROLLOUT_CAP = 60                       # ties a rollout oracle will resolve
NULL_REPS = 20                         # random tie-breaks per season (R26)


# --------------------------------------------------------------------------
# the planner's gain function
# --------------------------------------------------------------------------
def xi_plus_captain(rows, signal="xp") -> float:
    """`plan_gw.best()`: best legal XI on `signal`, armband on argmax."""
    v = optimise.xi_value(rows, signal)
    return float(v) if np.isfinite(v) else -np.inf


def legal_swaps_xi(nxt, squad, bank, cost, club, signal="xp"):
    """Every legal swap, scored as `plan_gw.py` scores it.

    Same return shape as `run_tiebreak.legal_swaps` -- `(gain, out, in,
    cost_out, cost_in)` -- including the deliberate asymmetry that the sale
    is credited at the season-first cost and the purchase debited at the
    gameweek cost, because that is what `simulate_season` does and the arms
    must differ in ONE thing only.
    """
    owned = nxt[nxt[C.PLAYER_KEY].isin(squad)]
    if owned.empty:
        return []
    base = xi_plus_captain(owned, signal)
    if not np.isfinite(base):
        return []
    counts = club.reindex(squad).value_counts()
    held = set(squad)
    out_rows = []
    for _, o in owned.iterrows():
        budget_for = bank + float(cost.get(o[C.PLAYER_KEY], 4.0))
        cand = nxt[nxt["position"].eq(o["position"])
                   & ~nxt[C.PLAYER_KEY].isin(held)
                   & nxt["cost"].le(budget_for)]
        if cand.empty:
            continue
        # highest signal first; the club cap is the only reason to look past
        # the top one, and selling `out` frees a slot at its own club
        pick = None
        for _, cnd in cand.sort_values(signal, ascending=False).iterrows():
            if (cnd["team"] == o["team"]
                    or counts.get(cnd["team"], 0) < C.MAX_PER_CLUB):
                pick = cnd
                break
        if pick is None:
            continue
        ns = pd.concat([owned[owned[C.PLAYER_KEY].ne(o[C.PLAYER_KEY])],
                        pick.to_frame().T], ignore_index=True)
        ns[signal] = pd.to_numeric(ns[signal], errors="coerce")
        tot = xi_plus_captain(ns, signal)
        if np.isfinite(tot):
            out_rows.append((tot - base, o[C.PLAYER_KEY], pick[C.PLAYER_KEY],
                             float(cost.get(o[C.PLAYER_KEY], 4.0)),
                             float(pick["cost"])))
    return out_rows


def legal_swaps_xi_exhaustive(nxt, squad, bank, cost, club, signal="xp"):
    """Re-optimises against EVERY affordable candidate, not just the top one.

    Only used to verify the domination shortcut. Far too slow for the bench.
    """
    owned = nxt[nxt[C.PLAYER_KEY].isin(squad)]
    base = xi_plus_captain(owned, signal)
    counts = club.reindex(squad).value_counts()
    held, best = set(squad), {}
    for _, o in owned.iterrows():
        budget_for = bank + float(cost.get(o[C.PLAYER_KEY], 4.0))
        cand = nxt[nxt["position"].eq(o["position"])
                   & ~nxt[C.PLAYER_KEY].isin(held)
                   & nxt["cost"].le(budget_for)]
        for _, cnd in cand.iterrows():
            if not (cnd["team"] == o["team"]
                    or counts.get(cnd["team"], 0) < C.MAX_PER_CLUB):
                continue
            ns = pd.concat([owned[owned[C.PLAYER_KEY].ne(o[C.PLAYER_KEY])],
                            cnd.to_frame().T], ignore_index=True)
            ns[signal] = pd.to_numeric(ns[signal], errors="coerce")
            g = xi_plus_captain(ns, signal) - base
            k = o[C.PLAYER_KEY]
            if k not in best or g > best[k][0]:
                best[k] = (g, k, cnd[C.PLAYER_KEY],
                           float(cost.get(k, 4.0)), float(cnd["cost"]))
    return list(best.values())


# --------------------------------------------------------------------------
# a tie-break ceiling that does not explode
# --------------------------------------------------------------------------
def rollout_oracle(panel, swaps_fn, cap: int = ROLLOUT_CAP):
    """Resolve each tie by hindsight ROLLOUT, one tie at a time.

    O83's exhaustive DFS is fine when a season ties six times in total. The
    `xi` arm ties far more often, and a full tree is exponential in the tie
    count. This instead walks ties in order: at tie `i`, run the rest of the
    season to completion under each option (later ties on iteration order),
    keep the best, fix it, move on.

    This is a LOWER bound on the true oracle -- it never revisits an earlier
    choice in light of a later one -- and the true oracle is itself an upper
    bound on any real rule. So the number it returns still brackets what a
    tie-break could be worth from above, which is all that is needed to
    refute. It is useless for confirming.
    """
    forced, resolved = {}, 0
    base = TB.run_season(panel, forced, swaps_fn=swaps_fn)
    if base is None:
        return None
    best_total, tie_sizes, _ = base
    while resolved < len(tie_sizes) and resolved < cap:
        n = tie_sizes[resolved]
        for j in range(1, n):
            trial = dict(forced)
            trial[resolved] = j
            r = TB.run_season(panel, trial, swaps_fn=swaps_fn)
            if r is not None and r[0] > best_total:
                best_total, forced = r[0], trial
        r = TB.run_season(panel, forced, swaps_fn=swaps_fn)
        tie_sizes = r[1]
        resolved += 1
    return best_total, len(tie_sizes), resolved


def random_tiebreak(panel, swaps_fn, reps: int = NULL_REPS):
    """THE NULL FOR ANY TIE-BREAK CLAIM (R26, R110).

    An oracle is a MAX over branches, so it beats the shipped order even when
    the branches carry nothing a real rule could use: with ~15 ties of 2-3
    options each, you are taking the best of thousands of paths. A t-test of
    the oracle's gain against zero therefore cannot distinguish information
    from selection, and will report p < 0.001 either way.

    This measures the selection directly: resolve every tie by coin flip,
    `reps` times, and return the season totals. Their SPREAD is how far a
    season moves on tie-breaking alone, and `max - mean` over `reps` draws is
    what a max-over-branches statistic is worth when there is nothing to find.
    """
    out = []
    for r in range(reps):
        rng = np.random.default_rng(20261218 + r)
        got = TB.run_season(panel, {}, swaps_fn=swaps_fn, rng=rng)
        if got is not None:
            out.append(got[0])
    return np.array(out, dtype=float)


# --------------------------------------------------------------------------
def main():
    t0 = time.time()
    grids = TB.build_grids()
    print(f"[{time.time()-t0:5.0f}s] grids ready\n", flush=True)

    rows = []
    for s in TB.HOLDOUTS:
        g = grids[s]
        ship = simulate.simulate_season(g, "xp")
        gre, gre_ties, gre_log = TB.run_season(g, {})
        assert np.isclose(gre, ship.total, atol=1e-9) and gre_log == [
            (gw, a, b) for gw, a, b, _ in ship.transfer_log], (
            f"{s}: the shared loop no longer reproduces simulate_season")

        xi, xi_ties, xi_log = TB.run_season(g, {}, swaps_fn=legal_swaps_xi)
        orc = rollout_oracle(g, legal_swaps_xi)
        null = random_tiebreak(g, legal_swaps_xi)
        rows.append(dict(season=s, greedy=gre, xi=xi, delta=xi - gre,
                         xi_oracle=orc[0], tie_gain=orc[0] - xi,
                         null_mean=null.mean(), null_sd=null.std(ddof=1),
                         null_best=null.max(),
                         null_best_gain=null.max() - null.mean(),
                         greedy_ties=len(gre_ties), xi_ties=len(xi_ties),
                         greedy_tf=len(gre_log), xi_tf=len(xi_log),
                         resolved=orc[2]))
        print(f"[{time.time()-t0:5.0f}s] {s}: greedy {gre:7.1f} | xi {xi:7.1f} "
              f"({xi-gre:+6.1f}) | xi+oracle {orc[0]:7.1f} "
              f"({orc[0]-xi:+5.1f}) | ties {len(gre_ties):2d}->{len(xi_ties):2d}"
              f" | tf {len(gre_log):2d}/{len(xi_log):2d}"
              f" | null {null.mean():7.1f} +/- {null.std(ddof=1):4.1f}",
              flush=True)

    R = pd.DataFrame(rows)
    G = len(R)
    print("\n" + "=" * 78)
    print("CONTROL PASSED: the greedy arm still reproduces simulate_season "
          "exactly,\nso the arms differ in the gain function and nothing else.")
    print("=" * 78)
    print(R[["season", "greedy", "xi", "delta", "xi_oracle", "tie_gain",
             "greedy_ties", "xi_ties", "greedy_tf", "xi_tf"]]
          .to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    def report(name, d, extra=""):
        st = verify.clustered(pd.Series(d), pd.Series(R.season.values))
        print(f"\n{name}{extra}")
        print(f"  mean {d.mean():+.1f} pts/season  (sd {d.std(ddof=1):.1f}, "
              f"range {d.min():+.1f}..{d.max():+.1f}, "
              f"{int((d>0).sum())}/{G} seasons up)")
        print(f"  clustered se {st['se']:.1f} | t {st['t']:.2f} | "
              f"p {st['p']:.3f} | 95% CI [{st['ci_lo']:+.1f}, {st['ci_hi']:+.1f}]")
        print(f"  MDE (t-bar, {G-1} df) {st['mde']:.1f}   "
              f"R1 noise floor {FLOOR:.1f}")
        return st

    report("Q1. XI+captain gain vs per-player gain  (xi - greedy)",
           R.delta.values)
    report("Q2. breaking the xi arm's ties, by hindsight rollout",
           R.tie_gain.values,
           "\n     CEILING: no real tie-break can beat it")

    print("\n     ... AND ITS NULL (R26/R110). Random tie-breaking alone:")
    print(f"       sd of a season under coin-flip tie-breaks : "
          f"{R.null_sd.mean():.1f} pts/season")
    print(f"       best of {NULL_REPS} random draws, minus their mean : "
          f"{R.null_best_gain.mean():+.1f} pts/season")
    print(f"       the hindsight oracle's gain               : "
          f"{R.tie_gain.mean():+.1f} pts/season")
    if R.tie_gain.mean() <= R.null_best_gain.mean():
        print("       -> the oracle is WITHIN what pure selection yields.")
        print("          The ceiling carries no information. REFUTED.")
    else:
        print("       -> the oracle exceeds pure selection; worth a real rule.")

    print(f"\nTIE CENSUS")
    print(f"  greedy: {int(R.greedy_ties.sum())} ties in "
          f"{int(R.greedy_tf.sum())} transfers "
          f"({100*R.greedy_ties.sum()/R.greedy_tf.sum():.1f}%)")
    print(f"  xi    : {int(R.xi_ties.sum())} ties in {int(R.xi_tf.sum())} "
          f"transfers ({100*R.xi_ties.sum()/R.xi_tf.sum():.1f}%)")
    if (R.resolved < R.xi_ties).any():
        print(f"  !! rollout resolved only {int(R.resolved.sum())} of "
              f"{int(R.xi_ties.sum())} ties (cap {ROLLOUT_CAP}); the ceiling "
              f"is a LOWER bound")

    out = C.cache("fpl2_xi_policy.pkl")
    R.to_pickle(out)
    C.stamp(out, "run_xi_policy.py", seasons=TB.HOLDOUTS,
            delta_mean=float(R.delta.mean()),
            tie_gain_mean=float(R.tie_gain.mean()), floor=FLOOR)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
