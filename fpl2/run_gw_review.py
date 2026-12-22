#!/usr/bin/env python3
"""
Score a FINISHED gameweek's live forecast against what actually happened.

S76. The forecast must be the one that was on disk BEFORE the deadline. This
script refits nothing.

It reads the per-gameweek archive `data/cache/proj_archive/` written by
`run_live_project.py` (O76), falling back to the live slot only when that
slot was built to decide the very week being reviewed. Before O76 there was
no archive and the single slot was overwritten weekly, so a review was
possible only in the gap between a gameweek finishing and the next planner
run -- and the planner is normally run first. Weeks decided before O76 are
gone and cannot be rebuilt.

O70/R91 is why this file exists at all: a result is only as durable as the
code that produced it, and the first version of this measurement lived in a
scratchpad that a reboot would clear.

WHY THE RATIO IS NOT THE HEADLINE (R102). `sum(xp)` runs over every player
with a fixture, most of whom do not play. In GW15 2026-27, 376 of 679
carried 133 points of appearance probability and returned nothing, and the
population ratio read 0.824 against a holdout season ratio of 0.991. That is
not an 18% under-prediction; it is an expectation being compared to a
realisation. The cohort split below is the honest decomposition, and the
spearman -- which has a holdout reference band of 0.661-0.709 -- is the
statistic to read first.

    FPL_ENTRY=<id> python fpl2/run_gw_review.py [gameweek]

With no gameweek, reviews the last one marked `finished and data_checked`.
Without FPL_ENTRY the population section still runs; the squad section is
skipped.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fpl2 import config as C  # noqa: E402

API = "https://fantasy.premierleague.com/api"
HDR = {"User-Agent": "Mozilla/5.0"}
ENTRY = int(os.environ.get("FPL_ENTRY") or 0)   # export FPL_ENTRY=<your team id>
POS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}

# The engine's own holdout figures, for the only comparison here with a
# reference behind it. Spearman: the G1-era three-season run. Calibration:
# `fpl2_extended.pkl`, arm `base`.
HOLDOUT_SPEARMAN = (0.661, 0.709)
HOLDOUT_CALIB = (0.929, 1.002)

# WHY THIS FILE KNOWS ABOUT CHIPS (R111). A chip changes WHAT SCORES, and a
# reviewer blind to one scores the week under the wrong objective. O85 found
# `plan_gw.py` chip-blind; this was the same blindness in the reviewer. On
# 2026-12-22, reviewing GW16 2026-27, it printed a "perfect hindsight"
# ceiling of 91 for a bench-boosted week that scored 97 -- A CEILING BELOW
# THE REALISED SCORE -- because the ceiling ranged over the best XI while all
# 15 were live. The true chip-aware ceiling was 102.
CHIP_LABEL = {
    "bboost": "BENCH BOOST -- all 15 score",
    "3xc": "TRIPLE CAPTAIN -- the armband is worth 3x",
    "freehit": "FREE HIT -- this squad was for one week only",
    "wildcard": "WILDCARD",
    "manager": "ASSISTANT MANAGER",
}


def scores_all_15(chip) -> bool:
    """Bench boost, and only bench boost, pays the bench."""
    return chip == "bboost"


def captain_copies(chip) -> int:
    """Extra copies of the captain's score: 2 under triple captain, else 1."""
    return 2 if chip == "3xc" else 1


def hindsight_ceiling(sq, chip=None):
    """
    The most these 15 could have scored UNDER THE CHIP THAT WAS PLAYED.

    Returns (points, formation), or None if no legal XI can be built. Under
    bench boost the formation is None: every slot scores, so the shape cannot
    change the total, and naming one would imply a choice that did not exist.

    Hindsight still has no null attached (O83/R110). Making it chip-aware
    makes it CORRECT, not meaningful: a ceiling is not a verdict on the
    decisions that were actually taken.
    """
    cc = captain_copies(chip)
    if scores_all_15(chip):
        return float(sq.actual.sum() + cc * sq.actual.max()), None
    best = None
    for nd in range(3, 6):
        for nm in range(2, 6):
            nf = 10 - nd - nm
            if not 1 <= nf <= 3:
                continue
            sel = pd.concat([sq[sq.pos == "GK"].nlargest(1, "actual"),
                             sq[sq.pos == "DEF"].nlargest(nd, "actual"),
                             sq[sq.pos == "MID"].nlargest(nm, "actual"),
                             sq[sq.pos == "FWD"].nlargest(nf, "actual")])
            if len(sel) != 11:
                continue
            tot = float(sel.actual.sum() + cc * sel.actual.max())
            if best is None or tot > best[0]:
                best = (tot, f"{nd}-{nm}-{nf}")
    return best


def get(u):
    return json.load(urllib.request.urlopen(
        urllib.request.Request(u, headers=HDR), timeout=60))


def resolve_gw(boot, argv) -> int:
    if len(argv) > 1:
        return int(argv[1])
    done = [e["id"] for e in boot["events"]
            if e.get("finished") and e.get("data_checked")]
    if not done:
        raise SystemExit("no gameweek is finished and data_checked yet")
    return max(done)


def resolve_projection(gw: int):
    """
    The forecast that was on disk before GW`gw`'s deadline, or nothing.

    Order matters, and so does the second condition (O76):

      1. the per-gameweek archive, which is keyed by the week it decided and
         is therefore ex-ante by construction;
      2. the live slot, but ONLY if it decided this week. The slot holds
         `decides .. decides + 3`, so it can contain GW`gw` rows while having
         been built to decide an EARLIER week -- those rows are a multi-week
         -ahead guess, not the forecast anyone acted on. An unstamped slot
         (written before O74) is accepted when its first gameweek IS `gw`,
         which implies the same thing.

    Scoring a three-week-ahead forecast as though it were the live one would
    flatter or damn the model for a prediction it never made.
    """
    arch = C.proj_archive(gw)
    if arch.exists():
        proj = pd.read_pickle(arch)
        return arch, proj[proj.gameweek.eq(gw)], (C.provenance(arch) or {})

    slot = C.cache("fpl2_live_proj.pkl")
    if slot.exists():
        proj = pd.read_pickle(slot)
        meta = C.provenance(slot) or {}
        have = sorted(int(g) for g in proj.gameweek.unique())
        decided = meta.get("decides", have[0] if have else None)
        if gw in have and decided == gw:
            return slot, proj[proj.gameweek.eq(gw)], meta
        if gw in have:
            raise SystemExit(
                f"the live slot contains GW{gw} rows but was built to decide "
                f"GW{decided}. Those rows are a {gw - decided}-week-ahead "
                f"forecast, not the one GW{gw} was decided on. Refusing to "
                f"score it (O76).")

    raise SystemExit(
        f"no ex-ante forecast for GW{gw}.\n"
        f"  archive   : {arch} -- absent\n"
        f"  live slot : covers "
        f"{sorted(int(g) for g in pd.read_pickle(slot).gameweek.unique()) if slot.exists() else 'absent'}\n"
        f"It cannot be rebuilt after the fact: the fitted model, the fixture "
        f"list and the availability flags have all moved on (O70). Archives "
        f"are written by `run_live_project.py` from O76 onwards, so weeks "
        f"decided before that are gone.")


def main():
    boot = get(f"{API}/bootstrap-static/")
    gw = resolve_gw(boot, sys.argv)
    ev = next(e for e in boot["events"] if e["id"] == gw)
    if not (ev.get("finished") and ev.get("data_checked")):
        # Bonus lands days after the football. Scoring a provisional week
        # silently compares your final score against everyone else's partial
        # one: on 2026-12-14 GW15 read average 50 and GW rank 804,836, and
        # settled at 55 and 1,319,288 once the Monday fixture finished.
        raise SystemExit(
            f"GW{gw} is finished={ev.get('finished')} "
            f"data_checked={ev.get('data_checked')} -- not final, refusing "
            f"to score it. Bonus and the last fixtures are still outstanding.")

    proj_path, pr, meta = resolve_projection(gw)
    print(f"GW{gw} review  |  {C.describe(proj_path)}")
    print(f"  source: {proj_path}")
    print(f"  information through GW{meta.get('information_through', '?')}"
          f"  (O74)")
    # A backfilled archive was not written by the producer at the time; say
    # so where the numbers are read, not only in the sidecar (O73).
    if meta.get("backfilled"):
        print(f"  !! BACKFILLED: {meta['backfilled']}")
    print()

    live = get(f"{API}/event/{gw}/live/")["elements"]
    act = pd.DataFrame([{"id": e["id"],
                         "actual": e["stats"]["total_points"],
                         "minutes": e["stats"]["minutes"]} for e in live])
    el = pd.DataFrame([{"id": e["id"], "code": e["code"],
                        "name": e["web_name"], "etype": e["element_type"],
                        "team": e["team"]} for e in boot["elements"]])
    teams = {t["id"]: t["short_name"] for t in boot["teams"]}
    el = el.merge(act, on="id", how="left")
    el["pos"] = el.etype.map(POS)
    el["club"] = el.team.map(teams)

    cols = ["player_code", "xp", "n_fixtures", "expected_minutes", "p_start"]
    f = el.merge(pr[cols], left_on="code", right_on="player_code", how="inner")
    f = f[f.n_fixtures > 0].copy()
    print(f"{len(f)} players with a GW{gw} fixture\n")

    # --- population -------------------------------------------------------
    ratio = f.xp.sum() / f.actual.sum()
    sp = f.xp.corr(f.actual, method="spearman")
    print("=" * 66)
    print("POPULATION")
    print("=" * 66)
    print(f"  sum xp          {f.xp.sum():8.1f}")
    print(f"  sum actual      {f.actual.sum():8.1f}")
    print(f"  ratio           {ratio:8.3f}   <- NOT a defect on its own, R102")
    print(f"  spearman        {sp:8.4f}   holdout band "
          f"{HOLDOUT_SPEARMAN[0]:.3f}-{HOLDOUT_SPEARMAN[1]:.3f}  "
          f"{'IN BAND' if HOLDOUT_SPEARMAN[0] <= sp <= HOLDOUT_SPEARMAN[1] else 'OUTSIDE'}")
    print(f"  MAE             {(f.xp - f.actual).abs().mean():8.3f}")
    print(f"  RMSE            {np.sqrt(((f.xp - f.actual) ** 2).mean()):8.3f}")

    print("\n  cohort split -- where the level gap lives:")
    print(f"  {'cohort':<14}{'n':>5}{'sum xp':>10}{'actual':>9}{'ratio':>8}")
    for lab, sub in (("played 60+", f[f.minutes >= 60]),
                     ("played 1-59", f[(f.minutes > 0) & (f.minutes < 60)]),
                     ("did not play", f[f.minutes == 0])):
        r = f"{sub.xp.sum() / sub.actual.sum():8.3f}" if sub.actual.sum() else "      --"
        print(f"  {lab:<14}{len(sub):>5}{sub.xp.sum():>10.1f}"
              f"{sub.actual.sum():>9.0f}{r}")

    s = f[f.minutes >= 60]
    at90 = (s.xp / s.expected_minutes.clip(lower=1) * 90).sum()
    print(f"\n  minutes model: predicted {f.p_start.sum():.0f} starters, "
          f"{(f.minutes >= 60).sum()} played 60+")
    print(f"  spearman(expected_minutes, minutes) = "
          f"{f.expected_minutes.corr(f.minutes, method='spearman'):.4f}")
    print(f"  60+ cohort, xp rescaled to 90 min: {at90:.1f} vs {s.actual.sum():.0f}"
          f"  ratio {at90 / s.actual.sum():.3f}")
    print("    ^ CONDITIONS ON AN OUTCOME (who played). A sanity check that "
          "the level\n      gap is appearance mass, NOT a calibration "
          "measurement. Do not quote it\n      as one.")

    f["dec"] = pd.qcut(f.xp.rank(method="first"), 10, labels=False) + 1
    g = f.groupby("dec").agg(n=("xp", "size"), xp=("xp", "mean"),
                             actual=("actual", "mean"),
                             exp_min=("expected_minutes", "mean"),
                             act_min=("minutes", "mean"))
    print("\n  by xp decile:")
    print(g.round(2).to_string())

    print("\n  top 15 by xp:")
    t = f.nlargest(15, "xp")[["name", "pos", "club", "xp", "actual", "minutes"]]
    print(t.to_string(index=False, float_format=lambda x: f"{x:6.2f}"))
    print(f"    sum xp {t.xp.sum():.1f} vs actual {t.actual.sum():.0f}")

    print("\n  top 10 actual scorers, and where the model ranked them:")
    b = f.nlargest(10, "actual")[["name", "pos", "club", "xp", "actual", "minutes"]]
    b["xp_rank"] = [int((f.xp > v).sum()) + 1 for v in b.xp]
    print(b.to_string(index=False, float_format=lambda x: f"{x:6.2f}"))

    # --- the live squad ---------------------------------------------------
    if not ENTRY:
        print("\n(no FPL_ENTRY set -- squad section skipped)")
        return
    pk = get(f"{API}/entry/{ENTRY}/event/{gw}/picks/")
    chip = pk.get("active_chip")
    mult = {p["element"]: p["multiplier"] for p in pk["picks"]}
    slot = {p["element"]: p["position"] for p in pk["picks"]}
    sq = f[f.id.isin(mult)].copy()
    sq["mult"] = sq.id.map(mult)
    sq["slot"] = sq.id.map(slot)
    # Under bench boost every multiplier is 1, so `mult` cannot tell a bench
    # slot from a starting one -- the pick's POSITION can. BOOST marks a slot
    # that would normally have sat out and scored anyway.
    sq["role"] = np.where(sq.mult >= 2, "CAPT",
                          np.where(sq.slot <= 11, "XI",
                                   "BOOST" if scores_all_15(chip) else "BENCH"))
    sq = sq.sort_values(["role", "xp"], ascending=[True, False])
    print("\n" + "=" * 66)
    print(f"YOUR SQUAD -- scored {pk['entry_history']['points']} "
          f"vs a GW average of {ev['average_entry_score']}")
    print(f"  chip: {CHIP_LABEL.get(chip, chip) if chip else 'none'}")
    print("=" * 66)
    out = sq[["name", "pos", "club", "role", "xp", "actual", "minutes"]].copy()
    out["err"] = out.actual - out.xp
    print(out.to_string(index=False, float_format=lambda x: f"{x:6.2f}"))
    xi = sq if scores_all_15(chip) else sq[sq.slot <= 11]
    lab = "all 15" if scores_all_15(chip) else "XI    "
    print(f"\n  squad15 xp {sq.xp.sum():6.2f} vs actual {sq.actual.sum():.0f}")
    print(f"  {lab}  xp {xi.xp.sum():6.2f} vs actual {xi.actual.sum():.0f}"
          f"   <- what actually scored")
    print(f"  within-squad spearman {sq.xp.corr(sq.actual, method='spearman'):.3f}"
          f"   <- n=15, below anything this project reads")

    best = hindsight_ceiling(sq, chip)
    if best:
        pts, shape = best
        extra = (f" ({shape})" if shape else
                 "  -- every slot scored, so there was no formation to get right")
        print(f"\n  perfect hindsight from these 15: {pts:.0f}{extra}")
        print("    ^ hindsight has NO null attached. It is not a verdict on "
              "the decisions,\n      and this project does not have the "
              "shuffle control that would make it one.")


if __name__ == "__main__":
    main()
