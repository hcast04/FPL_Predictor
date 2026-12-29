#!/usr/bin/env python3
"""
This gameweek's decision with no chip: XI, armband, and the best transfer.

Mirrors the SHIPPED greedy policy in `simulate.simulate_season`: one free
transfer, taken only if the gain clears `min_gain = 0.30`, no hits, armband on
argmax(xp). That policy is not a guess -- S53 measured every alternative:

  * `min_gain` is a settled null (MDE 5-10 against effects of 0-5), so the
    threshold does not matter; just take the best available swap.
  * `argmax(xp)` beat all seven captain alternatives on a repaired signal.
    Form-blending it loses at every lambda tested (O54), captaining the
    premium loses (-20.3, 1/8), the tail objective is worth nothing.

SELLING PRICE CAVEAT. The public picks endpoint does not expose per-player
selling prices, and a player who has risen sells for less than `now_cost`
(you keep half the profit). Affordability here is computed from `now_cost`
and is therefore mildly OPTIMISTIC; a swap shown as just affordable may not
be. `WC_BUDGET` for the whole squad was £99.1m against an API valuation of
£100.1m, so the haircut across 15 players is about £1.0m.
"""
from __future__ import annotations
import json, os, sys, urllib.request
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fpl2 import (availability as av, concentration as cc,          # noqa: E402
                  config as C, optimise)

API = "https://fantasy.premierleague.com/api"
HDR = {"User-Agent": "Mozilla/5.0"}
ENTRY = int(os.environ.get("FPL_ENTRY") or 0)   # export FPL_ENTRY=<your team id>
MIN_CHANCE, MIN_GAIN = 75, 0.30
# Club concentration as a PRICE. CLUB_PENALTY = 0.0 is OFF and is the
# default, so behaviour is unchanged unless it is set. See concentration.py:
# S64 measured the risk as real but small (0.62 points of sd on a ~50-point
# week), which is exactly the shape a soft constraint is for.
CLUB_CAP = int(os.environ.get("CLUB_CAP", cc.DEFAULT_CAP))
CLUB_PENALTY = float(os.environ.get("CLUB_PENALTY", "0.0"))

# THE CHIP, AND WHY THIS FILE HAS TO BE TOLD (O85, R111).
#
# Line 3 of this docstring used to say "with no chip" and that was the whole
# of the disclosure. At the GW16 deadline `run_live_chip.py` said
# `policy says: bboost` -- where all fifteen score -- and this script went on
# ranking every transfer on XI + captain, which is a different week. The best
# move under the chip sat EIGHTH in the printed table. The user caught it.
#
# A declared limitation is not a disclosed one. R111: the caveat belongs in
# the OUTPUT, next to the number it conditions, not in a docstring nobody
# reads at a deadline. So the objective is now printed above every table, and
# naming the chip changes the objective rather than only the prose.
#
# WHERE THE CHIP COMES FROM (O91 closed the gap O89 had to work around).
# `run_live_chip.py` now stamps its decision to `C.chip_archive(decide_gw)`,
# so the planner reads the policy's answer instead of relying on a human
# carrying it between two terminal outputs. Order of precedence:
#
#   1. FPL_CHIP=<chip>  -- you are playing this, whatever the policy said.
#   2. FPL_CHIP=none    -- you are playing NOTHING, whatever the policy said.
#   3. the stamped decision for THIS gameweek, if one exists.
#   4. no chip, said out loud.
#
# A decision stamped for another week is reported and NOT used. That is the
# O76 rule: an artefact keyed by the week it decided is the only kind a
# consumer can check, and a chip call for GW17 is not one for GW18.
CHIP_ENV = (os.environ.get("FPL_CHIP") or "").strip().lower() or None

# CASH. O85's second site: the planner ranks on xp gain and prints `spend`,
# and nothing in it knows that spending the bank forecloses a move it was
# never asked about. At GW17 the recommended N.Williams -> Muharemovic spent
# GBP0.6m of a GBP1.2m bank; the user's intended Barry -> Calvert-Lewin needed
# GBP0.7m. SHORT BY GBP0.1m, and nothing on screen said so -- `spend` is what
# this move costs, not what is left for the next one.
#
# FPL_TARGET names the players you are saving for, comma separated. Each one
# gets a column saying whether this week's move leaves it reachable, who you
# would have to sell to reach it, and whether buying it would breach the club
# cap -- which is O85's THIRD site, because "can I still get him?" and "would
# he be a third Leeds player?" are the same two-move question.
TARGETS = [t.strip() for t in (os.environ.get("FPL_TARGET") or "").split(",")
           if t.strip()]


def check_chip(chip):
    """
    A misspelt chip must stop the run, not quietly price a chipless week.

    "none" is legal and means NO CHIP, explicitly -- it is how you overrule a
    stamped policy decision you have no intention of playing. Leaving the
    variable unset is different: that defers to the stamp.
    """
    if chip in (None, "none"):
        return None
    if chip not in optimise.CHIP_LABEL:
        raise SystemExit(
            f"FPL_CHIP={chip!r} is not a chip. Use one of "
            f"{', '.join(sorted(optimise.CHIP_LABEL))}, 'none', or unset it.")
    return chip


def chip_from_policy(path, decide_gw):
    """
    The chip `run_live_chip.py` decided FOR THIS WEEK. Returns (chip, note).

    `chip` is None whenever the decision cannot be used, and `note` always
    says why -- there is no silent branch here. A stale decision, a corrupt
    file and a policy that said "play nothing" are three different facts and
    the output distinguishes them, because treating the first as the third is
    exactly how a chip week gets priced as a chipless one.
    """
    path = Path(path)
    if not path.exists():
        return None, (f"no chip decision stamped for GW{decide_gw} -- run "
                      f"run_live_chip.py, or set FPL_CHIP")
    try:
        rec = json.loads(path.read_text())
    except (ValueError, OSError) as e:                            # noqa: BLE001
        return None, (f"{path.name} is unreadable ({type(e).__name__}) -- "
                      f"IGNORED, assuming no chip")
    got = rec.get("decide_gw")
    if got != decide_gw:
        return None, (f"{path.name} decides GW{got}, not GW{decide_gw} -- "
                      f"IGNORED (O76: a chip call for one week is not a chip "
                      f"call for another)")
    dec = rec.get("decision")
    prov = C.provenance(path) or {}
    when = prov.get("written", "?")
    if not dec:
        return None, (f"the chip policy decided PLAY NOTHING for GW{decide_gw} "
                      f"(stamped {when})")
    if dec not in optimise.CHIP_LABEL:
        return None, (f"{path.name} names {dec!r}, which is not a chip -- "
                      f"IGNORED, assuming no chip")
    return dec, (f"from the chip policy's decision for GW{decide_gw}, stamped "
                 f"{when} by {prov.get('produced_by', 'an unknown script')}")


def resolve_chip(env_chip, decide_gw, path):
    """
    Which chip the week is priced under, and the sentence explaining it.

    The sentence is not decoration. O85's finding was that the planner's
    objective was invisible where the decision was read (R111); a chip that
    now arrives from a file instead of a human makes saying so MORE important,
    not less, because nobody typed it.
    """
    stamped, stamp_note = chip_from_policy(path, decide_gw)
    if env_chip == "none":
        extra = (f"; the chip policy said {stamped}" if stamped else "")
        return None, f"FPL_CHIP=none -- priced with NO CHIP by request{extra}"
    if env_chip:
        if stamped and stamped != env_chip:
            return env_chip, (f"FPL_CHIP={env_chip} (yours) -- NOTE the chip "
                              f"policy said {stamped} for GW{decide_gw}")
        return env_chip, f"FPL_CHIP={env_chip} (set by you)"
    return stamped, stamp_note


def objective_label(chip) -> str:
    """What the week is scored on, in the words the output uses."""
    if optimise.scores_all_15(chip):
        return "all 15 + captain"
    if optimise.captain_copies(chip) == 2:
        return "XI + captain counted THREE times"
    return "XI + captain"


def bench_role(chip) -> str:
    """Under bench boost the bench is not a bench; it is four more starters."""
    return "BOOST" if optimise.scores_all_15(chip) else "BENCH"


def target_reach(target, squad_after, bank_left, soft_cap, hard_cap):
    """
    Can `target` still be bought NEXT week, after this week's move?

    Returns (verdict, detail). `verdict` is the short form for a table column:
    "own", "ok", "-GBPx.xm" when the bank cannot reach it even by selling the
    most expensive player in that position, or "NxCLU" when it could be bought
    but would put too many players in one club.

    WHAT IT ASSUMES, because this is the kind of claim that gets read as
    stronger than it is:

    * You buy the target by selling ONE player in the same position. That is
      the ordinary route and not the only one.
    * "Reachable" means the cheapest sale that gets there, which may still be
      a player you want to keep. The detail string names them, so the judgement
      stays with the human.
    * Prices are `now_cost`, so affordability is MILDLY OPTIMISTIC -- a player
      who has risen sells for less than he is listed at (you keep half the
      profit). The whole-squad haircut measured about GBP1.0m across 15, so a
      move that reads as just affordable may not be. The output says this next
      to the number rather than in a docstring (R111).
    """
    if (squad_after["name"] == target["name"]).any():
        return "own", f"{target['name']} is already in the squad"
    same = squad_after[squad_after.position.eq(target.position)]
    if same.empty:
        return "--", (f"no {target.position} in the squad to sell for "
                      f"{target['name']}")
    reach = bank_left + same.cost
    ok = same[reach >= target.cost - 1e-9]
    if ok.empty:
        best = same.loc[same.cost.idxmax()]
        short = target.cost - (bank_left + best.cost)
        return (f"-£{short:.1f}m",
                f"{target['name']} (£{target.cost:.1f}m) is £{short:.1f}m out "
                f"of reach even selling {best['name']} (£{best.cost:.1f}m)")
    seller = ok.loc[ok.cost.idxmin()]
    kept = squad_after[squad_after["name"].ne(seller["name"])]
    n_club = int((kept.team == target.team).sum()) + 1
    detail = (f"{target['name']} stays reachable: sell {seller['name']} "
              f"(£{seller.cost:.1f}m), leaving "
              f"£{bank_left + seller.cost - target.cost:.1f}m")
    # NAME THE CHEAPEST SALE THAT DOES NOT REACH IT. "Reachable" is true of a
    # route the user may not want: at GW17 the intended Barry -> Calvert-Lewin
    # was short by GBP0.1m while selling a starter would have worked, and a bare
    # "ok" hides exactly the thing O85 was about.
    cheapest = same.loc[same.cost.idxmin()]
    if cheapest["name"] != seller["name"]:
        gap = target.cost - (bank_left + cheapest.cost)
        detail += (f"   -- but your cheapest {target.position}, "
                   f"{cheapest['name']} (£{cheapest.cost:.1f}m), is "
                   f"£{gap:.1f}m short")
    if n_club > hard_cap:
        return (f"{n_club}x{target.team}",
                f"{detail} -- but that is {n_club} {target.team} players, over "
                f"FPL's limit of {hard_cap}. ILLEGAL.")
    if n_club > soft_cap:
        return (f"{n_club}x{target.team}",
                f"{detail} -- but that is {n_club} {target.team} players, over "
                f"your cap of {soft_cap} (legal; R66 is a preference)")
    return "ok", detail


def transfer_columns(has_penalty: bool, has_gain_nc: bool,
                     targets: list) -> list:
    """
    Which columns section B prints.

    EXTRACTED for the same reason as `concentration_lines`: the first version
    of O92 computed `gain_nc` for all 2,003 candidates and never added it to
    this list, so the no-chip gain was collected and silently dropped. R111 --
    a caveat belongs in the OUTPUT, beside the number it conditions -- and the
    live before/after diff is what caught it, not a test.

    `gain_nc` sits immediately after `gain` so the two readings of the same
    move are adjacent: a row where `gain` is large and `gain_nc` is near zero
    is a one-week rental being bought with a permanent transfer (R120).
    """
    cols = (["out", "in", "in_team", "spend", "bank_aft", "raw_gain",
             "club_cost", "gain", "new_cap"] if has_penalty else
            ["out", "out_xp", "in", "in_team", "in_xp", "spend", "bank_aft",
             "gain", "new_cap"])
    if has_gain_nc:
        cols.insert(cols.index("gain") + 1, "gain_nc")
    return cols + list(targets)


def concentration_lines(squad, xi, chip, cap) -> list:
    """
    The club-concentration block for section A.

    EXTRACTED, not inlined, because the inline version was unreachable from a
    test: a negative control that reverted the XI count to the squad count
    left all fourteen tests passing. O90 hit the identical shape with
    `bank_aft` and the answer was the same one. A display line that no test
    can reach is a line that will be wrong silently.

    The cap is counted on the ELEVEN. R66 guards VARIANCE (S64/M38) and a
    benched player scores nothing, so he contributes none -- the user's point:
    "si en mi XI titular no estan los 3, la regla no deberia aplicarse." Under
    bench boost all fifteen score, so there the SQUAD is the right set and the
    XI is the wrong one.
    """
    boost = optimise.scores_all_15(chip)
    rows = squad if boost else xi
    label = "SQUAD (bench boost: all 15 score)" if boost else "XI"
    out = [f"\n  clubs in the {label}: {cc.describe(rows.team, cap)}"]
    if not boost:
        out.append(f"  clubs in the squad: {cc.describe(squad.team, cap)}"
                   f"   (weaker: a benched player scores nothing)")
    for t, names in cc.shared_clean_sheet(
            zip(rows.name, rows.team, rows.position)):
        out.append(f"  !! {' and '.join(names)} ({t}) are paid by the SAME "
                   f"clean sheet -- S64's largest pair, +0.417. One event, "
                   f"both returns.")
    return out


def candidate_row(out_row, in_row, bank, base, total, club_delta, new_cap,
                  in_starts=None, gain_nc=None):
    """
    One row of the transfer table.

    `bank_aft` is the whole point of O90. `spend` is what THIS move costs;
    `bank_aft` is what is left for the NEXT one, and the planner printed only
    the first. At GW17 that difference was GBP0.1m and a move the user wanted.

    `gain` is net of the concentration price and `raw_gain` is before it, so a
    squad already over the cap is not charged for standing still.
    """
    spend = float(in_row.cost) - float(out_row.cost)
    row = {"out": out_row["name"], "out_xp": out_row.xp,
           "in": in_row["name"], "in_team": in_row.team, "in_xp": in_row.xp,
           "spend": spend, "bank_aft": bank - spend,
           "gain": total - base - club_delta,
           "raw_gain": total - base, "club_cost": -club_delta,
           "new_cap": new_cap}
    # O92. Both optional, so every existing caller and test is unaffected.
    if in_starts is not None:
        row["in_starts"] = bool(in_starts)
    if gain_nc is not None:
        row["gain_nc"] = float(gain_nc)
    return row


def resolve_target(pool, name):
    """
    A named target to the row it means. Returns (row, complaint).

    Exactly one of the two is None. A name that matches nothing, or matches
    several players, yields a complaint rather than a quiet skip: a column
    that disappears reads as "fine", which is the opposite of what happened.
    """
    exact = pool[pool.name.str.lower().eq(name.lower())]
    hit = exact if len(exact) else pool[
        pool.name.str.lower().str.contains(name.lower(), regex=False)]
    if hit.empty:
        return None, f"FPL_TARGET {name!r} matches no player -- NOT checked"
    if len(hit) > 1:
        return None, (f"FPL_TARGET {name!r} is ambiguous "
                      f"({', '.join(hit.name.head(6))}) -- NOT checked. "
                      f"Use the full web name.")
    return hit.iloc[0], None


def get(u):
    return json.load(urllib.request.urlopen(
        urllib.request.Request(u, headers=HDR), timeout=60))
def last_played(boot, get_fn) -> int:
    """
    The last gameweek actually PLAYED, not the last marked `finished`.

    FPL sets `finished` only after the final bonus check, which lands days
    after the football. From Sunday evening until roughly Wednesday a played
    gameweek reads `finished=False, is_current=True`, so `max(finished)`
    returns the week BEFORE it -- and `entry/{id}/event/{gw}/picks/` then
    returns the squad as it was before last week's transfers.

    At GW12 of 2026-27 that handed the planner the GW10 squad: it still
    contained Thiago, who had been sold in GW11, and a bank of GBP0.3m
    instead of GBP0.9m. Every transfer suggestion was computed against a
    squad the user had not owned for a week. The user spotted it -- "I don't
    have Thiago though".

    `run_live_chip` and `run_live_project` already did this correctly; these
    two did not.
    """
    done = {e["id"] for e in boot["events"] if e.get("finished")}
    for e in boot["events"]:
        if e["id"] in done or not e.get("is_current"):
            continue
        fx = get_fn(f"{API}/fixtures/?event={e['id']}")
        if fx and all(x.get("finished_provisional") for x in fx):
            done.add(e["id"])
    return max(done)



def information_label(proj_path) -> str:
    """
    How far the forecast in `proj_path` could see, read OFF that forecast.

    O74. This label used to be `f"from GW{out.gameweek.max()} information"`,
    where `out` is the CHIP pickle -- a different artefact, which the
    projection branch never touches. On 2026-12-15 the planner printed "from
    GW14 information" over a forecast built through GW15, because
    `fpl2_live_chip_out.pkl` had not been rewritten in four days. The number
    was not wrong by accident; it was never a description of the thing it
    was attached to.

    So the information cut is now stamped on the projection by its producer
    (`run_live_project.py`) and read back here. An UNSTAMPED projection
    reports that it is unstamped: an unknown cut is not the same as a cut of
    GW14, and guessing `target - 1` would reintroduce the same defect in a
    quieter form -- it would be right exactly when nothing had gone wrong.
    """
    cut = (C.provenance(proj_path) or {}).get("information_through")
    if cut is None:
        return ("information cut UNRECORDED -- re-run run_live_project.py "
                "to stamp it (O74)")
    return f"from GW{int(cut)} information"


# WHY SECTION D RANGES OVER EVERY CANDIDATE (S77).
#
# Section B used to cut its table to the top 10 by ONE-WEEK gain and section
# D then re-ranked only those ten over four gameweeks. So the horizon could
# never surface a transfer the one-week objective had not already liked --
# the question "what is best over four weeks?" was asked only of the answers
# to "what is best this week?". On 2026-12-24, planning GW17, the shipped run
# recommended N.Williams -> Kayode (+1.43 this week) while Mendy (+3.67 over
# the horizon), Ajayi (+3.49) and Barry -> Calvert-Lewin (+3.31) were
# invisible, because none of the three cleared the one-week top ten.
#
# This is the fourth face of O85's "one week, statelessly", and the one that
# undercuts O84: O84 benched a horizon objective the shipped tool could not
# actually reach. Ranking all of them costs about 55 seconds against the
# 0.3 seconds the one-week pass takes, on a tool that is run once a week
# behind a 250-second projection rebuild.
#
# The cut that remains is a DISPLAY cut, and both tables say what they hid.
SHOW_B, SHOW_HZ = 10, 20


def horizon_gameweeks(fixture_gws, projected_gws) -> list:
    """
    The weeks a horizon can actually be computed for: fixtures AND forecast.

    `gws` used to come from the fixture list alone (`target` .. `target+3`),
    on the assumption that the projection on disk covers the same window. It
    does not have to. `run_live_project.py` writes four weeks starting at the
    week it DECIDES, so a projection built for GW17 covers GW17-20 while the
    GW18 planner asks for GW18-21, and `frame[21]` raised

        KeyError: np.int64(21)

    killing section D outright on 2026-12-28. The crash is invisible whenever
    the projection is fresh, which is R113 exactly: a statistic that is only
    wrong under a condition the data has not yet met is untested, not correct.

    Intersecting is the honest answer -- a horizon cannot run past the end of
    the forecast -- and the caller reports which weeks it lost.
    """
    return sorted(set(fixture_gws) & set(projected_gws))


def horizon_value(frame, gws, chip=None, chip_gw=None) -> float:
    """
    The scoring objective under each week's own column, summed over `gws`.

    A CHIP IS ONE WEEK LONG, so it is applied to `chip_gw` and to no other
    week. Summing a horizon with bench boost switched on for all four would
    price three weeks that will never be played that way -- the opposite
    error to the one O85 found, and just as wrong.

    With `chip` unset this is XI + captain every week, which is what it
    always was.
    """
    tot = 0.0
    for g in gws:
        f = frame.assign(xp=frame[g])
        c = chip if (chip_gw is not None and g == chip_gw) else None
        x, _cap, v = optimise.chip_value(f, "xp", c)
        if x is None:
            return -np.inf
        tot += v
    return tot


def rank_horizon(T, sq_h, avail, wide, gws, chip=None, chip_gw=None):
    """
    Re-rank EVERY candidate in `T` over the horizon. Returns (H2, hz_base).

    `T` is the FULL candidate table, not a top-N. The returned frame carries
    `gw_rank`, the candidate's position in the one-week ranking, so a row
    that the old top-10 gate would have hidden says so in its own output.

    The gain is the SAME objective as section B -- XI + captain, summed over
    the horizon -- or the two columns are different quantities printed side
    by side. A player-level delta overstates a BENCHED player's worth badly:
    selling Thiago reads +15.04 as a raw point difference and +3.83 as a
    change in what the eleven actually score, because he was never in the
    eleven to begin with.
    """
    hz_base = horizon_value(sq_h, gws, chip, chip_gw)
    rows = []
    # `itertuples` renames the column "in" -- it is a Python keyword.
    for rank, (_, r) in enumerate(T.iterrows(), start=1):
        o = sq_h[sq_h.name.eq(r["out"])]
        i = avail[avail.name.eq(r["in"]) & avail.team.eq(r["in_team"])]
        if o.empty or i.empty:
            continue
        inc = i.iloc[0:1].merge(wide, on="player_code", how="left").fillna(
            {g: 0.0 for g in gws})
        ns = pd.concat([sq_h[sq_h.id.ne(o.iloc[0].id)], inc], ignore_index=True)
        v = horizon_value(ns, gws, chip, chip_gw)
        if not np.isfinite(v):
            continue
        row = {"out": r["out"], "in": r["in"], "gw_rank": rank,
               "gw_gain": r["gain"], "hz_gain": v - hz_base}
        # O92/S79. A `gw_gain` of exactly +0.00 is the signature of an
        # incoming player who does not make THIS week's XI, and the horizon
        # can rank him highly on later weeks alone. Verbruggen -> Tzolakis sat
        # at rank 11 of 2,003 in GW18 on +0.00 this week and +2.85 over four.
        if "in_starts" in r.index:
            row["starts"] = "yes" if r["in_starts"] else "NO"
        rows.append(row)
    if not rows:
        return pd.DataFrame(), hz_base
    return (pd.DataFrame(rows).sort_values("hz_gain", ascending=False),
            hz_base)


def main():
    check_chip(CHIP_ENV)
    out = pd.read_pickle(C.cache("fpl2_live_chip_out.pkl"))
    boot = get(f"{API}/bootstrap-static/")
    nxt = next(e for e in boot["events"] if e.get("is_next"))
    src = last_played(boot, get)
    picks = get(f"{API}/entry/{ENTRY}/event/{src}/picks/")
    print(f"squad read from GW{src} picks")
    bank = picks["entry_history"]["bank"] / 10.0

    el = pd.DataFrame([{
        "code": e["code"], "id": e["id"], "name": e["web_name"],
        "cost": e["now_cost"] / 10.0, "owned": float(e["selected_by_percent"]),
        "status": e["status"], "chance": e["chance_of_playing_next_round"],
        "news": e["news"], "team_id": e["team"], "etype": e["element_type"]}
        for e in boot["elements"]])
    tm = {t["id"]: t["short_name"] for t in boot["teams"]}
    el["team"] = el.team_id.map(tm)
    el["position"] = el.etype.map({1: "GK", 2: "DEF", 3: "MID", 4: "FWD"})
    # THE GAMEWEEK BEING DECIDED, not the last one played.
    #
    # This read `out[gameweek == max]` -- the last FINISHED gameweek -- and
    # presented it as the upcoming decision. Every number was therefore
    # computed against last week's opponents. Van Hecke read 5.19 on a GW7
    # fixture against Coventry and 2.42 on his actual GW8 fixture; Botman
    # 4.57 against 2.17. The whole plan was a week stale.
    target = int(nxt["id"])
    chip, chip_note = resolve_chip(CHIP_ENV, target, C.chip_archive(target))
    proj_path = C.cache("fpl2_live_proj.pkl")
    if proj_path.exists():
        pr = pd.read_pickle(proj_path)
        pr = pr[pr.gameweek.eq(target)]
    else:
        pr = pd.DataFrame()
    if pr.empty:
        last = int(out.gameweek.max())
        print(f"!! NO PROJECTION FOR GW{target}. Falling back to the GW{last} "
              f"forecast, which is computed against GW{last}'s opponents and "
              f"is NOT a forecast of GW{target}. Run run_live_project.py first.\n")
        xp = (out[out.gameweek.eq(last)].groupby("player_code", as_index=False)
              .agg(xp=("xp", "mean")))
    else:
        xp = pr.groupby("player_code", as_index=False).agg(xp=("xp", "mean"))
        print(f"forecast: GW{target} projection "
              f"({len(xp):,} players, {information_label(proj_path)})\n")
    pool = el.merge(xp, left_on="code", right_on="player_code", how="inner")
    pool = pool.drop(columns=["code"]).reset_index(drop=True)
    avail = pool[pool.status.eq("a") &
                 (pool.chance.isna() | (pool.chance >= MIN_CHANCE))]

    # AVAILABILITY. The model's `p_appear` is learned from minutes history and
    # knows nothing about today's injury news, so a flagged player keeps his
    # full xp and walks into the XI. An earlier version of this file did
    # exactly that with Calvert-Lewin (status 'd', 50%, foot injury). The
    # transfer POOL was filtered and the squad you already own was not.
    def adjust(df):
        ch = pd.to_numeric(df["chance"], errors="coerce")
        f = np.where(df["status"].eq("a"),
                     np.where(ch.isna(), 1.0, ch / 100.0),
                     np.where(ch.isna(), 0.0, ch / 100.0))
        out = df.copy()
        out["xp_raw"] = out["xp"]
        out["xp"] = out["xp"] * f
        out["avail"] = (f * 100).round().astype(int)
        return out

    ids = [p["element"] for p in picks["picks"]]
    squad = adjust(pool[pool.id.isin(ids)]).reset_index(drop=True)
    # S58 reading aid: a top-rated player who just changed club is
    # over-predicted by ~0.85 pts/gameweek, decaying with tenure. The
    # correction measured +1.0 against an MDE of 6.9 and DROPPED Haaland, so
    # it is not in the model -- it is surfaced here, where a human can
    # discount it and a MILP cannot.
    try:
        from fpl2 import style as _sty
        _panel = pd.read_pickle(C.cache("fpl2_panel_us.pkl"))
        _mv = _sty.live_movers(_panel, squad[["player_code", "team"]])
        squad = squad.merge(_mv, on="player_code", how="left")
        _m = squad[squad["moved"].fillna(False)]
        if len(_m):
            print("CHANGED CLUB this season (S58: top-10 movers run ~0.85 "
                  "pts/gw below forecast):")
            for _, r in _m.sort_values("xp", ascending=False).iterrows():
                print(f"   {r['name']:<16} {r['prev_team']} -> {r['team']}"
                      f"   xp {r['xp']:.2f}")
            print()
    except Exception as e:                                    # noqa: BLE001
        print(f"(club-change flag unavailable: {type(e).__name__})\n")

    flagged = squad[squad.avail < 100]
    if len(flagged):
        print("FLAGGED in your squad (xp scaled by chance of playing):")
        for _, r in flagged.iterrows():
            print(f"   {r['name']:<16} {r['avail']:>3}%  xp {r['xp_raw']:.2f}"
                  f" -> {r['xp']:.2f}   {(r['news'] or '')[:44]}")
        print()
    print(f"GW{nxt['id']} deadline {nxt['deadline_time']} | bank £{bank:.1f}m")
    print("  prices are now_cost, so affordability is MILDLY OPTIMISTIC: a "
          "player who has risen\n  sells for less than he is listed at "
          "(about £1.0m across a full squad)")
    print(f"squad resolved: {len(squad)}/15")
    print(f"CHIP: {optimise.CHIP_LABEL[chip] if chip else 'NONE'}")
    print(f"  {chip_note}")
    print(f"objective: {objective_label(chip)}")
    if chip in ("freehit", "wildcard"):
        print(f"  !! {chip.upper()} GIVES UNLIMITED TRANSFERS. Section B below "
              f"ranks ONE swap and is the wrong question for this week; it is "
              f"shown only to price single moves. Use the wildcard builder.")
    print()

    def best(sq):
        """Value of this squad UNDER THE CHIP IN FORCE, not under no chip."""
        sq = sq.reset_index(drop=True)
        xi, cap, tot = optimise.chip_value(sq, "xp", chip)
        if xi is None:
            return None, None, -np.inf
        return xi.reset_index(drop=True), cap, tot

    def vice(xi, cap):
        """Second-highest xp in the XI. The armband moves here if the captain
        does not play at all, so it is the same argmax rule one place down."""
        rest = xi[xi.id.ne(cap.id)]
        return rest.loc[rest.xp.idxmax()] if len(rest) else None

    xi, cap, base = best(squad)
    squad["role"] = np.where(squad.id.isin(xi.id), "XI", bench_role(chip))
    squad.loc[squad.id.eq(cap.id), "role"] = "CAPTAIN"
    print("=" * 66)
    print(f"A. NO TRANSFER — best XI and armband  [{objective_label(chip)}]")
    print("=" * 66)
    print(squad.sort_values(["role", "xp"], ascending=[True, False])
          [["name", "position", "team", "cost", "xp", "owned", "role"]]
          .to_string(index=False, formatters={
              "cost": "£{:.1f}m".format, "xp": "{:.2f}".format,
              "owned": "{:.1f}%".format}))
    vc = vice(xi, cap)
    squad.loc[squad.id.eq(vc.id), "role"] = "VICE"
    print(f"\n  {objective_label(chip)} = {base:.2f} xp   "
          f"(captain {cap['name']} {cap.xp:.2f}, vice {vc['name']} {vc.xp:.2f})")
    bn = squad[squad.role.eq(bench_role(chip))]
    if optimise.scores_all_15(chip):
        print(f"  boosted: {', '.join(bn.name)}  ({bn.xp.sum():.2f} xp, "
              f"AND IT COUNTS)")
        _xi_only = float(xi.xp.sum()) + float(optimise.pick_captain(xi, "xp").xp)
        print(f"  without the chip this squad would be worth {_xi_only:.2f} "
              f"-- the bench is the difference")
    else:
        print(f"  bench: {', '.join(bn.name)}  ({bn.xp.sum():.2f} xp, does NOT "
              f"score)")

    for _line in concentration_lines(squad, xi, chip, CLUB_CAP):
        print(_line)

    print("\n" + "=" * 66)
    print(f"B. BEST SINGLE TRANSFER (one free, no hit)  "
          f"[gain in {objective_label(chip)}]")
    print("=" * 66)
    rows = []
    held = set(squad.id)
    # O92/R120: the same squad valued with NO chip, so a move that is positive
    # only because of the chip can be named as such.
    base_nc = (optimise.chip_value(squad, "xp", None)[2]
               if chip in optimise.CHIPS_THAT_RESCORE else None)
    for _, o in squad.iterrows():
        cand = avail[(avail.position == o.position) & (~avail.id.isin(held)) &
                     (avail.cost <= o.cost + bank + 1e-9)]
        for _, i in cand.iterrows():
            club = squad[squad.id.ne(o.id)].team.tolist() + [i.team]
            if pd.Series(club).value_counts().max() > C.MAX_PER_CLUB:
                continue
            ns = pd.concat([squad[squad.id.ne(o.id)],
                            pd.DataFrame([i])], ignore_index=True)
            nxi_c, nc, tot = best(ns)
            if np.isfinite(tot):
                # O92/S79. `best` already builds the XI; it was discarded.
                # "does the incoming player actually start?" therefore costs
                # nothing, and section D cannot answer it without this.
                starts = bool(nxi_c is not None and i.id in set(nxi_c.id))
                # O92/R120. Under a chip that RE-SCORES the squad the set of
                # good transfers is structurally different -- 157 of 360
                # positive moves bench the incoming player under bench boost,
                # against 0 of 203 with no chip. The chip lasts one week; the
                # player stays. Neto was bought in GW16 under exactly this and
                # has never started since.
                g_nc = None
                if chip in optimise.CHIPS_THAT_RESCORE:
                    _, _, t_nc = optimise.chip_value(ns, "xp", None)
                    if np.isfinite(t_nc):
                        g_nc = t_nc - base_nc
                # the PRICE of concentration, charged only on the change so a
                # squad already over the cap is not penalised for standing still
                dp = (cc.penalty(club, CLUB_CAP, CLUB_PENALTY)
                      - cc.penalty(squad.team, CLUB_CAP, CLUB_PENALTY))
                rows.append(candidate_row(o, i, bank, base, tot, dp,
                                          nc["name"], in_starts=starts,
                                          gain_nc=g_nc))
    T = pd.DataFrame(rows)
    if T.empty:
        print("  no legal transfer found"); return
    T = T.sort_values("gain", ascending=False).reset_index(drop=True)
    T_SHOW = T.head(SHOW_B).copy()

    # NAMED TARGETS. An unresolvable name is reported, never skipped: a column
    # that quietly disappears is worse than no column, because the absence
    # reads as "fine".
    tgts = []
    for nm in TARGETS:
        row, complaint = resolve_target(pool, nm)
        if complaint:
            print(f"  !! {complaint}")
        else:
            tgts.append(row)

    def squad_after(out_name, in_name, in_team):
        """The fifteen you would own after this candidate swap."""
        inc = avail[avail.name.eq(in_name) & avail.team.eq(in_team)]
        keep = squad[squad.name.ne(out_name)]
        if inc.empty:
            return keep
        return pd.concat([keep, inc.iloc[0:1]], ignore_index=True)

    for t in tgts:
        col, det = [], []
        for _, r in T_SHOW.iterrows():
            v, d = target_reach(t, squad_after(r["out"], r["in"], r["in_team"]),
                                r["bank_aft"], CLUB_CAP, C.MAX_PER_CLUB)
            col.append(v); det.append(d)
        T_SHOW[t["name"][:10]] = col
        T_SHOW[f"_detail_{t['name']}"] = det
    cols = transfer_columns(bool(CLUB_PENALTY), "gain_nc" in T_SHOW.columns,
                            [t["name"][:10] for t in tgts])
    print(T_SHOW[cols].to_string(index=False, formatters={
        "out_xp": "{:.2f}".format, "in_xp": "{:.2f}".format,
        "spend": "£{:+.1f}m".format, "bank_aft": "£{:.1f}m".format,
        "gain": "{:+.2f}".format, "gain_nc": "{:+.2f}".format,
        "raw_gain": "{:+.2f}".format, "club_cost": "{:+.2f}".format}))
    print(f"  showing the top {len(T_SHOW)} of {len(T):,} legal transfers by "
          f"THIS WEEK's gain; section D re-ranks all {len(T):,} over the horizon")
    if "gain_nc" in T_SHOW.columns:
        print(f"  `gain_nc` is the SAME move valued with NO chip. The chip "
              f"lasts one week and the player does not: a row whose gain "
              f"collapses without it is a one-week rental bought with a "
              f"permanent transfer. Neto (GW16, bench boost) was exactly "
              f"that and has not started since. (R120)")
    print(f"  squad clubs: {cc.describe(squad.team, CLUB_CAP)}"
          + (f"   | penalty £{CLUB_PENALTY:.2f} xp per player beyond {CLUB_CAP}"
             if CLUB_PENALTY else "   | CLUB_PENALTY=0 (off)"))
    top = T.iloc[0]
    print(f"\n  best: {top['out']} -> {top['in']} ({top['in_team']}), "
          f"{top['gain']:+.2f} xp, spend £{top['spend']:+.1f}m")
    print(f"  shipped policy takes it if gain > {MIN_GAIN} -> "
          f"{'TAKE IT' if top['gain'] > MIN_GAIN else 'HOLD (below threshold)'}")
    print(f"  bank after it: £{top['bank_aft']:.1f}m of £{bank:.1f}m")
    if tgts:
        print("\n  NEXT-WEEK TARGETS, if you take the move above:")
        first = T_SHOW.iloc[0]
        for t in tgts:
            print("   " + first["_detail_" + t["name"]])
        print("  column key: ok = still reachable | -£x.xm = short by that "
              "much even\n  selling your dearest player in that position | "
              "NxCLU = reachable but N in one club")
    elif not TARGETS:
        print("  (set FPL_TARGET=\"Name, Name\" to see whether a move you are "
              "saving for survives this one)")

    # show the resulting XI, because "is the incoming player even starting?"
    # is the first thing anyone asks and the pre-transfer table cannot say
    o_row = squad[squad.name.eq(top["out"])].iloc[0]
    i_row = adjust(avail[avail.name.eq(top["in"])]).iloc[0]
    ns = pd.concat([squad[squad.id.ne(o_row.id)],
                    pd.DataFrame([i_row])], ignore_index=True)
    nxi, ncap, ntot = best(ns)
    ns["role"] = np.where(ns.id.isin(nxi.id), "XI", bench_role(chip))
    ns.loc[ns.id.eq(ncap.id), "role"] = "CAPTAIN"
    print("\n" + "=" * 66)
    print(f"C. SQUAD AFTER THAT TRANSFER  ({ntot:.2f} xp, was {base:.2f})  "
          f"[{objective_label(chip)}]")
    print("=" * 66)
    print(ns.sort_values(["role", "xp"], ascending=[True, False])
          [["name", "position", "team", "cost", "xp", "avail", "role"]]
          .to_string(index=False, formatters={
              "cost": "£{:.1f}m".format, "xp": "{:.2f}".format,
              "avail": "{}%".format}))
    nb = ns[ns.role.eq(bench_role(chip))]
    nvc = vice(nxi.reset_index(drop=True), ncap)
    ns.loc[ns.id.eq(nvc.id), "role"] = "VICE"
    print(f"\n  captain {ncap['name']} {ncap.xp:.2f}   "
          f"vice {nvc['name']} {nvc.xp:.2f}")
    print(f"  {'boosted' if optimise.scores_all_15(chip) else 'bench'}: "
          f"{', '.join(nb.name)}  ({nb.xp.sum():.2f} xp)")
    print(f"  incoming {top['in']} -> "
          f"{'STARTS' if top['in'] in set(nxi.name) else 'BENCHED'}")

    # ---- D. the same question over the HORIZON -----------------------------
    #
    # Sections A-C price one week, because `chance_of_playing_next_round` is a
    # one-week field. A suspension is not. At GW11 of 2026-27 Thiago was
    # "Suspended until 5 Dec" -- GW11, GW12 and GW13 -- and the projection
    # carried him at 3.47 and 3.42 for two gameweeks he could not play. The
    # one-week answer was Muharemovic -> Khusanov, worth +1.66 that week and
    # +0.34 over four; selling the suspended player was worth about +18.
    #
    # So this section re-ranks the SAME candidate transfers with every
    # gameweek's availability applied (`availability.horizon`). It does not
    # replace sections A-C: the XI you field is still a one-week decision,
    # and `UNKNOWN_WEEKS` is a judgement rather than a measurement.
    import datetime as _dt
    if pr.empty:
        return
    if chip == "freehit":
        print("\n" + "=" * 66)
        print("D. NO HORIZON UNDER FREE HIT")
        print("=" * 66)
        print(f"  The squad reverts after GW{target}, so summing GW{target}-"
              f"{target + 3} would price players you will not own. A free hit "
              f"is a one-week decision by construction.")
        return
    today = _dt.datetime.now(_dt.timezone.utc).date()
    fut = [f for f in get(f"{API}/fixtures/")
           if f.get("event") and target <= f["event"] <= target + 3]
    if not fut:
        return
    fxr = []
    for f in fut:
        ko = _dt.datetime.fromisoformat(
            f["kickoff_time"].replace("Z", "+00:00")).date()
        for tid in (f["team_h"], f["team_a"]):
            fxr.append({"gameweek": int(f["event"]), "team": tm[tid], "kickoff": ko})
    FX = pd.DataFrame(fxr)
    allp = (pr if pr.gameweek.nunique() > 1 else pd.read_pickle(proj_path))
    want = sorted(FX["gameweek"].unique())
    gws = horizon_gameweeks(want, allp.gameweek.unique())
    if not gws:
        print(f"\n  NO HORIZON. Fixtures run GW{want[0]}-{want[-1]}; the "
              f"projection on disk covers "
              f"GW{int(allp.gameweek.min())}-{int(allp.gameweek.max())}. "
              f"Re-run run_live_project.py. (S77)")
        return
    allp = allp[allp.gameweek.isin(gws)]
    base_xp = (allp.groupby(["player_code", "gameweek"], as_index=False)
               .agg(xp=("xp", "mean")))
    el_av = el.rename(columns={"code": "player_code"})[
        ["player_code", "team", "status", "chance", "news"]]
    H = av.horizon(el_av, FX, today)
    hz = (base_xp.merge(H, on=["player_code", "gameweek"], how="left")
          .assign(avail=lambda d: d["avail"].fillna(1.0)))
    hz["adj"] = hz["xp"] * hz["avail"]
    tot = hz.groupby("player_code", as_index=False).agg(
        hz_xp=("adj", "sum"), raw=("xp", "sum"))
    look = el.merge(tot, left_on="code", right_on="player_code", how="inner")
    by_code = look.drop_duplicates("player_code").set_index("player_code")

    print("\n" + "=" * 66)
    print(f"D. OVER THE HORIZON GW{gws[0]}-{gws[-1]} (availability applied every week)")
    print("=" * 66)
    if chip in optimise.CHIPS_THAT_RESCORE:
        rest = ("no other week is in range" if len(gws) < 2 else
                f"GW{gws[1]}-{gws[-1]} are scored on XI + captain")
        print(f"  the chip is applied to GW{target} ONLY; {rest}, "
              f"because a chip lasts one week")
    if len(gws) < len(want):
        short = [g for g in want if g not in gws]
        print(f"  SHORT HORIZON: fixtures run to GW{want[-1]} but the forecast "
              f"stops at GW{gws[-1]}; GW{', GW'.join(str(g) for g in short)} "
              f"not scored. Re-run run_live_project.py for the full window.")
    lost = look[(look.raw - look.hz_xp > 1.0) & look.id.isin(squad.id)]
    if len(lost):
        print("  YOUR players who lose points to unavailability beyond this week:")
        for _, r in lost.sort_values("raw", ascending=False).iterrows():
            print(f"   {r['name']:<16}{r['team']:<5} raw {r['raw']:5.2f} -> "
                  f"{r['hz_xp']:5.2f}   {(r['news'] or '')[:40]}")
        print()
    wide = (hz.pivot_table(index="player_code", columns="gameweek",
                           values="adj").fillna(0.0))
    sq_h = squad.merge(wide, on="player_code", how="left").fillna(
        {g: 0.0 for g in gws})

    H2, _hz_base = rank_horizon(T, sq_h, avail, wide, gws, chip, target)
    if H2.empty:
        return
    shown = H2.head(SHOW_HZ)
    print(shown.to_string(index=False, formatters={
        "gw_gain": "{:+.2f}".format, "hz_gain": "{:+.2f}".format}))
    if len(H2) > len(shown):
        print(f"  ... {len(H2) - len(shown):,} further candidates ranked and "
              f"not shown (all {len(H2):,} were scored over the horizon)")
    if "starts" in shown.columns and (shown["starts"] == "NO").any():
        _n = int((shown["starts"] == "NO").sum())
        print(f"  `starts` = NO on {_n} of the {len(shown)} rows above: that "
              f"player does NOT make THIS week's XI, so his entire ranking "
              f"comes from GW{gws[1] if len(gws) > 1 else gws[0]} onward. "
              f"Buying him spends a transfer now for points later. (S79)")
    best_hz, best_gw = H2.iloc[0], H2.sort_values("gw_gain", ascending=False).iloc[0]
    print(f"\n  `gw_gain` is {objective_label(chip)} for GW{target}; "
          f"`hz_gain` sums the weekly objective over GW{gws[0]}-{gws[-1]}")
    print(f"  best over GW{gws[0]}-{gws[-1]}: {best_hz['out']} -> {best_hz['in']}"
          f"  ({best_hz['hz_gain']:+.2f} horizon, {best_hz['gw_gain']:+.2f} this week)")
    # The old top-10 gate is now visible in the output rather than silent: if
    # the horizon winner ranked below SHOW_B this week, the shipped planner
    # could not have found it before S77.
    if best_hz["gw_rank"] > SHOW_B:
        print(f"  ^ it ranked #{int(best_hz['gw_rank'])} of {len(H2):,} on THIS "
              f"WEEK's gain -- outside the top {SHOW_B}, so the pre-S77 "
              f"planner could not have surfaced it")
    if best_hz["in"] != best_gw["in"] or best_hz["out"] != best_gw["out"]:
        print(f"  the ONE-WEEK answer was {best_gw['out']} -> {best_gw['in']}"
              f"  ({best_gw['hz_gain']:+.2f} horizon) -- they DISAGREE")


if __name__ == "__main__":
    main()
