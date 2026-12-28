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


def horizon_value(frame, gws) -> float:
    """XI + captain under each week's own column, summed over `gws`."""
    tot = 0.0
    for g in gws:
        f = frame.assign(xp=frame[g])
        x = optimise.best_xi(f, "xp")
        if x is None:
            return -np.inf
        tot += float(x.xp.sum()) + float(x.xp.max())
    return tot


def rank_horizon(T, sq_h, avail, wide, gws):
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
    hz_base = horizon_value(sq_h, gws)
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
        v = horizon_value(ns, gws)
        if not np.isfinite(v):
            continue
        rows.append({"out": r["out"], "in": r["in"], "gw_rank": rank,
                     "gw_gain": r["gain"], "hz_gain": v - hz_base})
    if not rows:
        return pd.DataFrame(), hz_base
    return (pd.DataFrame(rows).sort_values("hz_gain", ascending=False),
            hz_base)


def main():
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
    print(f"squad resolved: {len(squad)}/15\n")

    def best(sq):
        sq = sq.reset_index(drop=True)
        xi = optimise.best_xi(sq, "xp")
        if xi is None:
            return None, None, -np.inf
        xi = xi.reset_index(drop=True)
        cap = optimise.pick_captain(xi, "xp")
        return xi, cap, float(xi.xp.sum()) + float(cap.xp)

    def vice(xi, cap):
        """Second-highest xp in the XI. The armband moves here if the captain
        does not play at all, so it is the same argmax rule one place down."""
        rest = xi[xi.id.ne(cap.id)]
        return rest.loc[rest.xp.idxmax()] if len(rest) else None

    xi, cap, base = best(squad)
    squad["role"] = np.where(squad.id.isin(xi.id), "XI", "BENCH")
    squad.loc[squad.id.eq(cap.id), "role"] = "CAPTAIN"
    print("=" * 66); print("A. NO TRANSFER — best XI and armband from what you own")
    print("=" * 66)
    print(squad.sort_values(["role", "xp"], ascending=[True, False])
          [["name", "position", "team", "cost", "xp", "owned", "role"]]
          .to_string(index=False, formatters={
              "cost": "£{:.1f}m".format, "xp": "{:.2f}".format,
              "owned": "{:.1f}%".format}))
    vc = vice(xi, cap)
    squad.loc[squad.id.eq(vc.id), "role"] = "VICE"
    print(f"\n  XI + captain = {base:.2f} xp   (captain {cap['name']} {cap.xp:.2f},"
          f" vice {vc['name']} {vc.xp:.2f})")
    bn = squad[squad.role.eq("BENCH")]
    print(f"  bench: {', '.join(bn.name)}  ({bn.xp.sum():.2f} xp)")

    print("\n" + "=" * 66); print("B. BEST SINGLE TRANSFER (one free, no hit)")
    print("=" * 66)
    rows = []
    held = set(squad.id)
    for _, o in squad.iterrows():
        cand = avail[(avail.position == o.position) & (~avail.id.isin(held)) &
                     (avail.cost <= o.cost + bank + 1e-9)]
        for _, i in cand.iterrows():
            club = squad[squad.id.ne(o.id)].team.tolist() + [i.team]
            if pd.Series(club).value_counts().max() > C.MAX_PER_CLUB:
                continue
            ns = pd.concat([squad[squad.id.ne(o.id)],
                            pd.DataFrame([i])], ignore_index=True)
            _, nc, tot = best(ns)
            if np.isfinite(tot):
                # the PRICE of concentration, charged only on the change so a
                # squad already over the cap is not penalised for standing still
                dp = (cc.penalty(club, CLUB_CAP, CLUB_PENALTY)
                      - cc.penalty(squad.team, CLUB_CAP, CLUB_PENALTY))
                rows.append({"out": o["name"], "out_xp": o.xp, "in": i["name"],
                             "in_team": i.team, "in_xp": i.xp,
                             "spend": i.cost - o.cost, "gain": tot - base - dp,
                             "raw_gain": tot - base, "club_cost": -dp,
                             "new_cap": nc["name"]})
    T = pd.DataFrame(rows)
    if T.empty:
        print("  no legal transfer found"); return
    T = T.sort_values("gain", ascending=False).reset_index(drop=True)
    T_SHOW = T.head(SHOW_B)
    cols = ["out", "out_xp", "in", "in_team", "in_xp", "spend", "gain", "new_cap"]
    if CLUB_PENALTY:
        cols = ["out", "in", "in_team", "spend", "raw_gain", "club_cost",
                "gain", "new_cap"]
    print(T_SHOW[cols].to_string(index=False, formatters={
        "out_xp": "{:.2f}".format, "in_xp": "{:.2f}".format,
        "spend": "£{:+.1f}m".format, "gain": "{:+.2f}".format,
        "raw_gain": "{:+.2f}".format, "club_cost": "{:+.2f}".format}))
    print(f"  showing the top {len(T_SHOW)} of {len(T):,} legal transfers by "
          f"THIS WEEK's gain; section D re-ranks all {len(T):,} over the horizon")
    print(f"  squad clubs: {cc.describe(squad.team, CLUB_CAP)}"
          + (f"   | penalty £{CLUB_PENALTY:.2f} xp per player beyond {CLUB_CAP}"
             if CLUB_PENALTY else "   | CLUB_PENALTY=0 (off)"))
    top = T.iloc[0]
    print(f"\n  best: {top['out']} -> {top['in']} ({top['in_team']}), "
          f"{top['gain']:+.2f} xp, spend £{top['spend']:+.1f}m")
    print(f"  shipped policy takes it if gain > {MIN_GAIN} -> "
          f"{'TAKE IT' if top['gain'] > MIN_GAIN else 'HOLD (below threshold)'}")

    # show the resulting XI, because "is the incoming player even starting?"
    # is the first thing anyone asks and the pre-transfer table cannot say
    o_row = squad[squad.name.eq(top["out"])].iloc[0]
    i_row = adjust(avail[avail.name.eq(top["in"])]).iloc[0]
    ns = pd.concat([squad[squad.id.ne(o_row.id)],
                    pd.DataFrame([i_row])], ignore_index=True)
    nxi, ncap, ntot = best(ns)
    ns["role"] = np.where(ns.id.isin(nxi.id), "XI", "BENCH")
    ns.loc[ns.id.eq(ncap.id), "role"] = "CAPTAIN"
    print("\n" + "=" * 66)
    print(f"C. XI AFTER THAT TRANSFER  ({ntot:.2f} xp, was {base:.2f})")
    print("=" * 66)
    print(ns.sort_values(["role", "xp"], ascending=[True, False])
          [["name", "position", "team", "cost", "xp", "avail", "role"]]
          .to_string(index=False, formatters={
              "cost": "£{:.1f}m".format, "xp": "{:.2f}".format,
              "avail": "{}%".format}))
    nb = ns[ns.role.eq("BENCH")]
    nvc = vice(nxi.reset_index(drop=True), ncap)
    ns.loc[ns.id.eq(nvc.id), "role"] = "VICE"
    print(f"\n  captain {ncap['name']} {ncap.xp:.2f}   "
          f"vice {nvc['name']} {nvc.xp:.2f}")
    print(f"  bench: {', '.join(nb.name)}  ({nb.xp.sum():.2f} xp)")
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

    H2, _hz_base = rank_horizon(T, sq_h, avail, wide, gws)
    if H2.empty:
        return
    shown = H2.head(SHOW_HZ)
    print(shown.to_string(index=False, formatters={
        "gw_gain": "{:+.2f}".format, "hz_gain": "{:+.2f}".format}))
    if len(H2) > len(shown):
        print(f"  ... {len(H2) - len(shown):,} further candidates ranked and "
              f"not shown (all {len(H2):,} were scored over the horizon)")
    best_hz, best_gw = H2.iloc[0], H2.sort_values("gw_gain", ascending=False).iloc[0]
    print(f"\n  both columns are XI + captain; `hz_gain` sums them over "
          f"GW{gws[0]}-{gws[-1]}")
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
