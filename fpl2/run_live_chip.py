#!/usr/bin/env python3
"""
What does the CHIP POLICY say about the wildcard, right now, for the real squad?

The user's point, and it is correct: this is a data-driven project, so the
decision to play a chip should come from `chips.rolling_policy` -- which was
measured at +119.8 pts/season over 8 holdout seasons (S50) -- and not from
anybody's reading of the fixtures.

THREE DEFECTS IN THE EXISTING LIVE PATH, fixed here:

  1. **The live cache is never invalidated.** `run_live_glm.py` does
     `if LIVE.exists(): cur = pd.read_pickle(LIVE)` with no freshness check.
     It currently holds GW1-7 and GW7 is the last finished, so it happens to
     be correct today -- but the moment GW8 finishes, every run would keep
     using GW1-7 for ever. This file asks the API which gameweeks are finished
     and REBUILDS whenever the cache does not match.

  2. **It trains on four seasons, not ten.** `data.load_raw()` without
     `extended=True` omits 2016-17..2021-22, which S46 added.

  3. **It predates the Understat switch.** With `USE_UNDERSTAT_FEATURES` now
     True (M27), the training panel carries `us_*` columns and a live panel
     built without them would hand the model all-NaN features. Understat is
     pulled for 2026-27 and attached.
"""
from __future__ import annotations
import json, os, sys, time, urllib.request
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fpl2 import (config as C, chips, data, features, live, model,  # noqa: E402
                  optimise, rates, team, understat)

API = "https://fantasy.premierleague.com/api"
HDR = {"User-Agent": "Mozilla/5.0"}
SEASON = "2026-27"
LIVE = C.cache("fpl2_live2627.pkl")
PANEL = C.cache("fpl2_panel_us.pkl")
ENTRY = int(os.environ.get("FPL_ENTRY") or 0)   # export FPL_ENTRY=<your team id>


def api(p):
    return json.load(urllib.request.urlopen(
        urllib.request.Request(f"{API}/{p}", headers=HDR), timeout=60))


class _WP:
    def __init__(self, est):
        from sklearn.pipeline import make_pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler
        self.pre = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        self.est = est
    def fit(self, X, y, sample_weight=None):
        self.est.fit(self.pre.fit_transform(X), y, sample_weight=sample_weight); return self
    def predict(self, X): return self.est.predict(self.pre.transform(X))


def main():
    from sklearn.linear_model import PoissonRegressor
    t0 = time.time()
    features.USE_UNDERSTAT_FEATURES = True
    rates._reg = lambda s=0: _WP(PoissonRegressor(alpha=1.0, max_iter=500))

    boot = api("bootstrap-static/")
    finished = sorted(e["id"] for e in boot["events"]
                      if e.get("finished") or (e.get("is_current") and all(
                          x.get("finished_provisional")
                          for x in api(f"fixtures/?event={e['id']}"))))
    nxt = next((e for e in boot["events"] if e.get("is_next")), None)
    gw = int(nxt["id"]) if nxt else max(finished) + 1
    print(f"finished GW {finished} | next GW{gw} deadline {nxt['deadline_time']}",
          flush=True)

    # --- 1. live panel, with an ACTUAL freshness check -----------------------
    cur = pd.read_pickle(LIVE) if LIVE.exists() else None
    have = sorted(int(g) for g in cur["gameweek"].unique()) if cur is not None else []
    if have != finished:
        print(f"cache has {have}, API says {finished} -> REBUILDING", flush=True)
        cur = live.build(SEASON)
        cur.to_pickle(LIVE)
    else:
        print(f"cache matches the API ({have}) -> reusing", flush=True)

    # --- 2. ten seasons of history, not four --------------------------------
    raw = pd.concat([data.load_raw(extended=True), cur], ignore_index=True)
    # `load_raw` derives `kickoff` from `kickoff_time`; the live frame comes
    # straight from the API and never passes through it, so after the concat
    # every live row has kickoff = NaT. `build_panel` aggregates that into
    # `kickoff_first`, and `understat.join_season` matches teams by FIXTURE
    # DATE -- so the live season silently joined ZERO Understat rows and
    # `attach` then overwrote the historical us_* columns with NaN.
    raw["kickoff"] = pd.to_datetime(raw["kickoff_time"], errors="coerce",
                                    utc=True, format="ISO8601")
    panel = data.build_panel(raw)
    tf = team.team_fixtures(raw)
    print(f"[{time.time()-t0:4.0f}s] panel {panel.shape}, "
          f"seasons {panel['season'].nunique()}", flush=True)

    # --- 3. Understat for the live season too --------------------------------
    # attach ALL seasons in one call. Calling it per-season is unsafe: when a
    # season joins nothing it returns `panel.assign(us_*=NaN)`, which wipes
    # whatever was already there -- that is how a pre-merge of the historical
    # columns followed by `attach(seasons=[SEASON])` produced 0.0% coverage
    # everywhere rather than just in the live season.
    try:
        panel = understat.attach(panel)
        print(f"[{time.time()-t0:4.0f}s] understat attached for {SEASON}", flush=True)
    except Exception as e:                                       # noqa: BLE001
        print(f"[{time.time()-t0:4.0f}s] understat {SEASON} unavailable "
              f"({type(e).__name__}); `_avail` falls back to FPL columns", flush=True)
    cov = panel[panel["season"].eq(SEASON) & (panel["minutes"] > 0)]
    if "us_xg" in panel.columns and len(cov):
        print(f"      us_xg coverage in {SEASON}: {cov['us_xg'].notna().mean()*100:.1f}%",
              flush=True)
    # Understat is a third-party scrape and the panel is not. When the site is
    # down the last good pickle stays on disk and `attach` joins it silently,
    # so the us_* features describe an older week than the FPL columns beside
    # them. Coverage alone does not say that -- it fell 99.4% -> 88.3% on
    # 2026-11-05 and nothing in the run objected.
    st = understat.staleness(panel, SEASON)
    if st.get("stale"):
        # S70 priced this: a frozen Understat scored +5.9 pts/season against a
        # current one (t 1.67, MDE 10.0) with NO dose-response in staleness --
        # +0.000, +0.271, -0.125, +0.535, -0.021 by weeks past the freeze. So
        # this is INFORMATION, not a warning: it says the data is old, not
        # that the forecast is wrong. It was phrased as an alarm for four
        # weeks before anyone measured it.
        print(f"\n  understat is {st['gap']} gameweek(s) behind "
              f"(panel GW{st['panel_gw']}, understat GW{st['us_gw']}). "
              f"S70: not\n     detectably costly; `python fpl2/pull_understat.py` "
              f"closes it when the site returns.\n", flush=True)
    else:
        print(f"      understat current: GW{st['us_gw']} = panel GW{st['panel_gw']}",
              flush=True)

    # `PANEL` was declared at the top of this file and never written, so the
    # only producer of `fpl2_panel_us.pkl` was an ad-hoc command in some past
    # session. `plan_gw.py` reads it for the S58 club-change aid and was
    # therefore reading a panel frozen on 2026-10-22 -- a cache with no
    # producer ages silently and nothing in the pipeline can notice.
    panel.to_pickle(PANEL)
    print(f"[{time.time()-t0:4.0f}s] wrote {PANEL.name} "
          f"({PANEL.stat().st_size/1e6:.0f} MB)", flush=True)

    feats, names = features.build(panel, tf)
    out = model.walk_forward(feats, tf, names, SEASON)
    print(f"[{time.time()-t0:4.0f}s] forecast done, {len(names)} features", flush=True)
    out.to_pickle(C.cache("fpl2_live_chip_out.pkl"))

    # --- the real squad ------------------------------------------------------
    el = {e["id"]: e for e in boot["elements"]}
    picks = api(f"entry/{ENTRY}/event/{max(finished)}/picks/")
    ids = [p["element"] for p in picks["picks"]]
    squad = [el[i]["code"] for i in ids if i in el]
    used = {c["name"] for c in (picks.get("active_chip") and [{"name": picks["active_chip"]}] or [])}
    hist_api = api(f"entry/{ENTRY}/history/")
    played = {c["name"] for c in hist_api.get("chips", [])}
    print(f"\nsquad: {len(squad)} players | chips already played: "
          f"{sorted(played) if played else 'NONE'}", flush=True)

    # --- the policy ----------------------------------------------------------
    # THE POLICY'S HORIZON. `chips.rolling_policy` reads
    # `visible = [g for g in present if gw <= g <= gw + KNOWN]` with KNOWN = 4,
    # but `present` comes from the grid -- and a live grid holds only FINISHED
    # gameweeks. So the policy ran with ONE week of visibility instead of the
    # four its +119.8/season was measured with, and every chip's benefit was
    # estimated from a single fixture. Fold the forward projection in so the
    # unplayed weeks are present too.
    last = int(out["gameweek"].max())
    fc = out[["season", "gameweek", C.PLAYER_KEY, "xp"]]
    pjp = C.cache("fpl2_live_proj.pkl")
    if pjp.exists():
        pj = pd.read_pickle(pjp)
        pj = pj[pj["gameweek"] > last][["season", "gameweek", C.PLAYER_KEY, "xp"]]
        if not pj.empty:
            fc = pd.concat([fc, pj], ignore_index=True)
            print(f"  policy horizon: GW{last} + projected "
                  f"GW{int(pj.gameweek.min())}-{int(pj.gameweek.max())}", flush=True)
    else:
        print("  !! no projection on disk -- the chip policy will see ONE week "
              "instead of KNOWN=4. Run run_live_project.py first.", flush=True)
    base = panel[panel["season"].eq(SEASON)]
    gws = sorted(set(base["gameweek"]).union(fc["gameweek"]))
    grid = data.with_blanks(base, SEASON)
    future = fc[~fc["gameweek"].isin(base["gameweek"].unique())]
    if not future.empty:
        # unplayed weeks: carry cost/position/team forward, points unknown (0)
        meta = (grid.sort_values("gameweek").groupby(C.PLAYER_KEY, as_index=False)
                .agg(cost=("cost", "last"), position=("position", "last"),
                     team=("team", "last")))
        add = future.merge(meta, on=C.PLAYER_KEY, how="inner")
        add["points"] = 0.0; add["minutes"] = 0.0; add["fixtures"] = 1.0
        grid = pd.concat([grid, add], ignore_index=True, sort=False)
    grid = grid.merge(fc, on=["season", "gameweek", C.PLAYER_KEY],
                      how="left", suffixes=("", "_fc"))
    if "xp_fc" in grid.columns:
        grid["xp"] = grid["xp"].fillna(grid["xp_fc"])
    grid["xp"] = grid["xp"].fillna(0.0)
    grid.loc[grid["fixtures"] <= 0, "xp"] = 0.0

    # THE GAMEWEEK BEING DECIDED. This asked the policy about `last` -- the
    # last FINISHED gameweek -- so at the GW9 deadline it was deciding GW8,
    # which has already been played. Same defect class as plan_gw and
    # build_wildcard_now had: using the week that happened instead of the one
    # in front of you. The secretary rule is calendar-driven, so this also
    # decided whether the chip could fire AT ALL (it observes through GW8).
    name = {e["code"]: e["web_name"] for e in boot["elements"]}
    decide_gw = int(nxt["id"]) if nxt else last + 1
    week = grid[grid["gameweek"].eq(decide_gw)]
    if week.empty:
        print(f"  !! no rows for GW{decide_gw}; falling back to GW{last}",
              flush=True)
        decide_gw, week = last, grid[grid["gameweek"].eq(last)]
    held = week[week[C.PLAYER_KEY].isin(squad)]
    avail = [c for c in ("wildcard", "freehit", "bboost", "3xc")
             if c not in played]
    policy = chips.rolling_policy(grid, "xp")

    # WARM THE SECRETARY RULE. `rolling_policy` is stateful: it observes the
    # first LOOK of each window and only fires on a week that beats what it
    # saw. The backtest calls it once per gameweek so that memory fills; this
    # file called it ONCE, leaving `seen` empty, and past the cut the firing
    # test `b > seen.get(key, 0.0)` became `b > 0` -- every chip with a
    # positive benefit fired. The live path was not the measured policy.
    #
    # `squad_at` returns the squad held AT the deadline, i.e. the PREVIOUS
    # week's picks: `event/{gw}/picks/` reports the squad AFTER that week's
    # transfers, so a wildcard week measured against its own new squad shows
    # almost no benefit (GW9 2026-27: 8.89 post vs 19.96 pre).
    _picks_cache: dict = {}

    def squad_at(gw: int):
        src = gw - 1
        if src < 1:
            return []
        if src not in _picks_cache:
            try:
                pk = api(f"entry/{ENTRY}/event/{src}/picks/")
                _picks_cache[src] = [el[p["element"]]["code"]
                                     for p in pk["picks"] if p["element"] in el]
            except Exception:                                  # noqa: BLE001
                _picks_cache[src] = []
        return _picks_cache[src]

    chips.warm_up(policy, grid, [g for g in finished if g < decide_gw],
                  squad_at, played={c["name"]: c["event"]
                                    for c in hist_api.get("chips", [])})
    print(f"  secretary rule warmed on GW{min(finished)}-{decide_gw-1}", flush=True)
    decision = policy(decide_gw, squad, week, avail)

    # PERSIST THE DECISION (O91). It used to be computed here and printed four
    # lines below, and that was all: `fpl2_live_chip_out.pkl` carries the
    # FORECAST FRAME, not the chip call. So nothing joined this script's answer
    # to `plan_gw.py`, which needs it -- a chip changes what scores (O89) -- and
    # the join was a human reading two terminals. O85 called that the root of
    # its first site; it is the last of the four still open.
    #
    # The file is the artefact and the sidecar is its provenance, deliberately
    # with no facts duplicated between them (O74): who and when live in the
    # stamp, what was decided lives in the JSON, and a consumer reads both.
    rec = {"decide_gw": decide_gw, "decision": decision, "available": avail,
           "played": sorted(played), "information_through": int(max(finished))}
    dec_path = C.chip_archive(decide_gw)
    dec_path.write_text(json.dumps(rec, indent=2) + "\n")
    C.stamp(dec_path, "run_live_chip.py")

    print("\n" + "=" * 70)
    print(f"CHIP POLICY (S50: +119.8 pts/season, 7/8 seasons) -- deciding GW{decide_gw}")
    print("=" * 70)
    print(f"  chips available : {avail}")
    print(f"  policy says     : {decision if decision else 'PLAY NOTHING'}")
    print(f"  stamped to      : {dec_path.name}  "
          f"(plan_gw.py reads this; FPL_CHIP overrides it)")
    xi = optimise.best_xi(held, "xp")
    if xi is not None:
        bench = held[~held[C.PLAYER_KEY].isin(xi[C.PLAYER_KEY])]
        cap = optimise.pick_captain(xi, "xp")
        print(f"  current XI xp   : {xi['xp'].sum():.2f}")
        print(f"  bench xp        : {bench['xp'].sum():.2f}  "
              f"(bench boost is worth about this)")
        print(f"  captain (argmax): {name.get(cap[C.PLAYER_KEY], '?')} "
              f"xp {cap['xp']:.2f}")
        pool = week[week["fixtures"] > 0]
        best = optimise.optimise_squad(
            pool.groupby(C.PLAYER_KEY, as_index=False).agg(
                xp=("xp", "mean"), cost=("cost", "first"),
                position=("position", "first"), team=("team", "first")),
            "xp", budget=C.BUDGET)
        if best is not None:
            bx = optimise.best_xi(best.merge(
                pool[[C.PLAYER_KEY, "xp"]].drop_duplicates(C.PLAYER_KEY),
                on=C.PLAYER_KEY, suffixes=("", "_w")), "xp")
            if bx is not None:
                print(f"  unconstrained-rebuild XI xp: {bx['xp'].sum():.2f}  "
                      f"(wildcard ceiling, ignores your actual budget)")
    print(f"\ndone in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
