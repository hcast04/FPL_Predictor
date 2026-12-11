"""
The canonical panel: exactly one row per (season, gameweek, player).

Two things this module exists to make impossible:

  * joining on a name. `web_name` is not unique -- "Palmer" is both Cole Palmer
    (CHE, MID) and an Ipswich goalkeeper. Everything keys on `player_code`,
    which is stable across seasons.
  * losing a double gameweek. A player with two fixtures in one gameweek scores
    in both. The panel sums them and records `fixtures` so nothing downstream
    has to guess.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import config as C

# "AM" is ASSISTANT MANAGER, not attacking midfielder (M40). FPL added the
# Assistant Manager chip in 2024-25 from GW23: a manager fills a separate chip
# slot for three gameweeks, is never one of the fifteen and never in the XI.
# Mapping it to "MID" put 20 managers in the midfield pool at 0.5-1.5m scoring
# up to 9.1 pts/gw without playing a minute -- the most cost-efficient asset a
# squad optimiser can see. It is left UNMAPPED so the `notna()` filter below
# drops all 322 rows. Modelling the chip would need its own slot, not a
# position.
_POS_MAP = {"GK": "GK", "GKP": "GK", "DEF": "DEF", "MID": "MID",
            "FWD": "FWD"}

_SUM_COLS = ["total_points", "minutes", "goals_scored", "assists",
             "clean_sheets", "goals_conceded", "saves", "bonus", "bps",
             "expected_goals", "expected_assists", "starts",
             "defensive_contribution", "yellow_cards", "red_cards"]
# Market signals (O40). Carried through the panel but NOT summed across a
# double gameweek -- `selected` is a stock, not a flow, and adding a player's
# two fixtures would double his ownership. `first` is exact: the API reports
# one ownership figure per gameweek regardless of how many matches are played.
_MARKET_COLS = ["selected", "transfers_in", "transfers_out", "transfers_balance"]
_FIRST_COLS = ["position", "team_name", "team_short_name", "price_at_collection",
               "player_name"]


EXPECTED_COLS = ["expected_goals", "expected_assists",
                 "expected_goal_involvements", "expected_goals_conceded"]
COVERAGE_ZERO_THRESHOLD = 0.95
COVERAGE_MIN_MINUTES = 60


def apply_coverage_mask(d: pd.DataFrame) -> pd.DataFrame:
    """
    Mask expected-stats for gameweeks where they were never collected.

    In 2022-23 gameweeks 1-32, 100% of players with >=60 minutes have
    expected_goals == 0. That is absent data, not a measurement: a striker who
    played 90 minutes did not generate zero threat. Trained on as zeros, it
    teaches the model exactly the wrong thing.

    Detected from the data rather than hardcoded, so a future collection gap is
    caught the same way.
    """
    if "expected_goals" not in d.columns:
        return d
    played = d[pd.to_numeric(d["minutes"], errors="coerce").fillna(0)
               >= COVERAGE_MIN_MINUTES]
    if played.empty:
        return d
    zero_rate = (played.assign(_z=pd.to_numeric(played["expected_goals"],
                                                errors="coerce").fillna(0).eq(0))
                 .groupby(["season", "gameweek"])["_z"].mean())
    bad = set(zero_rate[zero_rate > COVERAGE_ZERO_THRESHOLD].index)
    if not bad:
        return d
    key = list(zip(d["season"], d["gameweek"]))
    mask = np.array([k in bad for k in key])
    for c in EXPECTED_COLS:
        if c in d.columns:
            d.loc[mask, c] = np.nan
    return d


def load_raw(extended: bool = False) -> pd.DataFrame:
    """
    The historical CSV, typed and position-normalised. One row per fixture.

    `extended=True` prepends 2020-21 and 2021-22 from the public FPL exports
    (see `legacy_seasons.py`). Those seasons carry no expected-stats and no
    `starts` -- FPL added both in 2022-23 -- so those columns arrive as NaN and
    MUST stay NaN. Their value is making 2022-23 a usable holdout, which takes
    the season-cluster count from 3 to 4 and the significance bar from
    |t| > 4.30 to 3.18 (R32). Default stays False so every prior result is
    reproducible unchanged.
    """
    d = pd.read_csv(C.HISTORICAL, compression="gzip", low_memory=False)
    if extended:
        from . import legacy_seasons as _ls
        d = pd.concat([_ls.load_all(), d], ignore_index=True, sort=False)
    for c in _SUM_COLS + ["price_at_collection"]:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    d["position"] = d["position"].map(_POS_MAP)
    d = d[d["position"].notna()].copy()
    # `format="ISO8601"` is NOT decoration. The two sources spell the same
    # instant differently -- the public exports use "2016-08-15T19:00:00Z" and
    # `historical_fpl.csv.gz` uses "2022-08-05 19:00:00+00:00" -- and
    # `to_datetime` infers ONE format from the first non-null value, then
    # coerces everything that disagrees to NaT. With `extended=True` the
    # exports come first, so all four seasons in the main CSV (2022-23 to
    # 2025-26, 113,582 rows) silently lost their kickoff. Each source parses
    # at 100% ALONE, which is why this survived: it only appears once they are
    # concatenated, i.e. only on the ten-season path S46 added.
    #
    # Downstream, `understat.join_season` matches on fixture DATE, so those
    # four seasons joined ZERO Understat rows and trained on NaN us_* features
    # -- the four most recent complete seasons, the ones that matter most.
    d["kickoff"] = pd.to_datetime(d["kickoff_time"], errors="coerce",
                                  utc=True, format="ISO8601")
    return apply_coverage_mask(d)


def build_panel(raw: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Collapse to one row per (season, gameweek, player_code).

    `fixtures` is the number of matches that player had in that gameweek:
    0 = blank (no fixture), 1 = normal, 2+ = double. Downstream code must
    branch on this rather than assuming one fixture per gameweek.
    """
    d = load_raw() if raw is None else raw
    # `min_count=1` so an all-NaN group stays NaN instead of collapsing to 0.0.
    #
    # Without it, `apply_coverage_mask`'s work is silently undone here: it NaNs
    # expected-stats for 2022-23 GW1-32 where they were never collected (45.2%
    # of 60+ minute rows in raw), and pandas' .sum() turns every one of those
    # into a genuine-looking 0.0. Absent data then re-enters as evidence --
    # polluting the xG/xA TRAINING TARGETS for ~21% of all training rows, and
    # inflating every conversion factor, because real goals get divided by an
    # expected total that includes false zeros (MID xA->assists 1.459 vs an
    # honest 1.339). Found via B.Fernandes's 3x assist over-prediction (O43).
    #
    # The identical bug was fixed once already in external.py. It recurred here
    # because `.sum()` reads as obviously correct.
    agg = {c: (c, lambda x: x.sum(min_count=1)) for c in _SUM_COLS if c in d.columns}
    agg.update({c: (c, "first") for c in _FIRST_COLS if c in d.columns})
    agg.update({c: (c, "first") for c in _MARKET_COLS if c in d.columns})
    agg["fixtures"] = ("fixture_id", "nunique")
    agg["opponents"] = ("opponent_short_name", lambda s: tuple(s))
    agg["kickoff_first"] = ("kickoff", "min")
    panel = (d.groupby(["season", "gameweek", C.PLAYER_KEY], as_index=False)
               .agg(**agg))
    # a global chronological index, so "before" is unambiguous across seasons
    seasons = sorted(panel["season"].unique())
    order = {s: i for i, s in enumerate(seasons)}
    panel["t"] = panel["season"].map(order) * 38 + panel["gameweek"]
    panel = panel.rename(columns={"price_at_collection": "cost",
                                  "team_short_name": "team",
                                  "total_points": "points"})
    return panel.sort_values(["t", C.PLAYER_KEY]).reset_index(drop=True)


def with_blanks(panel: pd.DataFrame, season: str) -> pd.DataFrame:
    """
    Reindex a season so every player has a row in every gameweek.

    In the raw data a BLANK gameweek is a MISSING ROW, not a row with
    fixtures == 0. Code that iterates gameweeks and looks players up will
    silently skip blanks and treat them as "no information" rather than
    "scores nothing". Build the explicit grid when that distinction matters
    (squad simulation, horizon scoring); use the compact panel otherwise.
    """
    s = panel[panel["season"].eq(season)]
    gws = sorted(s["gameweek"].unique())
    players = s[C.PLAYER_KEY].unique()
    grid = pd.MultiIndex.from_product([gws, players],
                                      names=["gameweek", C.PLAYER_KEY])
    out = (s.set_index(["gameweek", C.PLAYER_KEY])
             .reindex(grid)
             .reset_index())
    out["season"] = season
    # a reindexed row is a genuine blank: no fixture, no points
    filled = out["fixtures"].isna()
    out.loc[filled, "fixtures"] = 0
    out.loc[filled, "points"] = 0.0
    out.loc[filled, "minutes"] = 0.0
    for c in ("position", "team", "cost"):
        if c in out.columns:
            out[c] = out.groupby(C.PLAYER_KEY)[c].transform(
                lambda x: x.ffill().bfill())
    return out


def usable_gameweeks(panel: pd.DataFrame) -> pd.DataFrame:
    """Drop gameweeks too small to evaluate (pre-season, partial scrapes)."""
    n = panel.groupby(["season", "gameweek"])[C.PLAYER_KEY].transform("size")
    return panel[n >= C.MIN_PLAYERS_PER_GAMEWEEK].copy()


def sanity_report(panel: pd.DataFrame) -> dict:
    """Numbers worth eyeballing before trusting anything built on the panel."""
    dup = panel.duplicated(["season", "gameweek", C.PLAYER_KEY]).sum()
    return {
        "rows": len(panel),
        "seasons": sorted(panel["season"].unique()),
        "duplicate_player_gameweeks": int(dup),
        "double_gameweeks": int((panel["fixtures"] >= 2).sum()),
        "blank_gameweeks": int((panel["fixtures"] == 0).sum()),
        "players": int(panel[C.PLAYER_KEY].nunique()),
        "positions": panel["position"].value_counts().to_dict(),
        "mean_points": round(float(panel["points"].mean()), 4),
    }


# --- the season in progress (O65) --------------------------------------------
# `load_raw` reads the historical CSV, which ends at the last COMPLETE season.
# The season in PROGRESS reaches the panel only through the FPL API cache that
# `run_live_chip.py` writes. So `build_panel(load_raw())` returns a panel that
# looks complete, passes `sanity_report`, and ends in May.
#
# It cost 9,267 rows of 2026-27 during the M40 fix, caught only because the row
# delta was -9,579 where M40 predicted -322. Had those numbers been closer, a
# panel missing the live season would have gone into the shared cache and every
# downstream run would have used it without complaint.
#
# 37 call sites hand-roll the concatenation below. This is the one place to do
# it, and `write_panel` is the one place that refuses to truncate it.

# `fpl2_live<YY><YY>.pkl` -- the SEASON cache. The pattern is strict on
# purpose: a loose `fpl2_live*.pkl` glob also matches `fpl2_live_proj.pkl`,
# `fpl2_live_chip_out.pkl` and `fpl2_live_fixtures.pkl`, and alphabetical
# order puts `_proj` LAST. The first version of this function did exactly
# that and silently loaded the wrong frame -- 115,976 rows instead of
# 122,527 -- while still reporting the right `live_season()`, because the
# wrong file carries that season too. Four tests passed over it.
_LIVE_RE = re.compile(r"^fpl2_live\d{4}\.pkl$")


def _live_cache_path():
    """Newest `fpl2_live<YYYY>.pkl` in the cache, or None. Matched by regex,
    not hardcoded, so next season's file is picked up without editing this
    module -- and not by a glob that would catch its neighbours."""
    files = sorted(f for f in C.CACHE.glob("fpl2_live*.pkl")
                   if _LIVE_RE.match(f.name))
    return files[-1] if files else None


def live_season() -> str | None:
    """The season in progress, per the live cache. None if there is no cache."""
    p = _live_cache_path()
    if p is None:
        return None
    s = pd.read_pickle(p)["season"]
    return max(s) if len(s) else None


def load_raw_live(extended: bool = False) -> pd.DataFrame:
    """`load_raw` plus the season in progress. Use this to build a panel for
    anything that touches the current season -- which is every live decision."""
    base = load_raw(extended=extended)
    p = _live_cache_path()
    if p is None:
        return base
    return pd.concat([base, pd.read_pickle(p)], ignore_index=True, sort=False)


def write_panel(panel: pd.DataFrame, path=None, allow_incomplete: bool = False):
    """
    Write the shared panel cache, REFUSING to silently drop the live season.

    The guard is on the write rather than the build because a historical-only
    panel is a legitimate thing to construct -- reproducing an old result, or
    a negative control -- while writing one over the shared cache never is.
    Pass `allow_incomplete=True` to say you meant it.
    """
    path = C.cache("fpl2_panel_us.pkl") if path is None else path
    live = live_season()
    if live and not allow_incomplete and live not in set(panel["season"]):
        newest = max(panel["season"]) if len(panel) else "nothing"
        raise ValueError(
            f"refusing to write a panel without the live season {live!r}: its "
            f"newest season is {newest!r}. Build it from `load_raw_live()`, or "
            f"pass allow_incomplete=True if a historical-only panel is what you "
            f"actually want."
        )
    panel.to_pickle(path)
    return path
