"""
S77 in the planner -- section D must ask the horizon question of EVERY legal
transfer, not only of the ten the one-week objective already liked.

`plan_gw.py` cut its transfer table to the top 10 by ONE-WEEK gain and then
re-ranked only those ten over four gameweeks, so a transfer that is poor this
week and excellent over the horizon could not appear in the horizon table at
all. Planning GW17 on 2026-12-24 the shipped run recommended
N.Williams -> Kayode (+1.43 this week) while Mendy (+3.67 over the horizon),
Ajayi (+3.49) and Barry -> Calvert-Lewin (+3.31) were invisible. Re-run after
the fix for GW18, the horizon winner ranked #13 of 1,989 on this week's gain
-- outside the old gate by three places.

The second defect pinned here is the KeyError that killed section D outright
on 2026-12-28: `gws` came from the FIXTURE list and the projection on disk
need not cover the same weeks.

The fixture below is synthetic, and deliberately so: the property under test
is "a candidate ranked below the display cut can still win the horizon", and
that needs a candidate set whose one-week and horizon orderings are known by
construction rather than read off a live API (R85).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _planner():
    spec = importlib.util.spec_from_file_location(
        "plan_gw", ROOT / "plan_gw.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P = _planner()

GWS = [18, 19, 20]
# 2 GK, 5 DEF, 5 MID, 3 FWD. Everyone flat at 2.0 a week except the DEF the
# candidates replace, who is the squad's weakest link at 0.5.
SQUAD = ([("GKa", "GK"), ("GKb", "GK")]
         + [(f"DEF{i}", "DEF") for i in "abcd"] + [("Weak", "DEF")]
         + [(f"MID{i}", "MID") for i in "abcde"]
         + [(f"FWD{i}", "FWD") for i in "abc"])
N_CAND = 25
# The late bloomer sits outside BOTH display cuts (SHOW_B=10, SHOW_HZ=20),
# so a filter built from either constant hides it and the tests below fire.
LATE = 22
LATE_NAME = "LateBloomer"


def _squad_frame():
    rows = []
    for n, (name, pos) in enumerate(SQUAD):
        xp = 0.5 if name == "Weak" else 2.0
        r = {"name": name, "id": n, "player_code": 1000 + n, "position": pos,
             "team": f"T{n}"}
        r.update({g: xp for g in GWS})
        rows.append(r)
    return pd.DataFrame(rows)


def _candidates():
    """
    Twenty-five incoming defenders.

    Candidate k is worth (3.0 - 0.1k) in EVERY week, so the one-week order and
    the horizon order agree -- except for `LateBloomer` at position LATE, who
    is poor in the first week and far the best in the other two. Its one-week
    gain puts it at rank LATE; its horizon value puts it first.
    """
    inc, wide = [], []
    for k in range(1, N_CAND + 1):
        name = LATE_NAME if k == LATE else f"Cand{k:02d}"
        code = 2000 + k
        flat = 3.0 - 0.1 * k
        week = ({GWS[0]: flat, GWS[1]: 9.0, GWS[2]: 9.0} if k == LATE
                else {g: flat for g in GWS})
        inc.append({"name": name, "id": 100 + k, "player_code": code,
                    "position": "DEF", "team": f"C{k}"})
        wide.append({"player_code": code, **week})
    return pd.DataFrame(inc), pd.DataFrame(wide).set_index("player_code")


def _table(avail, wide):
    """The one-week candidate table, ordered by this week's gain (descending)."""
    rows = []
    for _, a in avail.iterrows():
        gain = float(wide.loc[a.player_code, GWS[0]]) - 0.5
        rows.append({"out": "Weak", "in": a["name"], "in_team": a.team,
                     "gain": gain})
    return (pd.DataFrame(rows).sort_values("gain", ascending=False)
            .reset_index(drop=True))


@pytest.fixture
def bench():
    sq = _squad_frame()
    avail, inc_wide = _candidates()
    sq_wide = sq.set_index("player_code")[GWS]
    wide = pd.concat([sq_wide, inc_wide])
    return sq, avail, wide, _table(avail, inc_wide)


# --------------------------------------------------------------------------
# horizon_gameweeks -- the KeyError that killed section D
# --------------------------------------------------------------------------

def test_horizon_stops_where_the_forecast_stops():
    """Fixtures GW18-21 against a projection covering GW17-20 gives GW18-20."""
    assert P.horizon_gameweeks([18, 19, 20, 21], [17, 18, 19, 20]) == [18, 19, 20]


def test_a_matching_window_loses_nothing():
    assert P.horizon_gameweeks([17, 18, 19, 20], [17, 18, 19, 20]) == \
        [17, 18, 19, 20]


def test_no_overlap_is_an_empty_horizon_not_a_crash():
    assert P.horizon_gameweeks([24, 25], [17, 18, 19, 20]) == []


def test_numpy_week_labels_match_python_ints():
    """The fixture list arrives as numpy ints and the projection as numpy ints;
    a horizon that compared them by identity would silently return []."""
    out = P.horizon_gameweeks(np.array([18, 19, 20, 21]), [17, 18, 19, 20])
    assert out == [18, 19, 20]


def test_horizon_value_raises_on_a_week_it_was_not_given(bench):
    """The crash horizon_gameweeks exists to prevent: GW21 is not a column."""
    sq, _, _, _ = bench
    with pytest.raises(KeyError):
        P.horizon_value(sq, GWS + [21])


# --------------------------------------------------------------------------
# horizon_value -- the objective itself
# --------------------------------------------------------------------------

def test_horizon_value_is_xi_plus_captain_each_week(bench):
    sq, _, _, _ = bench
    # Best XI from this squad each week: 1 GK + the ten best outfielders, all
    # at 2.0 (the 0.5 DEF is excluded by any legal formation), captain doubled.
    assert P.horizon_value(sq, GWS) == pytest.approx(3 * (11 * 2.0 + 2.0))


def test_horizon_value_sums_over_exactly_the_weeks_given(bench):
    sq, _, _, _ = bench
    one = P.horizon_value(sq, GWS[:1])
    assert P.horizon_value(sq, GWS) == pytest.approx(3 * one)


def test_horizon_value_is_minus_inf_without_a_legal_eleven():
    gk = pd.DataFrame([{"name": f"g{i}", "id": i, "position": "GK",
                        **{g: 1.0 for g in GWS}} for i in range(15)])
    assert P.horizon_value(gk, GWS) == -np.inf


# --------------------------------------------------------------------------
# rank_horizon -- THE defect: the candidate set must be the whole table
# --------------------------------------------------------------------------

def test_every_candidate_is_scored(bench):
    sq, avail, wide, T = bench
    H2, _ = P.rank_horizon(T, sq, avail, wide, GWS)
    assert len(H2) == N_CAND == len(T)


def test_the_late_bloomer_ranks_outside_the_display_cut_this_week(bench):
    """Guards the fixture itself: if this stops holding the test below is
    vacuous, because the winner would have been inside the old gate anyway."""
    _, _, _, T = bench
    rank = int(T.index[T["in"].eq(LATE_NAME)][0]) + 1
    assert rank == LATE
    assert rank > P.SHOW_B and rank > P.SHOW_HZ


def test_a_candidate_outside_the_one_week_top_ten_wins_the_horizon(bench):
    """The regression. Pre-S77 this candidate was never scored at all."""
    sq, avail, wide, T = bench
    H2, _ = P.rank_horizon(T, sq, avail, wide, GWS)
    assert LATE_NAME in set(H2["in"]), \
        "the horizon winner was not even scored -- the candidate set is cut"
    assert H2.iloc[0]["in"] == LATE_NAME
    assert H2.iloc[0]["gw_rank"] == LATE


def test_the_horizon_winner_is_not_the_one_week_winner(bench):
    """Both orderings are present and they disagree, which is the whole point
    of printing two columns."""
    sq, avail, wide, T = bench
    H2, _ = P.rank_horizon(T, sq, avail, wide, GWS)
    by_week = H2.sort_values("gw_gain", ascending=False).iloc[0]
    assert by_week["in"] == "Cand01"
    assert H2.iloc[0]["in"] == LATE_NAME


def test_gw_rank_is_the_position_in_the_one_week_table(bench):
    sq, avail, wide, T = bench
    H2, _ = P.rank_horizon(T, sq, avail, wide, GWS)
    got = H2.set_index("in")["gw_rank"].to_dict()
    want = {r["in"]: n for n, (_, r) in enumerate(T.iterrows(), start=1)}
    assert got == want


def test_gains_are_measured_against_the_untouched_squad(bench):
    sq, avail, wide, T = bench
    H2, hz_base = P.rank_horizon(T, sq, avail, wide, GWS)
    assert hz_base == pytest.approx(P.horizon_value(sq, GWS))
    # LateBloomer displaces a 2.0 starter in two weeks at 9.0 and is benched
    # in the first, and takes the armband in those two weeks.
    assert H2.iloc[0]["hz_gain"] == pytest.approx(2 * ((9.0 - 2.0) + (9.0 - 2.0)))


@pytest.mark.parametrize("out_name,in_name", [
    ("Ghost", "Nobody"),        # neither side resolves
    ("Ghost", "Cand01"),        # the OUTGOING player is not in the squad
    ("Weak", "Nobody"),         # the INCOMING player is not in the pool
])
def test_an_unresolvable_candidate_is_skipped_not_fatal(bench, out_name, in_name):
    """Each side needs its own check. An earlier version of this test made the
    candidate unresolvable on BOTH sides, so dropping the incoming check
    changed nothing and the negative control for it passed (R112)."""
    sq, avail, wide, T = bench
    T2 = pd.concat([T, pd.DataFrame([{"out": out_name, "in": in_name,
                                      "in_team": "ZZZ", "gain": 99.0}])],
                   ignore_index=True)
    H2, _ = P.rank_horizon(T2, sq, avail, wide, GWS)
    assert len(H2) == N_CAND, "an unresolvable candidate was scored anyway"
    assert in_name not in set(H2["in"]) or in_name == "Cand01"


def test_an_empty_table_returns_an_empty_frame_and_a_real_base(bench):
    sq, avail, wide, _ = bench
    H2, hz_base = P.rank_horizon(pd.DataFrame(columns=["out", "in", "in_team",
                                                       "gain"]),
                                 sq, avail, wide, GWS)
    assert H2.empty
    assert hz_base == pytest.approx(P.horizon_value(sq, GWS))


def test_the_display_cut_is_smaller_than_the_candidate_set_it_describes():
    """SHOW_B/SHOW_HZ are presentation only; nothing may use them to filter."""
    assert P.SHOW_B == 10 and P.SHOW_HZ == 20
    src = (ROOT / "plan_gw.py").read_text()
    body = src[src.index("def rank_horizon"):src.index("\ndef main(")]
    assert "SHOW_B" not in body and "SHOW_HZ" not in body and "head(" not in body
