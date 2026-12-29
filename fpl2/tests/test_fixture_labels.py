"""
M42 -- a projected week must carry ITS OWN fixture labels, not the decide
week's.

`project.project` recomputes `is_home` and `fixtures` for the target week and
used to leave `opponents` and `kickoff_first` at the `from_gw` values that
`base.copy()` brought along. The live GW18 archive of 2026-12-29 therefore
named GW17's pairings for all 20 teams across all four projected weeks.

The MODEL never reads these columns, so nothing was mispredicted -- which is
exactly why this needs a test. A column that is wrong but unread stays wrong
until someone trusts it.

No model is fitted here. `project.project` only needs an object with
`.predict`, so the fixture-label logic is exercised in isolation and the test
runs in milliseconds.
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpl2 import project                                    # noqa: E402

SEASON = "2026-27"
TEAMS = ["AAA", "BBB", "CCC", "DDD"]
# gw2 pairs AAA-BBB and CCC-DDD; gw3 SWAPS them to AAA-CCC and BBB-DDD, so a
# frame carrying gw2's labels into gw3 is detectable on every single team.
PAIRS = {2: [("AAA", "BBB"), ("CCC", "DDD")],
         3: [("AAA", "CCC"), ("BBB", "DDD")]}


class StubModel:
    """Returns its own input with an `xp` column. The point of the test is the
    frame handed to `predict`, not what a model would do with it."""
    def predict(self, out, t_frame):
        return out.assign(xp=1.0)


def _tf(strength_gws=(2,), with_kickoff: bool = True) -> pd.DataFrame:
    """
    `tf` ALWAYS carries the TEAM_LAG columns. Live they arrive as NaN, because
    `run_live_project` concatenates fixture rows that have no strength onto a
    played-week frame that does -- not as missing columns, which is what a
    first version of this fixture wrongly simulated and `_strength_as_of`
    rejected outright. `strength_gws` says which weeks carry real values, so a
    week absent from it is an UNPLAYED week.
    """
    rows = []
    for gw, pairs in PAIRS.items():
        for i, (h, a) in enumerate(pairs):
            for t_, o_, home in ((h, a, 1.0), (a, h, 0.0)):
                r = {"season": SEASON, "gameweek": gw, "team": t_,
                     "opponent": o_, "is_home": home,
                     "fixture_id": f"{gw}-{i}", "t": gw}
                for c in project.TEAM_LAG:
                    r[c] = 1.0 if gw in strength_gws else np.nan
                if with_kickoff:
                    r["kickoff"] = pd.Timestamp(f"2026-12-{10+gw:02d}T15:00:00Z")
                rows.append(r)
    return pd.DataFrame(rows)


def _feats() -> pd.DataFrame:
    rows = []
    for gw in (1, 2):
        for i, t_ in enumerate(TEAMS):
            src = PAIRS[2] if gw == 2 else PAIRS[2]
            opp = next(b if a == t_ else a for a, b in src if t_ in (a, b))
            rows.append({
                "season": SEASON, "gameweek": gw, "player_code": 1000 + i,
                "player_name": f"P{i}", "position": "MID", "team": t_,
                "t": gw, "gw": float(gw),
                "opponents": (opp,),
                "kickoff_first": pd.Timestamp("2026-12-12T15:00:00Z"),
                "fixtures": 1.0, "n_fixtures": 1.0, "is_home": 1.0,
                "team_scored_r5": 1.0, "team_conceded_r5": 1.0,
                "opp_scored_r5": 1.0, "opp_conceded_r5": 1.0,
                "att_vs_opp_def": 0.0, "def_vs_opp_att": 0.0})
    return pd.DataFrame(rows)


def _run(from_gw, to_gw, strength_gws=(2,), with_kickoff=True):
    return project.project(StubModel(), _feats(),
                           _tf(strength_gws, with_kickoff),
                           SEASON, from_gw, to_gw)


def _opp_of(out):
    return {r.team: (r.opponents[0] if isinstance(r.opponents, tuple)
                     and len(r.opponents) else None)
            for _, r in out.iterrows()}


REAL_GW3 = {"AAA": "CCC", "CCC": "AAA", "BBB": "DDD", "DDD": "BBB"}
STALE_GW2 = {"AAA": "BBB", "BBB": "AAA", "CCC": "DDD", "DDD": "CCC"}


def test_the_fixture_swap_makes_this_test_discriminating():
    """If gw2 and gw3 shared a pairing the assertions below could pass on a
    stale frame. Every team must differ, or the rest of this file is vacuous."""
    assert all(REAL_GW3[t] != STALE_GW2[t] for t in TEAMS)


def test_projected_week_names_its_own_opponents():
    got = _opp_of(_run(2, 3))
    assert got == REAL_GW3, f"projected week carries the wrong opponents: {got}"


def test_projected_week_does_not_name_the_decide_weeks_opponents():
    got = _opp_of(_run(2, 3))
    assert got != STALE_GW2, "gw3 was labelled with gw2's fixtures"


def test_decide_week_itself_is_relabelled_on_the_live_path():
    """to_gw == from_gw with no strength on the target rows -- the LIVE shape,
    where `run_live_project` appends fixture rows carrying no `att_r5`. The
    shortcut must not return a frame still holding the previous week's
    labels."""
    out = _run(2, 2, strength_gws=())
    assert _opp_of(out) == STALE_GW2, (
        "for to_gw == from_gw the correct labels ARE gw2's; got "
        f"{_opp_of(out)}")


def test_opponents_is_still_a_tuple():
    """`simple.py` and `style.py` both index `o[0]` and silently yield None on
    a bare string."""
    out = _run(2, 3)
    assert out["opponents"].map(lambda o: isinstance(o, tuple)).all()
    assert out["opponents"].map(len).eq(1).all()


def test_kickoff_first_follows_the_target_week():
    out = _run(2, 3, with_kickoff=True)
    assert (out["kickoff_first"] == pd.Timestamp("2026-12-13T15:00:00Z")).all(), \
        f"kickoff_first not moved to the target week: {out['kickoff_first'].unique()}"


def test_kickoff_first_untouched_when_the_target_has_none():
    """A backtest's `tf` carries no `kickoff` column. The frame must come back
    exactly as before rather than filled with NaT."""
    out = _run(2, 3, with_kickoff=False)
    assert out["kickoff_first"].notna().all()
    assert (out["kickoff_first"] == pd.Timestamp("2026-12-12T15:00:00Z")).all()


def test_kickoff_first_untouched_when_the_target_weeks_kickoffs_are_all_nan():
    """The shape the live run actually produces. `run_live_project` builds
    `tf_ext` by concatenating PLAYED rows, which have no `kickoff`, onto
    FUTURE rows, which do -- so the column exists and the played half is all
    NaN. Projecting such a week must leave `kickoff_first` alone rather than
    blanking it, which a bare `"kickoff" in tgt_tf.columns` check would not
    catch."""
    tf = _tf(strength_gws=(2,), with_kickoff=True)
    tf.loc[tf["gameweek"].eq(3), "kickoff"] = pd.NaT
    out = project.project(StubModel(), _feats(), tf, SEASON, 2, 3)
    assert out["kickoff_first"].notna().all(), "blanked on an all-NaN target"
    assert (out["kickoff_first"] == pd.Timestamp("2026-12-12T15:00:00Z")).all()


def test_is_home_and_fixtures_were_already_right_and_stay_right():
    """Guard: the fix sits beside these two lines and must not disturb them."""
    out = _run(2, 3)
    home = dict(zip(out.team, out.is_home))
    assert home["AAA"] == 1.0 and home["CCC"] == 0.0
    assert out["fixtures"].eq(1.0).all()
