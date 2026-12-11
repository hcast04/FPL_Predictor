"""
S75's formation helpers: pinning a shape must change ONLY the shape.

The whole result rests on `fill` selecting the same way `best_xi` does within
each position, so that the only difference between a pinned arm and a free
one is which formation is used. If `fill` picked differently, the "formation
cost" would be a selection difference wearing a formation's name.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fpl2 import config as C, optimise
from run_formation import fill, value


def _squad():
    """15 players: 2 GK, 5 DEF, 5 MID, 3 FWD, with distinct scores."""
    pos = ["GK"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3
    return pd.DataFrame({
        C.PLAYER_KEY: list(range(1, 16)),
        "position": pos,
        "xp": [9.0, 1.0,                      # GK
               8.0, 7.0, 6.0, 5.0, 4.0,       # DEF
               3.5, 3.0, 2.5, 2.0, 1.5,       # MID
               9.5, 8.5, 1.2],                # FWD
        "points": [2, 11, 1, 2, 3, 9, 5, 6, 7, 1, 2, 4, 3, 2, 12],
        # REVERSED WITHIN EACH POSITION, not merely descending overall: a
        # column that falls monotonically by row picks the same players as
        # `xp` does, and the first version of this fixture did exactly that,
        # so the test passed whatever `fill` was handed.
        "other": [1.0, 9.0,                   # GK
                  4.0, 5.0, 6.0, 7.0, 8.0,    # DEF
                  1.5, 2.0, 2.5, 3.0, 3.5,    # MID
                  1.2, 8.5, 9.5],             # FWD
    })


class TestFill:
    @pytest.mark.parametrize("d,m,f", optimise.legal_formations())
    def test_counts_match_the_requested_shape(self, d, m, f):
        xi = fill(_squad(), "xp", d, m, f)
        assert xi is not None
        got = xi.position.value_counts().to_dict()
        assert got == {"GK": 1, "DEF": d, "MID": m, "FWD": f}
        assert len(xi) == C.XI_SIZE

    def test_picks_the_highest_scorers_in_each_position(self):
        xi = fill(_squad(), "xp", 3, 4, 3)
        assert sorted(xi[xi.position.eq("DEF")][C.PLAYER_KEY]) == [3, 4, 5]
        assert sorted(xi[xi.position.eq("MID")][C.PLAYER_KEY]) == [8, 9, 10, 11]
        assert sorted(xi[xi.position.eq("FWD")][C.PLAYER_KEY]) == [13, 14, 15]
        assert xi[xi.position.eq("GK")][C.PLAYER_KEY].iloc[0] == 1

    def test_a_different_score_picks_different_players(self):
        a = fill(_squad(), "xp", 3, 4, 3)
        b = fill(_squad(), "other", 3, 4, 3)
        assert set(a[C.PLAYER_KEY]) != set(b[C.PLAYER_KEY])

    def test_none_when_the_squad_is_short(self):
        s = _squad()
        assert fill(s[s.position.ne("FWD")], "xp", 3, 4, 3) is None
        assert fill(s[s[C.PLAYER_KEY].gt(2)], "xp", 3, 4, 3) is None, "no GK"

    def test_does_not_mutate_the_input(self):
        s = _squad(); before = s.copy()
        fill(s, "xp", 3, 4, 3)
        pd.testing.assert_frame_equal(s, before)


class TestAgreesWithBestXi:
    """
    The pinned arm must select exactly as the free one does, given the shape.

    This is the test the result depends on: hand `fill` the formation that
    `best_xi` chose for itself, and the two must return the SAME eleven.
    """
    def test_same_eleven_given_best_xi_s_own_formation(self):
        s = _squad()
        free = optimise.best_xi(s, "xp")
        c = free.position.value_counts()
        pinned = fill(s, "xp", c.get("DEF", 0), c.get("MID", 0), c.get("FWD", 0))
        assert set(free[C.PLAYER_KEY]) == set(pinned[C.PLAYER_KEY])

    def test_best_xi_is_never_beaten_by_a_pinned_shape_on_its_own_score(self):
        s = _squad()
        free = float(optimise.best_xi(s, "xp")["xp"].sum())
        for d, m, f in optimise.legal_formations():
            xi = fill(s, "xp", d, m, f)
            if xi is not None:
                assert float(xi["xp"].sum()) <= free + 1e-9


class TestValue:
    def test_captain_counts_twice(self):
        xi = fill(_squad(), "xp", 3, 4, 3)
        cap = optimise.pick_captain(xi, "xp")
        assert np.isclose(value(xi), xi.points.sum() + cap.points)

    def test_captain_signal_is_separate_from_the_fill_signal(self):
        xi = fill(_squad(), "xp", 3, 4, 3)
        a = value(xi, cap_score="xp")
        b = value(xi, cap_score="other")
        assert not np.isclose(a, b), "armband must follow cap_score, not the fill"

    def test_none_is_nan_not_an_exception(self):
        assert np.isnan(value(None))
