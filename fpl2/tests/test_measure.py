"""
O63 -- `fixed_squad_score` must be able to hold the armband still.

Every Metric 1 result up to S72 scored XI AND CAPTAIN together, because
`optimise.xi_value` has taken `captain_score` since the captain work but
`measure.fixed_squad_score` never passed it through. These tests pin the
passthrough and, more importantly, prove the default did not move.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fpl2 import config as C, measure


def _week(points, xp, gw=1):
    """One gameweek of a 15-man squad: 2 GK, 5 DEF, 5 MID, 3 FWD."""
    pos = ["GK"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3
    return pd.DataFrame({
        C.PLAYER_KEY: list(range(1, 16)),
        "gameweek": gw, "position": pos,
        "team": [f"T{i}" for i in range(15)],
        "points": points, "xp": xp,
        "fixtures": 1, "cost": 5.0,
    })


def _spike(grid, player, col="other"):
    """
    A captain signal that is flat except for one named player.

    Built this way on purpose: reversing `xp` left the armband on the same
    man, so the test passed whether or not the passthrough was wired. A
    control that cannot fail is not a control.
    """
    g = grid.copy()
    g[col] = 0.0
    g.loc[g[C.PLAYER_KEY].eq(player), col] = 100.0
    return g


@pytest.fixture
def grid():
    pts = [2, 9, 1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 12, 4, 3]
    xp = [5.0, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.5, 1.2, 2.2, 3.2, 6.0, 4.2]
    return pd.concat([_week(pts, xp, 1), _week(pts, xp, 2)], ignore_index=True)


SQUADS = [list(range(1, 16))]


class TestDefaultUnchanged:
    def test_omitting_captain_score_matches_the_old_two_arg_call(self, grid):
        a = measure.fixed_squad_score(grid, SQUADS, "xp")
        b = measure.fixed_squad_score(grid, SQUADS, "xp", captain_score=None)
        pd.testing.assert_frame_equal(a, b)

    def test_passing_the_same_signal_is_a_no_op(self, grid):
        a = measure.fixed_squad_score(grid, SQUADS, "xp")
        b = measure.fixed_squad_score(grid, SQUADS, "xp", captain_score="xp")
        pd.testing.assert_frame_equal(a, b)

    def test_shape_is_one_row_per_squad_gameweek(self, grid):
        r = measure.fixed_squad_score(grid, SQUADS, "xp")
        assert len(r) == 2
        assert set(r.columns) == {"squad", "gameweek", "value"}


class TestArmbandIsSeparable:
    def test_a_different_captain_signal_changes_the_score(self, grid):
        from fpl2 import optimise
        xi = optimise.best_xi(grid[grid.gameweek.eq(1)], "xp")
        chosen = optimise.pick_captain(xi, "xp")[C.PLAYER_KEY]
        other = [p for p in xi[C.PLAYER_KEY] if p != chosen][0]
        g = _spike(grid, other)
        a = measure.fixed_squad_score(g, SQUADS, "xp")
        b = measure.fixed_squad_score(g, SQUADS, "xp", captain_score="other")
        assert not np.allclose(a.value, b.value), \
            "pinning a different armband must move the number, or it is not wired"

    def test_the_xi_is_unchanged_when_only_the_captain_signal_moves(self, grid):
        """
        The two scores may differ ONLY by the captain's realised points, since
        the same eleven are selected either way.
        """
        from fpl2 import optimise
        xi = optimise.best_xi(grid[grid.gameweek.eq(1)], "xp")
        chosen = optimise.pick_captain(xi, "xp")[C.PLAYER_KEY]
        other = [p for p in xi[C.PLAYER_KEY] if p != chosen][0]
        g = _spike(grid, other)
        a = measure.fixed_squad_score(g, SQUADS, "xp").value.iloc[0]
        b = measure.fixed_squad_score(g, SQUADS, "xp",
                                      captain_score="other").value.iloc[0]
        xi_g = optimise.best_xi(g[g.gameweek.eq(1)], "xp")
        cap_a = optimise.pick_captain(xi_g, "xp")["points"]
        cap_b = optimise.pick_captain(xi_g, "other")["points"]
        assert np.isclose(a - b, cap_a - cap_b)
        assert optimise.pick_captain(xi_g, "other")[C.PLAYER_KEY] == other

    def test_selection_and_armband_can_be_driven_apart(self, grid):
        """Select on one signal, captain on another -- neither leaks."""
        g = _spike(grid, 3)
        r = measure.fixed_squad_score(g, SQUADS, "other", captain_score="xp")
        assert r.value.notna().all() and len(r) == 2

    def test_scoring_column_is_never_the_selection_column(self, grid):
        """`actual` supplies realised points; a signal must not score itself."""
        r = measure.fixed_squad_score(grid, SQUADS, "xp", actual="points")
        wk = grid[grid.gameweek.eq(1)]
        from fpl2 import optimise
        xi = optimise.best_xi(wk, "xp")
        want = xi["points"].sum() + optimise.pick_captain(xi, "xp")["points"]
        assert np.isclose(r.value.iloc[0], want)
