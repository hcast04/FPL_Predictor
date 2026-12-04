"""
M39 -- a rolling window must be honest about how much of it exists.

`rolling(w, min_periods=1).mean()` averages whatever survives in the window.
The quiet failure is not the thin average itself; it is that the value MOVES
while no new observation arrives, because the surviving subset is re-weighted
as old rows slide off the back.

These tests are written around that symptom, so they fail against the unfixed
code for the right reason rather than because a name is missing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fpl2 import features as F


def _outage_series(n_real: int = 5, n_missing: int = 11) -> pd.Series:
    """
    `n_real` observations, then an outage: the live 2026-27 Understat shape.

    Long enough that a 10-wide window ends up SHEDDING real values from its
    front while nothing arrives at its back, which is when the drift appears.
    Index 10 is the last window holding all five; 11..14 hold 4, 3, 2, 1.
    """
    vals = [0.10, 0.20, 0.30, 0.40, 0.50][:n_real]
    return pd.Series(vals + [np.nan] * n_missing, dtype=float)


class TestDefaultIsOff:
    """The default must leave every existing feature bit-for-bit unchanged."""

    def test_min_coverage_defaults_to_zero(self):
        assert F.MIN_COVERAGE == 0.0

    @pytest.mark.parametrize("window", [1, 3, 5, 10])
    def test_min_periods_collapses_to_one(self, window):
        assert F._min_periods(window) == 1

    @pytest.mark.parametrize("window", [3, 5, 10])
    def test_roll_matches_the_old_expression(self, window):
        s = _outage_series()
        got = F._lagged_roll(s, window)
        want = s.shift(1).rolling(window, min_periods=1).mean()
        pd.testing.assert_series_equal(got, want)

    def test_sd_keeps_its_floor_of_two(self):
        assert F._min_periods(10, 2) == 2


class TestCoverageScaling:
    @pytest.mark.parametrize("cov,window,want", [
        (0.34, 3, 2), (0.34, 5, 2), (0.34, 10, 4),
        (0.5, 3, 2), (0.5, 10, 5),
        (1.0, 3, 3), (1.0, 10, 10),
    ])
    def test_min_periods_scales_with_coverage(self, monkeypatch, cov, window, want):
        monkeypatch.setattr(F, "MIN_COVERAGE", cov)
        assert F._min_periods(window) == want

    def test_never_below_the_floor(self, monkeypatch):
        monkeypatch.setattr(F, "MIN_COVERAGE", 0.0)
        assert F._min_periods(10, 2) == 2
        monkeypatch.setattr(F, "MIN_COVERAGE", 1.0)
        assert F._min_periods(10, 2) == 10


class TestDriftOnNoNewData:
    """
    THE DEFECT. Rows 6..10 of `_outage_series` are all NaN, so the r10 windows
    ending at those rows differ only in how many REAL values remain. Any
    change across them is movement with no information behind it.
    """

    def test_unfixed_behaviour_drifts(self):
        """Characterises the bug: min_periods=1 moves on an empty tail."""
        s = _outage_series()
        r = s.shift(1).rolling(10, min_periods=1).mean()
        tail = r.iloc[10:15]
        assert tail.notna().all()
        assert tail.nunique() == 5, "expected the unfixed window to drift"
        # monotone climb from 0.30 to 0.50 -- the Barnes shape, on no new data
        assert list(tail) == pytest.approx([0.30, 0.35, 0.40, 0.45, 0.50])

    def test_coverage_floor_removes_the_drift(self, monkeypatch):
        """
        With half the window required, every thinned window is NaN.

        Index 10 SURVIVES and must: it holds 5 real values of 10, which is
        exactly the floor, and it is the last honest reading. The drift is
        indices 11..14, and those are what have to go.
        """
        monkeypatch.setattr(F, "MIN_COVERAGE", 0.5)
        s = _outage_series()
        r = F._lagged_roll(s, 10)
        assert np.isclose(r.iloc[10], 0.30)
        tail = r.iloc[11:15]
        assert tail.isna().all(), f"expected NaN once the window thins, got {list(tail)}"

    def test_full_coverage_requires_a_complete_window(self, monkeypatch):
        monkeypatch.setattr(F, "MIN_COVERAGE", 1.0)
        s = pd.Series([1.0] * 12)
        r = F._lagged_roll(s, 10)
        assert r.iloc[:10].isna().all()
        assert np.isclose(r.iloc[10], 1.0)

    def test_a_present_window_is_untouched_by_the_floor(self, monkeypatch):
        """The floor must not disturb features that are fully observed."""
        s = pd.Series(np.arange(1, 16), dtype=float)
        monkeypatch.setattr(F, "MIN_COVERAGE", 0.0)
        off = F._lagged_roll(s, 5)
        monkeypatch.setattr(F, "MIN_COVERAGE", 0.5)
        on = F._lagged_roll(s, 5)
        pd.testing.assert_series_equal(off.iloc[5:], on.iloc[5:])

    def test_ordinary_sparseness_still_survives(self, monkeypatch):
        """A player who missed ONE game keeps his form feature."""
        monkeypatch.setattr(F, "MIN_COVERAGE", 0.34)
        s = pd.Series([0.3, 0.4, np.nan, 0.5, 0.6])
        r = F._lagged_roll(s, 3)
        assert r.notna().iloc[-1]


class TestRecencyBound:
    """
    MAX_STALENESS is the part that actually removes the drift. Coverage
    bounds how thin a window may be; only age can express "nothing new
    arrived, so this number must not move".
    """

    def test_default_is_off(self):
        assert F.MAX_STALENESS == 0

    def test_staleness_counts_rows_since_the_last_observation(self):
        sh = pd.Series([1.0, np.nan, np.nan, 2.0, np.nan])
        age = F._staleness(sh)
        assert list(age[:4]) == [1.0, 2.0, 3.0, 1.0]
        assert age.iloc[4] == 2.0

    def test_no_prior_observation_is_infinitely_stale(self):
        sh = pd.Series([np.nan, np.nan, 1.0])
        age = F._staleness(sh)
        assert np.isinf(age.iloc[0]) and np.isinf(age.iloc[1])

    def test_drift_is_removed(self, monkeypatch):
        """The whole point: indices 11..14 moved on no new data; now NaN."""
        monkeypatch.setattr(F, "MAX_STALENESS", 3)
        s = _outage_series()
        r = F._lagged_roll(s, 10)
        # the last real value sits at index 4, so the shifted series is
        # observed through index 5: ages 1..3 are rows 5, 6 and 7.
        assert r.iloc[5:8].notna().all(), "recent-enough rows must survive"
        assert r.iloc[8:].isna().all(), f"drift not removed: {list(r.iloc[8:])}"

    def test_a_fully_observed_series_is_untouched(self, monkeypatch):
        s = pd.Series(np.arange(1, 16), dtype=float)
        monkeypatch.setattr(F, "MAX_STALENESS", 0)
        off = F._lagged_roll(s, 5)
        monkeypatch.setattr(F, "MAX_STALENESS", 3)
        on = F._lagged_roll(s, 5)
        pd.testing.assert_series_equal(off, on)

    def test_one_missed_game_survives(self, monkeypatch):
        """A rotated player keeps his form feature; an absent one does not."""
        monkeypatch.setattr(F, "MAX_STALENESS", 3)
        s = pd.Series([0.3, 0.4, 0.5, np.nan, 0.6, 0.7])
        assert F._lagged_roll(s, 3).iloc[4:].notna().all()

    def test_a_long_absence_is_masked(self, monkeypatch):
        monkeypatch.setattr(F, "MAX_STALENESS", 3)
        s = pd.Series([0.3, 0.4] + [np.nan] * 6)
        r = F._lagged_roll(s, 5)
        assert r.iloc[2:5].notna().all()
        assert r.iloc[5:].isna().all()

    def test_sd_is_masked_too(self, monkeypatch):
        monkeypatch.setattr(F, "MAX_STALENESS", 3)
        s = pd.Series([1.0, 3.0, 2.0] + [np.nan] * 6)
        r = F._lagged_roll_sd(s, 5)
        assert r.iloc[3:6].notna().all()
        assert r.iloc[6:].isna().all()
