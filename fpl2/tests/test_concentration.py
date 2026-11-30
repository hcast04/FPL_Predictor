"""Club concentration priced rather than forbidden."""
from __future__ import annotations
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpl2 import concentration as cc      # noqa: E402


@pytest.mark.parametrize("teams,cap,want", [
    (["A", "B", "C"], 2, 0),
    (["A", "A"], 2, 0),
    (["A", "A", "A"], 2, 1),
    (["A", "A", "A", "A"], 2, 2),
    (["A", "A", "A", "B", "B", "B"], 2, 2),      # two clubs, one over each
    (["A", "A", "A"], 3, 0),                      # the FPL limit itself
    ([], 2, 0),
    ([None, "A", "A"], 2, 0),                     # unknown clubs ignored
])
def test_excess(teams, cap, want):
    assert cc.excess(teams, cap) == want


def test_zero_weight_is_exactly_off():
    """
    NEGATIVE CONTROL for the whole feature. The default must be a no-op, or
    every prior result silently changes meaning.
    """
    for teams in (["A"] * 5, ["A", "B", "C"], []):
        assert cc.penalty(teams, cap=2, weight=0.0) == 0.0
        assert cc.penalty(teams, cap=0, weight=0.0) == 0.0   # even an absurd cap


def test_penalty_scales_with_both_weight_and_excess():
    teams = ["A", "A", "A", "A"]        # two beyond a cap of 2
    assert cc.penalty(teams, 2, 1.0) == 2.0
    assert cc.penalty(teams, 2, 1.5) == 3.0
    assert cc.penalty(teams, 3, 1.5) == 1.5
    assert cc.penalty(teams, 4, 1.5) == 0.0


def test_a_large_weight_behaves_like_a_hard_cap():
    """A third player would need to be worth 99 more, which nothing is."""
    assert cc.penalty(["A", "A", "A"], 2, 99.0) == 99.0


def test_describe_names_the_offending_clubs():
    got = cc.describe(["BOU", "BOU", "BOU", "LEE", "LEE", "LEE", "ARS"], 2)
    assert "BOUx3" in got and "LEEx3" in got and "2 beyond" in got
    assert cc.describe(["A", "B"], 2) == "none beyond 2"


def test_a_negative_cap_is_rejected():
    with pytest.raises(ValueError):
        cc.excess(["A"], cap=-1)
