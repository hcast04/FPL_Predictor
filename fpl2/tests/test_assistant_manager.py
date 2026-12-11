"""
M40 -- "AM" is Assistant Manager, not attacking midfielder.

FPL introduced the Assistant Manager chip in 2024-25 (GW23 onward). A manager
occupies a SEPARATE chip slot for three gameweeks: never one of the fifteen,
never in the XI. The raw export labels them position "AM", and `_POS_MAP`
mapped that to "MID".

The result was 20 managers in the midfield pool at 0.5-1.5m scoring up to 9.1
points a game without ever playing a minute -- the most cost-efficient asset a
squad optimiser can see, so `neutral_squads` bought them in nearly every
2024-25 squad. The model correctly forecast ~0 for someone with no minutes,
so `best_xi` fielded the legal minimum of two midfielders and five defenders,
and a RANDOM XI beat it by collecting points no footballer earned.

These tests fail against the unfixed `_POS_MAP`.
"""
from __future__ import annotations

import pandas as pd
import pytest

from fpl2 import config as C, data


@pytest.fixture(scope="module")
def raw():
    return data.load_raw(extended=True)


class TestManagersAreNotPlayers:
    # NOTE: asserting '"AM" not in positions' would pass BOTH before and after
    # the fix -- unmapped it is dropped, mapped it became "MID" -- so it is not
    # a test of anything and is deliberately absent.

    def test_the_map_does_not_turn_am_into_a_midfielder(self):
        assert data._POS_MAP.get("AM") != "MID", \
            "AM is Assistant Manager, not attacking midfielder"

    def test_the_twenty_managers_are_gone(self, raw):
        code = pd.to_numeric(raw.get("player_code"), errors="coerce")
        assert code.ge(100_000_000).sum() == 0, \
            "manager pseudo-players (code >= 1e8) must not reach the panel"

    def test_nobody_scores_without_playing(self, raw):
        """
        The invariant the bug violated: FPL awards no points to a player with
        zero minutes. True for 253,692 real rows and false for all 242 scoring
        manager rows, so it catches this defect without naming it.
        """
        scored_without_playing = (raw["total_points"].gt(0) & raw["minutes"].eq(0)).sum()
        assert scored_without_playing == 0

    def test_no_sub_four_million_outfielders(self, raw):
        """FPL's floor is 3.8m. Managers came in at 0.5-1.5m."""
        price = pd.to_numeric(raw["price_at_collection"], errors="coerce")
        assert price.dropna().ge(3.0).all()


class TestRealPlayersSurvive:
    """The fix must drop 322 rows and nothing else."""

    def test_every_real_position_is_still_present(self, raw):
        assert set(raw["position"].unique()) == {"GK", "DEF", "MID", "FWD"}

    def test_2024_25_still_has_a_full_midfield(self, raw):
        mid = raw[raw["season"].eq("2024-25") & raw["position"].eq("MID")]
        assert mid[C.PLAYER_KEY].nunique() > 200
        assert mid["minutes"].gt(0).sum() > 5_000
