"""
R111 in the reviewer -- `run_gw_review.py` must score a week under the chip
that was actually played.

The bug these tests pin was found by reading the output of a real review, not
by a failing test. On 2026-12-22, reviewing GW16 2026-27, the script reported

    perfect hindsight from these 15: 91 (3-4-3)

for a bench-boosted week that scored 97. A hindsight CEILING below the
REALISED score is incoherent on its face: the ceiling ranged over the best XI
while bench boost had all 15 scoring. The true ceiling was 102.

The fixture below is that squad, by position and actual points, so the
assertions are about the week that exposed the defect rather than a shape
invented to make them pass (R85).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _review():
    spec = importlib.util.spec_from_file_location(
        "run_gw_review", ROOT / "run_gw_review.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _review()

# GW16 2026-27. 2 GK, 5 DEF, 5 MID, 3 FWD; totals 84 with a best of 18.
GW16 = [
    ("Verbruggen", "GK", 8), ("Trafford", "GK", 6),
    ("De Cuyper", "DEF", 14), ("Mfuni", "DEF", 4), ("Thiaw", "DEF", 2),
    ("Truffert", "DEF", 2), ("N.Williams", "DEF", 1),
    ("Barnes", "MID", 18), ("Wirtz", "MID", 6), ("Rogers", "MID", 2),
    ("Odegaard", "MID", 2), ("Neto", "MID", 2),
    ("Haaland", "FWD", 13), ("N.Jackson", "FWD", 2), ("Barry", "FWD", 2),
]
REALISED_BBOOST = 97      # what the entry actually scored, captain included


@pytest.fixture()
def squad():
    return pd.DataFrame([{"name": n, "pos": p, "actual": a}
                         for n, p, a in GW16])


# --- the predicates --------------------------------------------------------

def test_only_bench_boost_pays_the_bench():
    assert R.scores_all_15("bboost") is True
    for chip in (None, "3xc", "freehit", "wildcard", "manager"):
        assert R.scores_all_15(chip) is False, chip


def test_only_triple_captain_doubles_the_armband():
    assert R.captain_copies("3xc") == 2
    for chip in (None, "bboost", "freehit", "wildcard", "manager"):
        assert R.captain_copies(chip) == 1, chip


# --- the ceiling -----------------------------------------------------------

def test_bench_boost_ceiling_counts_every_slot(squad):
    pts, shape = R.hindsight_ceiling(squad, "bboost")
    assert pts == 84 + 18 == 102
    assert shape is None, "a boosted week has no formation to get right"


def test_bench_boost_ceiling_is_not_below_the_realised_score(squad):
    """The symptom that exposed the bug: 91 reported for a 97-point week."""
    pts, _ = R.hindsight_ceiling(squad, "bboost")
    assert pts >= REALISED_BBOOST, (
        f"ceiling {pts} below realised {REALISED_BBOOST} -- a ceiling that "
        f"the week itself beat is not a ceiling")


def test_no_chip_ceiling_is_the_best_eleven(squad):
    pts, shape = R.hindsight_ceiling(squad, None)
    assert pts == 91
    assert shape == "3-4-3"


def test_the_chip_is_what_separates_91_from_102(squad):
    """Same 15 players, same actuals; only the chip differs."""
    xi_only, _ = R.hindsight_ceiling(squad, None)
    boosted, _ = R.hindsight_ceiling(squad, "bboost")
    assert boosted - xi_only == 11
    assert xi_only < REALISED_BBOOST < boosted


def test_triple_captain_adds_one_more_copy_of_the_best_player(squad):
    plain, _ = R.hindsight_ceiling(squad, None)
    triple, shape = R.hindsight_ceiling(squad, "3xc")
    assert triple - plain == 18       # Barnes again, not any other player
    assert shape is not None, "triple captain still picks a formation"


@pytest.mark.parametrize("chip", ["freehit", "wildcard", "manager"])
def test_chips_that_do_not_change_scoring_score_like_no_chip(squad, chip):
    assert R.hindsight_ceiling(squad, chip) == R.hindsight_ceiling(squad, None)


def test_ceiling_is_none_when_no_legal_eleven_exists():
    """Eleven goalkeepers cannot be a formation, and must not be scored."""
    sq = pd.DataFrame([{"name": f"gk{i}", "pos": "GK", "actual": 5}
                       for i in range(15)])
    assert R.hindsight_ceiling(sq, None) is None


def test_bench_boost_ceiling_survives_a_squad_with_no_legal_eleven():
    """Bench boost does not pick an XI, so the formation search cannot gate it."""
    sq = pd.DataFrame([{"name": f"gk{i}", "pos": "GK", "actual": 5}
                       for i in range(15)])
    pts, shape = R.hindsight_ceiling(sq, "bboost")
    assert pts == 75 + 5 and shape is None


# --- the labels ------------------------------------------------------------

def test_every_chip_the_api_can_report_has_a_label():
    for chip in ("bboost", "3xc", "freehit", "wildcard", "manager"):
        assert chip in R.CHIP_LABEL and R.CHIP_LABEL[chip]


def test_the_bench_boost_label_says_all_fifteen_score():
    assert "15" in R.CHIP_LABEL["bboost"]
