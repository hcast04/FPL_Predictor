"""
O89 -- the planner must price the week under the chip that will be played.

O85 found `plan_gw.py` ranking every transfer on XI + captain while
`run_live_chip.py` said `policy says: bboost`, where all fifteen score. The
best move under the chip sat EIGHTH in the printed table and the user caught
it at the deadline. The objective now comes from `optimise.chip_value`, which
`run_gw_review.py` shares, so "which chip pays the bench" is answered in one
place.

These tests pin three things: the arithmetic of each chip, that a chip can
change WHICH transfer wins and not merely by how much, and that a chip is
applied to exactly one week of a four-week horizon.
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
from fpl2 import optimise  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P = _load("plan_gw")
R = _load("run_gw_review")

COMPOSITION = [("GK", 2), ("DEF", 5), ("MID", 5), ("FWD", 3)]
NO_RESCORE = [None, "freehit", "wildcard", "manager"]


def squad(values=None, seed=0):
    """A legal 2/5/5/3 squad. `values` overrides the xp column in order."""
    rng = np.random.default_rng(seed)
    rows, n = [], 0
    for pos, k in COMPOSITION:
        for i in range(k):
            rows.append({"name": f"{pos}{i}", "id": n, "player_code": 500 + n,
                         "position": pos, "team": f"T{n}",
                         "xp": float(rng.gamma(2, 2))})
            n += 1
    df = pd.DataFrame(rows)
    if values is not None:
        df["xp"] = [float(v) for v in values]
    return df


# --------------------------------------------------------------------------
# the arithmetic of each chip
# --------------------------------------------------------------------------

def test_no_chip_is_eleven_plus_the_armband():
    sq = squad(seed=1)
    xi, cap, v = optimise.chip_value(sq, "xp", None)
    assert v == pytest.approx(float(xi.xp.sum()) + float(cap.xp))
    assert v == pytest.approx(optimise.xi_value(sq, "xp"))


def test_bench_boost_pays_all_fifteen():
    sq = squad(seed=2)
    _, cap, v = optimise.chip_value(sq, "xp", "bboost")
    assert v == pytest.approx(float(sq.xp.sum()) + float(sq.xp.max()))
    assert cap.xp == pytest.approx(float(sq.xp.max()))


def test_bench_boost_is_worth_exactly_the_bench():
    sq = squad(seed=3)
    xi, _, plain = optimise.chip_value(sq, "xp", None)
    _, _, boosted = optimise.chip_value(sq, "xp", "bboost")
    bench = sq[~sq.id.isin(xi.id)]
    assert boosted - plain == pytest.approx(float(bench.xp.sum()))


def test_triple_captain_adds_one_more_copy_of_the_armband():
    sq = squad(seed=4)
    _, cap, plain = optimise.chip_value(sq, "xp", None)
    _, _, tripled = optimise.chip_value(sq, "xp", "3xc")
    assert tripled - plain == pytest.approx(float(cap.xp))


@pytest.mark.parametrize("chip", NO_RESCORE)
def test_the_chips_that_do_not_rescore_leave_the_value_alone(chip):
    """Free hit and wildcard change which SQUADS are reachable, not how a
    squad scores. Pricing them differently would be a second defect."""
    sq = squad(seed=5)
    assert optimise.chip_value(sq, "xp", chip)[2] == \
        pytest.approx(optimise.chip_value(sq, "xp", None)[2])


def test_only_two_chips_rescore():
    assert set(optimise.CHIPS_THAT_RESCORE) == {"bboost", "3xc"}
    for chip in NO_RESCORE:
        assert chip not in optimise.CHIPS_THAT_RESCORE


def test_no_legal_eleven_is_minus_inf_under_every_chip():
    gk = pd.DataFrame([{"name": f"g{i}", "id": i, "position": "GK", "xp": 1.0}
                       for i in range(15)])
    for chip in [None, "bboost", "3xc", "freehit"]:
        xi, cap, v = optimise.chip_value(gk, "xp", chip)
        assert (xi, cap) == (None, None) and v == -np.inf


# --------------------------------------------------------------------------
# the armband under bench boost -- the claim made in chip_value's docstring
# --------------------------------------------------------------------------

def test_the_squad_maximum_is_always_in_the_best_eleven():
    """`chip_value` captains the best of the FIFTEEN under bench boost, as the
    rules allow; `simulate.py` captains the best of the ELEVEN. The docstring
    claims these never disagree on a legal squad. This is that claim, pinned:
    if the XI bounds or the squad composition ever change, it fails here
    rather than silently costing points in a bench-boost week."""
    for seed in range(2000):
        sq = squad(seed=seed)
        xi = optimise.best_xi(sq, "xp")
        assert optimise.pick_captain(xi, "xp")["name"] == \
            sq.loc[sq.xp.idxmax(), "name"], f"diverged at seed {seed}"


# --------------------------------------------------------------------------
# THE defect: a chip changes WHICH transfer wins, not only by how much
# --------------------------------------------------------------------------

def test_the_chipless_objective_cannot_tell_two_bench_players_apart():
    """
    THE defect, in miniature, and it is about the ARGMAX.

    A benched player's own xp does not enter XI + captain at all, so selling a
    DEAD bench slot and selling a merely weak one are worth exactly the same
    -- the planner is choosing between them on nothing. That is what happened
    live for GW18: N.Williams (1.59) and Truffert (0.00, suspended) both read
    +1.33 out for Hall, a tie the chipless objective had no way to break.

    Under bench boost those fifteen slots all score, the two stop being
    interchangeable, and the dead slot is worth 2.0 more to sell.
    """
    # Ten outfielders at 5.0 make the XI; the bench holds a dead slot (0.0)
    # and a weak one (2.0). The incoming player is below 5.0 on purpose, so he
    # cannot displace a starter and the XI is identical in every arm.
    vals = ([6.0, 1.0]                      # GK
            + [5.0, 5.0, 5.0, 5.0, 0.0]     # DEF4 dead
            + [5.0, 5.0, 5.0, 2.0, 1.0]     # MID3 weak, MID4 weaker
            + [5.0, 5.0, 5.0])              # FWD
    sq = squad(vals)
    incoming = {"name": "Signing", "id": 99, "player_code": 999,
                "position": "DEF", "team": "ZZZ", "xp": 4.0}

    def gain(out_name, chip):
        ns = pd.concat([sq[sq.name.ne(out_name)], pd.DataFrame([incoming])],
                       ignore_index=True)
        return (optimise.chip_value(ns, "xp", chip)[2]
                - optimise.chip_value(sq, "xp", chip)[2])

    # Both are benched, so neither sale touches XI + captain. Indistinguishable.
    assert gain("DEF4", None) == pytest.approx(0.0)
    assert gain("MID3", None) == pytest.approx(0.0)
    assert gain("DEF4", None) == pytest.approx(gain("MID3", None))

    # Under the chip they are 2.0 apart, and the dead slot is the one to sell.
    assert gain("DEF4", "bboost") == pytest.approx(4.0)
    assert gain("MID3", "bboost") == pytest.approx(2.0)
    assert gain("DEF4", "bboost") > gain("MID3", "bboost")


def test_the_armband_does_not_move_in_that_example():
    """Guards the test above: if the swap changed the captain, the gaps it
    measures would be the armband moving rather than the bench scoring."""
    vals = ([6.0, 1.0] + [5.0, 5.0, 5.0, 5.0, 0.0]
            + [5.0, 5.0, 5.0, 2.0, 1.0] + [5.0, 5.0, 5.0])
    sq = squad(vals)
    for chip in (None, "bboost"):
        assert optimise.chip_value(sq, "xp", chip)[1]["name"] == "GK0"


# --------------------------------------------------------------------------
# one source of truth
# --------------------------------------------------------------------------

def test_the_reviewer_and_the_planner_share_one_definition():
    """O87 gave `run_gw_review.py` its own copies. Two definitions of "which
    chip pays the bench" is two things to get wrong."""
    assert R.scores_all_15 is optimise.scores_all_15
    assert R.captain_copies is optimise.captain_copies
    assert R.CHIP_LABEL is optimise.CHIP_LABEL


# --------------------------------------------------------------------------
# the planner's own wiring
# --------------------------------------------------------------------------

@pytest.mark.parametrize("chip", ["bboost", "3xc", "freehit", "wildcard",
                                  "manager", None])
def test_a_known_chip_is_accepted(chip):
    assert P.check_chip(chip) == chip


@pytest.mark.parametrize("bad", ["bench_boost", "BBOOST", "tc", "benchboost"])
def test_a_misspelt_chip_stops_the_run(bad):
    """Quietly pricing a chipless week because the spelling was wrong is the
    exact failure this whole entry is about."""
    with pytest.raises(SystemExit):
        P.check_chip(bad)


def test_the_objective_label_names_what_was_actually_computed():
    assert P.objective_label(None) == "XI + captain"
    assert P.objective_label("bboost") == "all 15 + captain"
    assert P.objective_label("3xc") == "XI + captain counted THREE times"
    assert P.objective_label("freehit") == "XI + captain"


def test_the_bench_is_not_a_bench_under_bench_boost():
    assert P.bench_role("bboost") == "BOOST"
    for chip in [None, "3xc", "freehit", "wildcard"]:
        assert P.bench_role(chip) == "BENCH"


# --------------------------------------------------------------------------
# a chip is ONE week long
# --------------------------------------------------------------------------

GWS = [18, 19, 20]


def _weekly(sq):
    f = sq.copy()
    for g in GWS:
        f[g] = f["xp"]
    return f


def test_the_chip_is_applied_to_its_own_week_and_no_other():
    sq = _weekly(squad(seed=7))
    plain = optimise.chip_value(sq, "xp", None)[2]
    boost = optimise.chip_value(sq, "xp", "bboost")[2]
    got = P.horizon_value(sq, GWS, "bboost", GWS[0])
    assert got == pytest.approx(boost + 2 * plain)
    assert got != pytest.approx(3 * boost)


def test_a_chip_with_no_week_named_is_never_applied():
    sq = _weekly(squad(seed=8))
    assert P.horizon_value(sq, GWS, "bboost", None) == \
        pytest.approx(P.horizon_value(sq, GWS))


def test_a_chip_in_a_week_outside_the_horizon_changes_nothing():
    sq = _weekly(squad(seed=9))
    assert P.horizon_value(sq, GWS, "bboost", 99) == \
        pytest.approx(P.horizon_value(sq, GWS))


def test_the_default_horizon_is_what_it_always_was():
    """Regression guard on the no-chip path: adding chips must not move it."""
    sq = _weekly(squad(seed=10))
    expect = sum(optimise.chip_value(sq.assign(xp=sq[g]), "xp", None)[2]
                 for g in GWS)
    assert P.horizon_value(sq, GWS) == pytest.approx(expect)
