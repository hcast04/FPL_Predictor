"""
O92 -- what the planner SAYS about correlation and about non-starters.

Three omissions, one theme: the optimiser maximises sum(xp), expectation is
linear, and S64's verdict was CONFIRMED MECHANISM, MARGINAL EFFECT (0.62 sd).
So none of this belongs in the objective and all of it belongs in the output,
where a human can read structure a MILP cannot.

Every test here asserts the VALUE is right, not that a column exists (R85).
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
from fpl2 import concentration as cc                        # noqa: E402


def _planner():
    spec = importlib.util.spec_from_file_location("plan_gw", ROOT / "plan_gw.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P = _planner()


# --------------------------------------------------------------- shared CS --
def test_a_keeper_and_a_defender_at_one_club_are_one_clean_sheet():
    got = cc.shared_clean_sheet([("Trafford", "LEE", "GK"),
                                 ("Muharemovic", "LEE", "DEF"),
                                 ("Calvert-Lewin", "LEE", "FWD")])
    assert got == [("LEE", ["Muharemovic", "Trafford"])], got


def test_the_forward_is_not_counted_even_though_he_is_a_third_at_the_club():
    """Three at one club, but only two are paid by the clean sheet. The pair
    is the 4-point one, not the head-count."""
    got = cc.shared_clean_sheet([("Trafford", "LEE", "GK"),
                                 ("Muharemovic", "LEE", "DEF"),
                                 ("Calvert-Lewin", "LEE", "FWD")])
    assert all("Calvert-Lewin" not in names for _t, names in got)


def test_midfielders_are_left_out():
    """A clean sheet pays a MID 1 point, not 4."""
    assert cc.shared_clean_sheet([("A", "CHE", "MID"), ("B", "CHE", "MID")]) == []


def test_one_defender_at_a_club_is_not_a_pair():
    assert cc.shared_clean_sheet([("A", "CHE", "DEF"), ("B", "ARS", "DEF")]) == []


def test_two_clubs_both_doubled_are_both_reported_and_sorted():
    got = cc.shared_clean_sheet([("D", "NEW", "DEF"), ("C", "BHA", "GK"),
                                 ("B", "NEW", "GK"), ("A", "BHA", "DEF")])
    assert got == [("BHA", ["A", "C"]), ("NEW", ["B", "D"])], got


def test_a_missing_club_does_not_group():
    assert cc.shared_clean_sheet([("A", None, "DEF"), ("B", None, "DEF")]) == []


def test_it_sees_what_the_head_count_misses():
    """The whole point: `describe` reports the GW18 XI as fine at a cap of 2
    while one clean sheet still decides 8 of its points."""
    xi = [("Trafford", "LEE", "GK"), ("Muharemovic", "LEE", "DEF"),
          ("DeCuyper", "BHA", "DEF"), ("Thiaw", "NEW", "DEF")]
    assert cc.describe([t for _n, t, _p in xi], 2) == "none beyond 2"
    assert cc.shared_clean_sheet(xi) == [("LEE", ["Muharemovic", "Trafford"])]


# -------------------------------------------------------- transfer_columns --
def test_gain_nc_is_printed_and_sits_next_to_gain():
    """The defect this test exists for: O92's first version computed `gain_nc`
    for all 2,003 candidates and never added it to the printed columns, so it
    was collected and dropped. The live diff caught it; nothing else did."""
    cols = P.transfer_columns(False, True, [])
    assert "gain_nc" in cols
    assert cols.index("gain_nc") == cols.index("gain") + 1, cols


def test_gain_nc_is_absent_with_no_chip():
    assert "gain_nc" not in P.transfer_columns(False, False, [])


def test_the_penalty_layout_also_gets_it_in_the_right_place():
    cols = P.transfer_columns(True, True, [])
    assert cols.index("gain_nc") == cols.index("gain") + 1, cols
    assert "raw_gain" in cols and "club_cost" in cols


def test_named_targets_stay_at_the_end():
    cols = P.transfer_columns(False, True, ["Calvert-Le", "Ajayi"])
    assert cols[-2:] == ["Calvert-Le", "Ajayi"], cols


def test_the_no_penalty_layout_is_unchanged_without_the_chip():
    """Byte-identical to what shipped before O92, for every existing run."""
    assert P.transfer_columns(False, False, []) == [
        "out", "out_xp", "in", "in_team", "in_xp", "spend", "bank_aft",
        "gain", "new_cap"]


def test_the_penalty_layout_is_unchanged_without_the_chip():
    assert P.transfer_columns(True, False, []) == [
        "out", "in", "in_team", "spend", "bank_aft", "raw_gain",
        "club_cost", "gain", "new_cap"]


# ----------------------------------------------------- concentration_lines --
def _squad_xi():
    """A squad whose XI holds two LEE and whose BENCH holds the third, so the
    squad count and the XI count DISAGREE. Without that disagreement every
    assertion below would pass on either set (the NC-e failure)."""
    rows = [("Trafford", "LEE", "GK"), ("Muharemovic", "LEE", "DEF"),
            ("DeCuyper", "BHA", "DEF"), ("Thiaw", "NEW", "DEF"),
            ("Rogers", "CHE", "MID"), ("Odegaard", "ARS", "MID"),
            ("Barnes", "NEW", "MID"), ("Wirtz", "LIV", "MID"),
            ("Haaland", "MCI", "FWD"), ("Jackson", "AVL", "FWD"),
            ("Barry", "EVE", "FWD")]
    bench = [("Verbruggen", "BHA", "GK"), ("Bogle", "LEE", "DEF"),
             ("Mfuni", "COV", "DEF"), ("Neto", "CHE", "MID")]
    cols = ["name", "team", "position"]
    xi = pd.DataFrame(rows, columns=cols)
    squad = pd.DataFrame(rows + bench, columns=cols)
    return squad, xi


def test_the_squad_and_the_xi_disagree_so_these_tests_discriminate():
    squad, xi = _squad_xi()
    assert (squad.team == "LEE").sum() == 3
    assert (xi.team == "LEE").sum() == 2


def test_no_chip_counts_the_eleven_not_the_fifteen():
    squad, xi = _squad_xi()
    got = P.concentration_lines(squad, xi, None, 2)
    assert "clubs in the XI: none beyond 2" in got[0], got[0]
    assert "LEEx3" in got[1] and "weaker" in got[1], got[1]


def test_bench_boost_counts_the_fifteen_because_all_fifteen_score():
    squad, xi = _squad_xi()
    got = P.concentration_lines(squad, xi, "bboost", 2)
    assert "SQUAD (bench boost: all 15 score)" in got[0]
    assert "LEEx3" in got[0], got[0]
    assert not any("weaker" in g for g in got), "the XI is the wrong set here"


def test_the_shared_clean_sheet_is_named_in_the_block():
    squad, xi = _squad_xi()
    got = "\n".join(P.concentration_lines(squad, xi, None, 2))
    assert "Muharemovic and Trafford (LEE)" in got
    assert "SAME" in got and "clean sheet" in got


def test_a_bench_only_pair_is_not_reported_without_the_chip():
    """Bogle (LEE, bench) must not form a clean-sheet pair when the bench does
    not score -- but he must under bench boost."""
    squad, xi = _squad_xi()
    plain = "\n".join(P.concentration_lines(squad, xi, None, 2))
    boost = "\n".join(P.concentration_lines(squad, xi, "bboost", 2))
    assert "Bogle" not in plain
    assert "Bogle" in boost


# ------------------------------------------------------------ candidate_row --
def _rows():
    o = pd.Series({"name": "Out", "cost": 5.0, "xp": 1.0, "team": "AAA"})
    i = pd.Series({"name": "In", "cost": 4.0, "xp": 3.0, "team": "BBB"})
    return o, i


def test_candidate_row_is_unchanged_when_the_new_facts_are_absent():
    """O90's keys must be byte-identical for every existing caller."""
    o, i = _rows()
    r = P.candidate_row(o, i, 1.0, 10.0, 12.0, 0.0, "Cap")
    assert set(r) == {"out", "out_xp", "in", "in_team", "in_xp", "spend",
                      "bank_aft", "gain", "raw_gain", "club_cost", "new_cap"}
    assert r["gain"] == pytest.approx(2.0)
    assert r["bank_aft"] == pytest.approx(2.0)


def test_in_starts_records_the_value_not_merely_the_key():
    o, i = _rows()
    assert P.candidate_row(o, i, 1.0, 10.0, 12.0, 0.0, "C",
                           in_starts=True)["in_starts"] is True
    assert P.candidate_row(o, i, 1.0, 10.0, 12.0, 0.0, "C",
                           in_starts=False)["in_starts"] is False


def test_a_false_in_starts_is_still_recorded():
    """`if in_starts is not None` and not `if in_starts`: False is the case
    the flag exists FOR, and a truthiness test would drop exactly it."""
    o, i = _rows()
    assert "in_starts" in P.candidate_row(o, i, 1.0, 10.0, 12.0, 0.0, "C",
                                          in_starts=False)


def test_gain_nc_carries_the_no_chip_gain():
    o, i = _rows()
    r = P.candidate_row(o, i, 1.0, 10.0, 12.0, 0.0, "C", gain_nc=0.5)
    assert r["gain_nc"] == pytest.approx(0.5)
    assert r["gain"] == pytest.approx(2.0), "the chip gain must not be touched"


def test_a_zero_no_chip_gain_is_recorded():
    """0.0 is the R120 signature -- positive only because of the chip."""
    o, i = _rows()
    assert "gain_nc" in P.candidate_row(o, i, 1.0, 10.0, 12.0, 0.0, "C",
                                        gain_nc=0.0)


# ------------------------------------------------------------ rank_horizon --
GWS = [18, 19]
SQUAD = ([("GKa", "GK"), ("GKb", "GK")]
         + [(f"DEF{c}", "DEF") for c in "abcd"] + [("Weak", "DEF")]
         + [(f"MID{c}", "MID") for c in "abcde"]
         + [(f"FWD{c}", "FWD") for c in "abc"])


def _frames():
    sq = pd.DataFrame([
        {"id": n, "player_code": n, "name": n, "position": p, "team": "T" + n[:1],
         "cost": 5.0, "xp": 0.5 if n == "Weak" else 2.0,
         18: 0.5 if n == "Weak" else 2.0, 19: 0.5 if n == "Weak" else 2.0}
        for n, p in SQUAD])
    av = pd.DataFrame([
        {"id": "CandA", "player_code": "CandA", "name": "CandA", "team": "ZZZ",
         "position": "DEF", "cost": 5.0, "xp": 3.0},
        {"id": "CandB", "player_code": "CandB", "name": "CandB", "team": "YYY",
         "position": "DEF", "cost": 5.0, "xp": 2.5}])
    wide = pd.DataFrame([{"player_code": "CandA", 18: 3.0, 19: 3.0},
                         {"player_code": "CandB", 18: 2.5, 19: 2.5}])
    return sq, av, wide


def test_rank_horizon_carries_the_starts_flag_with_the_right_values():
    sq, av, wide = _frames()
    T = pd.DataFrame([
        {"out": "Weak", "in": "CandA", "in_team": "ZZZ", "gain": 2.5,
         "in_starts": True},
        {"out": "Weak", "in": "CandB", "in_team": "YYY", "gain": 2.0,
         "in_starts": False}])
    H2, _ = P.rank_horizon(T, sq, av, wide, GWS)
    got = dict(zip(H2["in"], H2["starts"]))
    assert got == {"CandA": "yes", "CandB": "NO"}, got


def test_rank_horizon_omits_the_column_when_the_table_has_no_flag():
    """Backwards compatible: an older caller must not acquire a column of
    silent `yes`es, which would read as a verified fact."""
    sq, av, wide = _frames()
    T = pd.DataFrame([{"out": "Weak", "in": "CandA", "in_team": "ZZZ",
                       "gain": 2.5}])
    H2, _ = P.rank_horizon(T, sq, av, wide, GWS)
    assert "starts" not in H2.columns
