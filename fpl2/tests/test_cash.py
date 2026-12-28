"""
O90 -- the planner must say what the bank holds AFTER the move, and whether a
move you are saving for survives it.

O85's second site. The GW17 recommendation, N.Williams -> Muharemovic, spent
GBP0.6m of a GBP1.2m bank; the user's intended Barry -> Calvert-Lewin needed
GBP0.7m and was SHORT BY GBP0.1m. Nothing on screen said so, because `spend`
is what the move costs and not what is left for the next one.

The same squad reproduced it a week later: planning GW18 with
FPL_TARGET="Calvert-Lewin", the recommended move leaves GBP0.6m, and Barry
(GBP5.7m) is GBP0.2m short of Calvert-Lewin (GBP6.5m) -- reachable only by
selling N.Jackson, a starter. The numbers in GW18 below are that squad.

Also pinned here is O85's THIRD site: "can I still afford him?" and "would he
be a third Leeds player?" are one two-move question, so `target_reach` answers
both or it has not answered either.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fpl2 import config as C  # noqa: E402

SOFT, HARD = 2, C.MAX_PER_CLUB


def _planner():
    spec = importlib.util.spec_from_file_location("plan_gw", ROOT / "plan_gw.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P = _planner()


def player(name, pos, cost, team="AAA"):
    return {"name": name, "position": pos, "cost": cost, "team": team}


def frame(*rows):
    return pd.DataFrame(list(rows))


# The GW18 squad's forwards and the Leeds holding that drives the cap case.
BARRY = player("Barry", "FWD", 5.7, "EVE")
JACKSON = player("N.Jackson", "FWD", 7.0, "AVL")
HAALAND = player("Haaland", "FWD", 15.9, "MCI")
TRAFFORD = player("Trafford", "GK", 5.2, "LEE")
DCL = pd.Series(player("Calvert-Lewin", "FWD", 6.5, "LEE"))


# --------------------------------------------------------------------------
# the money
# --------------------------------------------------------------------------

def test_a_target_already_owned_says_so():
    sq = frame(BARRY, DCL.to_dict(), HAALAND)
    assert P.target_reach(DCL, sq, 0.0, SOFT, HARD)[0] == "own"


def test_no_player_in_that_position_is_not_a_silent_ok():
    sq = frame(TRAFFORD, player("Hall", "DEF", 5.2, "NEW"))
    verdict, detail = P.target_reach(DCL, sq, 50.0, SOFT, HARD)
    assert verdict == "--"
    assert "no FWD" in detail


def test_reachable_by_the_cheapest_sale_is_a_plain_ok():
    sq = frame(BARRY, JACKSON, HAALAND)
    verdict, detail = P.target_reach(DCL, sq, 1.0, SOFT, HARD)   # 1.0+5.7=6.7
    assert verdict == "ok"
    assert "sell Barry" in detail
    assert "short" not in detail


def test_the_o85_case_reachable_but_not_by_the_player_you_meant():
    """
    THE defect. Bank GBP0.6m after the recommended move; Barry at GBP5.7m
    reaches GBP6.3m against Calvert-Lewin's GBP6.5m. "Reachable" is TRUE and
    useless on its own -- the only route sells a starter.
    """
    sq = frame(BARRY, JACKSON, HAALAND)
    verdict, detail = P.target_reach(DCL, sq, 0.6, SOFT, HARD)
    assert verdict == "ok"
    assert "sell N.Jackson" in detail
    assert "Barry" in detail and "£0.2m short" in detail


def test_out_of_reach_even_selling_the_dearest():
    sq = frame(BARRY, JACKSON)
    verdict, detail = P.target_reach(
        pd.Series(player("Haaland", "FWD", 15.9, "MCI")), sq, 0.6, SOFT, HARD)
    assert verdict == "-£8.3m"          # 15.9 - (0.6 + 7.0)
    assert "out of reach" in detail and "N.Jackson" in detail


def test_exactly_enough_money_is_enough():
    sq = frame(BARRY)
    assert P.target_reach(DCL, sq, 0.8, SOFT, HARD)[0] == "ok"   # 0.8+5.7=6.5


def test_a_penny_short_is_short():
    sq = frame(BARRY)
    assert P.target_reach(DCL, sq, 0.7, SOFT, HARD)[0] == "-£0.1m"


# --------------------------------------------------------------------------
# the club cap -- the same two-move question
# --------------------------------------------------------------------------

def test_a_third_club_player_is_flagged_and_still_legal():
    """Trafford is Leeds. Buying a Leeds defender this week and Calvert-Lewin
    next makes three -- at FPL's limit, over the user's preference (R66)."""
    sq = frame(BARRY, JACKSON, TRAFFORD,
               player("Muharemović", "DEF", 4.5, "LEE"))
    verdict, detail = P.target_reach(DCL, sq, 1.0, SOFT, HARD)
    assert verdict == "3xLEE"
    assert "over your cap of 2" in detail
    assert "ILLEGAL" not in detail


def test_a_fourth_club_player_is_illegal():
    sq = frame(BARRY, JACKSON, TRAFFORD,
               player("Muharemović", "DEF", 4.5, "LEE"),
               player("Bogle", "DEF", 4.9, "LEE"))
    verdict, detail = P.target_reach(DCL, sq, 1.0, SOFT, HARD)
    assert verdict == "4xLEE"
    assert "ILLEGAL" in detail


def test_the_player_you_sell_does_not_count_towards_the_cap():
    """Selling the Leeds forward to buy a Leeds forward is a swap, not a
    third signing. Counting the seller would invent a breach."""
    sq = frame(player("LeedsFwd", "FWD", 5.9, "LEE"), JACKSON, TRAFFORD)
    verdict, detail = P.target_reach(DCL, sq, 0.6, SOFT, HARD)
    assert verdict == "ok", detail      # Trafford + DCL = 2 LEE, not 3


def test_the_cap_is_judged_on_the_squad_you_would_then_own():
    """Same squad, same money, different seller: selling the non-Leeds
    forward leaves Trafford and adds Calvert-Lewin, which is still 2."""
    sq = frame(BARRY, TRAFFORD)
    assert P.target_reach(DCL, sq, 0.8, SOFT, HARD)[0] == "ok"


# --------------------------------------------------------------------------
# naming the target
# --------------------------------------------------------------------------

POOL = pd.DataFrame([player("Calvert-Lewin", "FWD", 6.5, "LEE"),
                     player("Barry", "FWD", 5.7, "EVE"),
                     player("Barnes", "MID", 6.7, "NEW"),
                     player("N.Williams", "DEF", 4.4, "NFO"),
                     player("Williams", "DEF", 4.1, "WOL")])


def test_an_exact_name_wins_over_a_substring():
    """"Williams" must not be refused for also appearing inside
    "N.Williams" -- an exact hit is an answer, not an ambiguity."""
    row, complaint = P.resolve_target(POOL, "Williams")
    assert complaint is None
    assert row["name"] == "Williams"


def test_a_substring_resolves_when_it_is_unique():
    row, complaint = P.resolve_target(POOL, "calvert")
    assert complaint is None and row["name"] == "Calvert-Lewin"


def test_an_unknown_name_complains_rather_than_disappearing():
    row, complaint = P.resolve_target(POOL, "Mbappe")
    assert row is None
    assert "matches no player" in complaint and "NOT checked" in complaint


def test_an_ambiguous_name_complains_and_names_the_candidates():
    row, complaint = P.resolve_target(POOL, "bar")
    assert row is None
    assert "ambiguous" in complaint
    assert "Barry" in complaint and "Barnes" in complaint


def test_matching_is_case_insensitive():
    assert P.resolve_target(POOL, "CALVERT-LEWIN")[0]["name"] == "Calvert-Lewin"


# --------------------------------------------------------------------------
# the bank after the move -- the column O85 asked for
# --------------------------------------------------------------------------
#
# These exist because breaking `bank_aft` outright left all sixteen tests
# above passing: it was built inline in `main()` and nothing reached it. A
# vacuous control on the headline of the fix (R112), so the row builder came
# out to module level.

def _row(out_cost, in_cost, bank, base=10.0, total=12.0, club_delta=0.0):
    out_row = pd.Series(player("Out", "FWD", out_cost) | {"xp": 1.0})
    in_row = pd.Series(player("In", "FWD", in_cost, "ZZZ") | {"xp": 3.0})
    return P.candidate_row(out_row, in_row, bank, base, total, club_delta,
                           "Haaland")


def test_bank_after_is_the_bank_minus_what_the_move_costs():
    r = _row(out_cost=4.4, in_cost=4.9, bank=1.1)
    assert r["spend"] == pytest.approx(0.5)
    assert r["bank_aft"] == pytest.approx(0.6)


def test_selling_dearer_than_you_buy_puts_money_back():
    r = _row(out_cost=5.4, in_cost=5.2, bank=1.1)
    assert r["spend"] == pytest.approx(-0.2)
    assert r["bank_aft"] == pytest.approx(1.3)


def test_a_free_swap_leaves_the_bank_alone():
    r = _row(out_cost=5.0, in_cost=5.0, bank=1.1)
    assert r["spend"] == pytest.approx(0.0)
    assert r["bank_aft"] == pytest.approx(1.1)


def test_bank_after_tracks_the_bank_it_was_given():
    """Not a constant, and not the bank before the move."""
    assert _row(4.4, 4.9, 1.1)["bank_aft"] != pytest.approx(1.1)
    assert _row(4.4, 4.9, 2.0)["bank_aft"] == pytest.approx(1.5)


def test_bank_after_is_never_negative_for_an_affordable_move():
    """`main` only builds rows for `in.cost <= out.cost + bank`, so the
    column it feeds cannot go below zero. Spending the lot leaves exactly 0."""
    assert _row(out_cost=4.4, in_cost=5.5, bank=1.1)["bank_aft"] == \
        pytest.approx(0.0)


def test_the_gain_is_net_of_the_concentration_price():
    r = _row(4.4, 4.9, 1.1, base=10.0, total=12.0, club_delta=0.5)
    assert r["raw_gain"] == pytest.approx(2.0)
    assert r["gain"] == pytest.approx(1.5)
    assert r["club_cost"] == pytest.approx(-0.5)
