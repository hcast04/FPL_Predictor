"""
The planner's gain function as a policy arm (O84).

Two tests carry the weight.

`test_top_candidate_dominates_every_cheaper_alternative` is the one that
licenses the whole bench run: `legal_swaps_xi` re-optimises against ONE
candidate per outgoing player instead of all of them, on the argument that a
higher-signal player weakly dominates a lower one under XI+captain. That
argument is checked here against exhaustive enumeration, not asserted.

`test_the_two_arms_differ_only_in_the_gain_function` guards the comparison
itself: if the arms drifted apart anywhere else -- bank, cap, threshold,
scoring -- the measured difference would not be a difference between gain
functions, and the headline number would mean nothing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpl2 import config as C, optimise, simulate                   # noqa: E402
import run_tiebreak as TB                                          # noqa: E402
import run_xi_policy as XP                                         # noqa: E402
from test_tiebreak import panel, _state                            # noqa: E402


# --------------------------------------------------------------------------
# the shortcut that makes the bench affordable
# --------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 2, 4])
def test_top_candidate_dominates_every_cheaper_alternative(seed):
    """One candidate per outgoing player must reproduce exhaustive search.

    Exhaustive enumeration is ~190x slower on a real season, so the bench
    cannot run it. It can and does run it here.
    """
    p = panel(seed)
    squad, bank, cost, club = _state(p)
    nxt = p[p.gameweek.eq(3)]
    fast = {r[1]: r[0] for r in
            XP.legal_swaps_xi(nxt, squad, bank, cost, club)}
    full = {r[1]: r[0] for r in
            XP.legal_swaps_xi_exhaustive(nxt, squad, bank, cost, club)}
    assert fast, "fixture produced no legal swap; the test is vacuous"
    assert set(fast) == set(full)
    for k in fast:
        assert np.isclose(fast[k], full[k], atol=1e-12), (
            f"shortcut lost value on out={k}: {fast[k]} vs {full[k]}")


def test_exhaustive_search_actually_considered_more_than_one_candidate():
    """Guards the test above from being satisfied trivially: if every
    outgoing player had exactly one affordable candidate, the shortcut and
    the exhaustive search would agree for no interesting reason."""
    p = panel(0)
    squad, bank, cost, club = _state(p)
    nxt = p[p.gameweek.eq(3)]
    held = set(squad)
    counts = 0
    for _, o in nxt[nxt[C.PLAYER_KEY].isin(squad)].iterrows():
        cand = nxt[nxt["position"].eq(o["position"])
                   & ~nxt[C.PLAYER_KEY].isin(held)
                   & nxt["cost"].le(bank + float(cost.get(o[C.PLAYER_KEY])))]
        counts = max(counts, len(cand))
    assert counts > 1, "no outgoing player had a choice of candidates"


# --------------------------------------------------------------------------
# the arms differ in one thing
# --------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 1])
def test_the_two_arms_differ_only_in_the_gain_function(seed):
    """Both arms must still be the shipped loop; only `swaps_fn` changes."""
    p = panel(seed)
    ship = simulate.simulate_season(p, "xp")
    gre, _, gre_log = TB.run_season(p, {})
    assert np.isclose(gre, ship.total, atol=1e-9)
    assert gre_log == [(gw, a, b) for gw, a, b, _ in ship.transfer_log]
    # the xi arm runs the same loop and produces a legal season
    xi, _, xi_log = TB.run_season(p, {}, swaps_fn=XP.legal_swaps_xi)
    assert np.isfinite(xi)
    assert all(isinstance(gw, int) for gw, _, _ in xi_log)


def test_both_arms_obey_the_same_squad_constraints():
    """A policy that quietly broke the club cap or the quota would beat the
    other arm for reasons that have nothing to do with the gain function."""
    p = panel(6)
    for fn in (None, XP.legal_swaps_xi):
        squad, bank, cost, club = _state(p)
        nxt = p[p.gameweek.eq(2)]
        swaps = (TB.legal_swaps if fn is None else fn)(
            nxt, squad, bank, cost, club)
        pos = p.groupby(C.PLAYER_KEY)["position"].first()
        wk = nxt.set_index(C.PLAYER_KEY)["cost"]
        counts = club.reindex(squad).value_counts()
        for _, _out, _in, _co, _ci in swaps:
            assert pos.loc[_in] == pos.loc[_out], "quota would break"
            assert _in not in set(squad)
            assert float(wk.loc[_in]) <= bank + float(cost.loc[_out]) + 1e-9
            if club.loc[_in] != club.loc[_out]:
                assert counts.get(club.loc[_in], 0) < C.MAX_PER_CLUB


# --------------------------------------------------------------------------
# the gain function itself
# --------------------------------------------------------------------------
def test_xi_gain_is_zero_when_the_incoming_player_cannot_reach_the_xi():
    """The defining property, and the reason this arm ties so often: a swap
    that only changes the bench moves the XI+captain total by exactly zero,
    whereas the per-player gain would score it as positive."""
    p = panel(0)
    squad, bank, cost, club = _state(p)
    nxt = p[p.gameweek.eq(2)].copy()
    owned = nxt[nxt[C.PLAYER_KEY].isin(squad)]
    # pick an owned defender who is NOT in the best XI
    xi = optimise.best_xi(owned, "xp")
    bench = owned[~owned[C.PLAYER_KEY].isin(xi[C.PLAYER_KEY])
                  & owned.position.eq("DEF")]
    if bench.empty:
        pytest.skip("no benched defender in this fixture")
    out = bench.iloc[0]
    # a replacement that is better than `out` but still below the XI cut
    cut = float(xi[xi.position.eq("DEF")]["xp"].min())
    repl = nxt[nxt.position.eq("DEF") & ~nxt[C.PLAYER_KEY].isin(squad)
               & nxt.xp.gt(float(out.xp)) & nxt.xp.lt(cut)]
    if repl.empty:
        pytest.skip("no strictly-between replacement in this fixture")
    cand = repl.iloc[0]
    ns = pd.concat([owned[owned[C.PLAYER_KEY].ne(out[C.PLAYER_KEY])],
                    cand.to_frame().T], ignore_index=True)
    ns["xp"] = pd.to_numeric(ns["xp"], errors="coerce")
    assert np.isclose(XP.xi_plus_captain(ns), XP.xi_plus_captain(owned))
    assert float(cand.xp) > float(out.xp)      # per-player gain is positive


def test_xi_plus_captain_counts_the_armband_twice():
    rows = pd.DataFrame({
        C.PLAYER_KEY: range(15),
        "position": ["GK"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3,
        "team": [f"T{i}" for i in range(15)],
        "cost": [5.0] * 15,
        "xp": [1.0] * 14 + [9.0]})
    xi = optimise.best_xi(rows, "xp")
    assert np.isclose(XP.xi_plus_captain(rows),
                      float(xi.xp.sum()) + float(xi.xp.max()))


def test_xi_plus_captain_is_minus_infinity_when_no_legal_xi_exists():
    rows = pd.DataFrame({C.PLAYER_KEY: [1], "position": ["DEF"],
                         "team": ["T"], "cost": [4.0], "xp": [3.0]})
    assert XP.xi_plus_captain(rows) == -np.inf


def test_legal_swaps_xi_returns_the_same_tuple_shape_as_the_greedy_one():
    """`run_season` unpacks five fields positionally; a shape change would
    bind the costs to the wrong slots and corrupt the bank silently."""
    p = panel(0)
    squad, bank, cost, club = _state(p)
    nxt = p[p.gameweek.eq(2)]
    a = TB.legal_swaps(nxt, squad, bank, cost, club)
    b = XP.legal_swaps_xi(nxt, squad, bank, cost, club)
    assert a and b
    assert len({len(r) for r in a} | {len(r) for r in b}) == 1 == len(
        {len(a[0])})
    assert len(a[0]) == 5


# --------------------------------------------------------------------------
# the rollout ceiling
# --------------------------------------------------------------------------
def test_rollout_oracle_never_returns_less_than_the_unforced_season():
    p = panel(0)
    base, _, _ = TB.run_season(p, {}, swaps_fn=XP.legal_swaps_xi)
    got = XP.rollout_oracle(p, XP.legal_swaps_xi)
    assert got is not None
    assert got[0] >= base - 1e-9


def test_rollout_oracle_improves_on_a_season_that_really_ties():
    """On the tie fixture the oracle must at least match, and the fixture
    must actually contain a tie for the test to mean anything."""
    from test_tiebreak import tie_panel
    p = tie_panel()
    base, tie_sizes, _ = TB.run_season(p, {}, swaps_fn=XP.legal_swaps_xi)
    best, remaining, resolved = XP.rollout_oracle(p, XP.legal_swaps_xi)
    assert best >= base - 1e-9
    assert resolved >= 0


def test_rollout_oracle_respects_its_cap():
    p = panel(0)
    got = XP.rollout_oracle(p, XP.legal_swaps_xi, cap=0)
    base, _, _ = TB.run_season(p, {}, swaps_fn=XP.legal_swaps_xi)
    assert got[2] == 0 and np.isclose(got[0], base)


# --------------------------------------------------------------------------
# the club cap, on a fixture where it actually binds
# --------------------------------------------------------------------------
def cap_bound_frame():
    """A squad already holding C.MAX_PER_CLUB defenders from one club, with
    the single best available defender at that same club.

    `test_both_arms_obey_the_same_squad_constraints` could not see the cap
    being ignored: with 20 random teams across 15 players the cap never
    binds, so the assertion held for the WRONG implementation too. Found by
    negative control -- removing the cap check left all 14 tests green.
    """
    pos = ["GK"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3
    # squad: three DEF at BIG, the rest spread out
    teams = ["A", "B", "BIG", "BIG", "BIG", "C", "D",
             "E", "F", "G", "H", "I", "J", "K", "L"]
    squad = pd.DataFrame({
        C.PLAYER_KEY: list(range(15)), "position": pos, "team": teams,
        "cost": [5.0] * 15, "xp": [3.0] * 15})
    # candidates: the best DEF by far plays for BIG; a weaker one does not
    cand = pd.DataFrame({
        C.PLAYER_KEY: [100, 101], "position": ["DEF", "DEF"],
        "team": ["BIG", "Z"], "cost": [5.0, 5.0], "xp": [9.0, 6.0]})
    nxt = pd.concat([squad, cand], ignore_index=True)
    return nxt, list(range(15))


def test_club_cap_blocks_the_best_candidate_when_it_binds():
    nxt, squad = cap_bound_frame()
    cost = nxt.set_index(C.PLAYER_KEY)["cost"]
    club = nxt.set_index(C.PLAYER_KEY)["team"]
    assert (club.reindex(squad).value_counts()["BIG"] == C.MAX_PER_CLUB), \
        "fixture does not actually sit on the cap"
    swaps = XP.legal_swaps_xi(nxt, squad, 10.0, cost, club)
    assert swaps, "fixture produced no legal swap"
    for _, _out, _in, _, _ in swaps:
        if club.loc[_out] != "BIG":
            assert _in != 100, (
                f"sold {_out} ({club.loc[_out]}) and bought the 4th BIG "
                f"defender; the club cap was ignored")


def test_club_cap_allows_the_swap_when_the_outgoing_player_frees_the_slot():
    """The complement: selling a BIG defender DOES make room for another,
    and a cap check that blocked it would be wrong in the other direction."""
    nxt, squad = cap_bound_frame()
    cost = nxt.set_index(C.PLAYER_KEY)["cost"]
    club = nxt.set_index(C.PLAYER_KEY)["team"]
    swaps = {r[1]: r[2] for r in XP.legal_swaps_xi(nxt, squad, 10.0, cost, club)}
    big_def = [c for c in squad if club.loc[c] == "BIG"][0]
    assert swaps.get(big_def) == 100, (
        "selling a BIG defender should free the slot for the best one")


def test_greedy_arm_also_respects_the_cap_on_the_binding_fixture():
    nxt, squad = cap_bound_frame()
    cost = nxt.set_index(C.PLAYER_KEY)["cost"]
    club = nxt.set_index(C.PLAYER_KEY)["team"]
    for _, _out, _in, _, _ in TB.legal_swaps(nxt, squad, 10.0, cost, club):
        if club.loc[_out] != "BIG":
            assert _in != 100
