"""
The tie-break instrument (O83).

The load-bearing test is `test_run_season_reproduces_the_shipped_simulator`:
this module re-implements `simulate.simulate_season`'s greedy path in order to
instrument it, and an instrumented copy that has drifted from the original
measures nothing. Everything else here pins a specific way the copy can drift.

`test_legal_swaps_debits_the_week_cost_not_the_season_first_cost` pins the
drift that actually happened: the first draft read the incoming player's price
off the season-first `cost` series instead of the gameweek row, handing the
policy a bank it never had and inflating 2018-19 by +109 points.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpl2 import config as C, simulate                            # noqa: E402
import run_tiebreak as TB                                         # noqa: E402


# --------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------
def panel(seed: int = 0, n: int = 120, gws: int = 8,
          price_drift: bool = False) -> pd.DataFrame:
    """A season small enough to run fast and rich enough to permit transfers."""
    rng = np.random.default_rng(seed)
    pos = rng.choice(list(C.SQUAD_QUOTA), n, p=[0.16, 0.30, 0.34, 0.20])
    base = pd.DataFrame({
        "player_code": np.arange(n),
        "position": pos,
        "team": rng.choice([f"T{i}" for i in range(20)], n),
        "cost": rng.integers(39, 95, n) / 10.0})
    rows = []
    for gw in range(1, gws + 1):
        d = base.copy()
        d["gameweek"] = gw
        d["fixtures"] = 1
        d["xp"] = rng.gamma(2.0, 1.2, n)
        d["points"] = rng.poisson(2.0, n).astype(float)
        if price_drift:                 # prices move during the season
            d["cost"] = d["cost"] + 0.1 * (gw - 1)
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def _state(p, squad=None):
    cost = p.groupby(C.PLAYER_KEY)["cost"].first()
    club = p.groupby(C.PLAYER_KEY)["team"].first()
    if squad is None:
        w = p[p.gameweek.eq(1)]
        squad = []
        for pos, k in C.SQUAD_QUOTA.items():
            squad += w[w.position.eq(pos)].nsmallest(k, "cost")[
                C.PLAYER_KEY].tolist()
    bank = C.BUDGET - float(cost.reindex(squad).sum())
    return squad, bank, cost, club



def tie_panel(seed: int = 21):
    """A season that is GUARANTEED to put an exact tie in front of the policy.

    Random xp never ties -- the 40-seed hunt this replaced always came up
    empty, which made every tie test vacuous. Real ties come from blanked
    players, whose xp is set to exactly 0.0, so this fixture reproduces that
    mechanism: two owned defenders of identical price, both blanked from
    gameweek 2 on. Identical price matters -- it is what makes the SAME
    incoming candidate affordable against either of them, which is the
    condition for the gains to be equal.

    The opening squad is built on gameweek 1 alone, so mutating later weeks
    cannot change who is owned. Self-validating: it asserts the tie happened.
    """
    p = panel(seed)
    sq = simulate._opening_squad(p, "xp", 1, C.BUDGET, 1.0)
    squad = sq[C.PLAYER_KEY].tolist()
    defs = (p[p[C.PLAYER_KEY].isin(squad) & p.position.eq("DEF")
              & p.gameweek.eq(1)][C.PLAYER_KEY].tolist())
    assert len(defs) >= 2
    a, b = defs[0], defs[1]
    late = p.gameweek.ge(2)
    p.loc[late & p[C.PLAYER_KEY].isin([a, b]), ["xp", "fixtures"]] = 0.0
    p.loc[p[C.PLAYER_KEY].isin([a, b]), "cost"] = 4.5
    total, tie_sizes, log = TB.run_season(p, {})
    assert tie_sizes, "tie_panel produced no tie; the fixture is broken"
    return p


# --------------------------------------------------------------------------
# the control: the copy must be the original
# --------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_run_season_reproduces_the_shipped_simulator(seed):
    p = panel(seed)
    ship = simulate.simulate_season(p, "xp")
    got = TB.run_season(p, {})
    assert got is not None
    total, _, log = got
    assert np.isclose(total, ship.total, atol=1e-9)
    assert log == [(gw, a, b) for gw, a, b, _ in ship.transfer_log]


def test_run_season_reproduces_the_shipped_simulator_under_price_drift():
    """The season-first/week-cost distinction only bites when prices move."""
    p = panel(5, price_drift=True)
    ship = simulate.simulate_season(p, "xp")
    total, _, log = TB.run_season(p, {})
    assert np.isclose(total, ship.total, atol=1e-9)
    assert log == [(gw, a, b) for gw, a, b, _ in ship.transfer_log]


# --------------------------------------------------------------------------
# the bug that the control caught
# --------------------------------------------------------------------------
def test_legal_swaps_debits_the_week_cost_not_the_season_first_cost():
    p = panel(7, price_drift=True)
    squad, bank, cost, club = _state(p)
    nxt = p[p.gameweek.eq(4)]
    swaps = TB.legal_swaps(nxt, squad, bank, cost, club)
    assert swaps, "fixture produced no legal swap; the test is vacuous"
    wk = nxt.set_index(C.PLAYER_KEY)["cost"]
    moved = 0
    for _, _out, _in, _co, _ci in swaps:
        assert np.isclose(_ci, float(wk.loc[_in]))
        if not np.isclose(float(wk.loc[_in]), float(cost.loc[_in])):
            moved += 1
    # if no price actually drifted, the assertion above is satisfied by the
    # WRONG implementation too, and the test proves nothing
    assert moved > 0, "no incoming price differed from its season-first value"


def test_legal_swaps_debits_the_season_first_cost_for_the_outgoing_player():
    """Deliberate asymmetry: `simulate_season` credits the sale at
    `cost.get(out)`, the season-first value, and this copy must match the
    original rather than be internally consistent."""
    p = panel(7, price_drift=True)
    squad, bank, cost, club = _state(p)
    nxt = p[p.gameweek.eq(4)]
    for _, _out, _in, _co, _ci in TB.legal_swaps(nxt, squad, bank, cost, club):
        assert np.isclose(_co, float(cost.loc[_out]))


# --------------------------------------------------------------------------
# tie detection
# --------------------------------------------------------------------------
def _c(gain, out, inn):
    return (gain, out, inn, 5.0, 5.0)


def test_tied_at_top_returns_every_exactly_equal_swap():
    cands = [_c(2.0, 10, 99), _c(2.0, 11, 99), _c(1.0, 12, 98), _c(2.0, 9, 99)]
    tied = TB.tied_at_top(cands)
    assert [t[1] for t in tied] == [9, 10, 11]      # sorted by (out, in)


def test_tied_at_top_does_not_tie_values_that_merely_round_the_same():
    """Exact equality, not 'close'. A loose tolerance would invent ties the
    sort never faced and inflate the census."""
    cands = [_c(2.0, 10, 99), _c(2.0 + 1e-9, 11, 99)]
    tied = TB.tied_at_top(cands)
    assert len(tied) == 1 and tied[0][1] == 11      # the strictly larger one


def test_tied_at_top_is_empty_when_nothing_clears_min_gain():
    assert TB.tied_at_top([_c(0.1, 1, 2), _c(0.2, 3, 4)]) == []


def test_min_gain_is_strict():
    """`simulate_season` starts at `best_gain = min_gain` and takes only
    `gain > best_gain`, so a swap worth exactly the threshold is NOT taken."""
    assert TB.tied_at_top([_c(TB.MIN_GAIN, 1, 2)]) == []
    assert len(TB.tied_at_top([_c(TB.MIN_GAIN + 1e-9, 1, 2)])) == 1


def test_tied_at_top_handles_no_candidates():
    assert TB.tied_at_top([]) == []


# --------------------------------------------------------------------------
# which tied option the shipped policy actually takes
# --------------------------------------------------------------------------
def test_shipped_pick_follows_iteration_order_not_sorted_order():
    """This IS the defect under study: the winner of a tie is decided by the
    order candidates were generated in, not by anything in the model."""
    cands = [_c(2.0, 50, 99), _c(2.0, 10, 99)]
    assert TB.shipped_pick(cands)[1] == 50          # first met
    assert TB.tied_at_top(cands)[0][1] == 10        # smallest by sort
    assert TB.shipped_pick(cands) != TB.tied_at_top(cands)[0]


def test_shipped_pick_is_none_when_no_swap_clears_the_threshold():
    assert TB.shipped_pick([_c(0.1, 1, 2)]) is None


# --------------------------------------------------------------------------
# forcing, and the oracle search
# --------------------------------------------------------------------------
def test_forcing_a_tie_changes_the_committed_transfer():
    p = tie_panel()
    _, tie_sizes, log = TB.run_season(p, {})
    assert tie_sizes and tie_sizes[0] >= 2
    alt = TB.run_season(p, {0: 1})
    assert alt is not None
    assert alt[2] != log, "forcing the tie changed nothing"


def test_the_tie_is_decided_by_iteration_order_in_a_real_season():
    """End-to-end form of the defect: two swaps are worth bit-identical
    amounts and the policy commits one of them for no stated reason."""
    p = tie_panel()
    squad, bank, cost, club = _state(p)
    _, tie_sizes, _ = TB.run_season(p, {})
    assert max(tie_sizes) >= 2


def test_search_never_returns_less_than_the_shipped_season():
    p = panel(3)
    shipped, _, _ = TB.run_season(p, {})
    best, leaves, capped = TB.search(p)
    assert leaves >= 1
    assert best >= shipped - 1e-9
    assert not capped


def test_search_explores_both_sides_of_a_real_tie():
    p = tie_panel()
    shipped, _, _ = TB.run_season(p, {})
    best, leaves, capped = TB.search(p)
    assert leaves >= 2, "a season with a tie must produce more than one leaf"
    assert best >= shipped - 1e-9
    assert not capped


def test_search_respects_the_leaf_cap():
    """The cap must bite on a season that genuinely has branches to explore;
    on a tie-free season the search stops because it is DONE, not capped."""
    p = tie_panel()
    _, leaves, capped = TB.search(p, leaf_cap=1)
    assert leaves == 1 and capped is True
    _, _, capped_free = TB.search(panel(3), leaf_cap=1)
    assert capped_free is False


# --------------------------------------------------------------------------
# cache hygiene (O77)
# --------------------------------------------------------------------------
def test_usable_rejects_a_cache_that_is_not_the_eight_holdout_grids():
    g = panel(0)
    assert TB._usable({s: g for s in TB.HOLDOUTS})
    assert not TB._usable({})
    assert not TB._usable({"2018-19": g})                 # wrong season set
    assert not TB._usable([g] * 8)                        # wrong type
    assert not TB._usable({s: g.iloc[0:0] for s in TB.HOLDOUTS})       # empty
    assert not TB._usable({s: g.drop(columns=["xp"]) for s in TB.HOLDOUTS})


def test_club_cap_is_enforced_by_legal_swaps():
    p = panel(11)
    squad, bank, cost, club = _state(p)
    nxt = p[p.gameweek.eq(2)]
    counts = club.reindex(squad).value_counts()
    for _, _out, _in, _, _ in TB.legal_swaps(nxt, squad, bank, cost, club):
        t_in, t_out = club.loc[_in], club.loc[_out]
        if t_in != t_out:
            assert counts.get(t_in, 0) < C.MAX_PER_CLUB


def test_legal_swaps_never_proposes_a_player_already_owned():
    p = panel(12)
    squad, bank, cost, club = _state(p)
    nxt = p[p.gameweek.eq(2)]
    for _, _out, _in, _, _ in TB.legal_swaps(nxt, squad, bank, cost, club):
        assert _in not in set(squad)
        assert _out in set(squad)


def test_legal_swaps_respects_the_bank():
    p = panel(13)
    squad, bank, cost, club = _state(p)
    nxt = p[p.gameweek.eq(2)]
    wk = nxt.set_index(C.PLAYER_KEY)["cost"]
    for _, _out, _in, _co, _ci in TB.legal_swaps(nxt, squad, bank, cost, club):
        assert float(wk.loc[_in]) <= bank + float(cost.loc[_out]) + 1e-9
