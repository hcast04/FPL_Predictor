"""
G3's target winsorisation and its null (O86).

The load-bearing test is `test_default_is_off_and_byte_identical`: this adds a
switch to `rates.build_targets`, which every fit in the project runs through,
and a switch that changes the shipped path by accident would silently move
every result in the ledger.

The second is `test_random_null_removes_exactly_the_same_mass`. The null is
the whole control; two earlier designs looked right and were not (one moved
51 of 954 units of mass because subtraction floored at zero, the other 68%
because the largest reductions come from values no other row can absorb). A
null that is quietly weaker than the thing it is null for will clear any
arm it is pointed at.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpl2 import config as C, rates                              # noqa: E402
import run_g3 as G3                                              # noqa: E402


@pytest.fixture(autouse=True)
def _restore_module_state():
    """Every test leaves `rates` exactly as shipped, whatever it does."""
    before = (rates.WINSOR_TARGETS, rates.WINSOR_MODE, rates.WINSOR_SEED)
    yield
    (rates.WINSOR_TARGETS, rates.WINSOR_MODE, rates.WINSOR_SEED) = before


def panel(seed: int = 0, n: int = 4000) -> pd.DataFrame:
    """A training frame with a heavy upper tail, which is the whole point:
    short appearances with a goal produce per-90 rates in the tens."""
    rng = np.random.default_rng(seed)
    mins = rng.choice([0, 5, 15, 30, 60, 90], n, p=[.05, .1, .1, .1, .25, .4])
    goals = rng.poisson(0.12, n).astype(float)
    assists = rng.poisson(0.10, n).astype(float)
    return pd.DataFrame({
        C.PLAYER_KEY: rng.integers(0, 400, n),
        "season": "2023-24",
        "gameweek": rng.integers(1, 39, n),
        "minutes": mins.astype(float),
        "fixtures": 1,
        "position": rng.choice(list(C.SQUAD_QUOTA), n),
        "expected_goals": goals,
        "expected_assists": assists,
        "saves": rng.poisson(0.8, n).astype(float),
        "bonus": rng.poisson(0.3, n).astype(float),
        "yellow_cards": rng.binomial(1, 0.12, n).astype(float),
        "defensive_contribution": rng.poisson(4.0, n).astype(float)})


def _finite_pair(a, b, col):
    x, y = a[col].to_numpy(dtype=float), b[col].to_numpy(dtype=float)
    f = np.isfinite(x)
    return x[f], y[f]


# --------------------------------------------------------------------------
# the shipped path
# --------------------------------------------------------------------------
def test_winsorising_is_off_by_default():
    """G3 is a recorded FAIL. It must not be on in the shipped model."""
    assert rates.WINSOR_TARGETS is False


def test_default_is_off_and_byte_identical():
    p = panel(1)
    rates.WINSOR_TARGETS = False
    a = rates.build_targets(p)
    b = rates.build_targets(p, _winsor=False)
    for col in rates.RATE_TARGETS:
        x, y = _finite_pair(a, b, col)
        assert np.array_equal(x, y)
    # and turning it on must actually change something, or the test above
    # passes for the trivial reason
    rates.WINSOR_TARGETS = True
    c = rates.build_targets(p)
    x, y = _finite_pair(a, c, "xg_per90")
    assert not np.array_equal(x, y)


def test_winsor_override_beats_the_module_switch_both_ways():
    p = panel(2)
    rates.WINSOR_TARGETS = True
    off = rates.build_targets(p, _winsor=False)
    rates.WINSOR_TARGETS = False
    on = rates.build_targets(p, _winsor=True)
    x, y = _finite_pair(off, on, "xg_per90")
    assert not np.array_equal(x, y)
    assert np.nanmax(x) > np.nanmax(y)


# --------------------------------------------------------------------------
# the declared cap
# --------------------------------------------------------------------------
def test_target_caps_uses_the_declared_quantile():
    p = panel(3)
    caps = rates.target_caps(p)
    raw = rates.build_targets(p, _winsor=False)
    sel = raw[(raw["fixtures"] > 0)
              & (raw["minutes"] >= rates.WINSOR_MIN_MINUTES)]
    for name, cap in caps.items():
        want = float(pd.to_numeric(sel[name], errors="coerce").dropna()
                     .quantile(rates.WINSOR_QUANTILE))
        assert np.isclose(cap, want), name


def test_target_caps_respects_the_minutes_threshold():
    """The threshold is load-bearing: computed over ALL rows the cap is far
    higher, because short appearances are where the artefacts live."""
    p = panel(4)
    raw = rates.build_targets(p, _winsor=False)
    gated = rates.target_caps(p)["xg_per90"]
    ungated = float(pd.to_numeric(raw[raw["fixtures"] > 0]["xg_per90"],
                                  errors="coerce").dropna()
                    .quantile(rates.WINSOR_QUANTILE))
    assert ungated > gated * 1.5, (ungated, gated)


def test_target_caps_is_pooled_not_per_position():
    """The gate declared one quantile over all players, with no position
    split. `rates.rate_caps` is the per-position quantity and they must not
    be confused -- confusing them is most of what defeated G3."""
    caps = rates.target_caps(panel(5))
    assert set(caps) <= set(rates.RATE_TARGETS)
    assert all(isinstance(v, float) for v in caps.values())
    # a per-position cap would be a dict of dicts, like rate_caps
    assert not any(isinstance(v, dict) for v in caps.values())


def test_target_caps_reads_only_the_frame_it_is_given():
    """No leakage: the cap must come from the training frame passed in."""
    a, b = panel(6), panel(7, n=4000)
    b["expected_goals"] = b["expected_goals"] * 10.0
    assert rates.target_caps(b)["xg_per90"] > rates.target_caps(a)["xg_per90"]


# --------------------------------------------------------------------------
# tail mode: the declared change
# --------------------------------------------------------------------------
def test_tail_mode_clips_at_the_cap_and_nowhere_else():
    p = panel(8)
    rates.WINSOR_MODE = "tail"
    base = rates.build_targets(p, _winsor=False)
    cut = rates.build_targets(p, _winsor=True)
    caps = rates.target_caps(p)
    for name, cap in caps.items():
        x, y = _finite_pair(base, cut, name)
        assert y.max() <= cap + 1e-9, name          # nothing above the cap
        below = x <= cap
        assert np.array_equal(x[below], y[below]), name   # rest untouched
        assert np.all(y[~below] == pytest.approx(cap)), name


def test_tail_mode_actually_binds():
    """If the cap clipped nothing the test above would be vacuous."""
    p = panel(9)
    base = rates.build_targets(p, _winsor=False)
    caps = rates.target_caps(p)
    n = int((pd.to_numeric(base["xg_per90"], errors="coerce")
             > caps["xg_per90"]).sum())
    assert n > 10, n


# --------------------------------------------------------------------------
# the null
# --------------------------------------------------------------------------
def test_random_null_removes_exactly_the_same_mass():
    p = panel(10)
    base = rates.build_targets(p, _winsor=False)
    rates.WINSOR_MODE = "tail"
    cut = rates.build_targets(p, _winsor=True)
    rates.WINSOR_MODE = "random"
    nul = rates.build_targets(p, _winsor=True)
    for name in ("xg_per90", "xa_per90", "bonus_per90"):
        x, y = _finite_pair(base, cut, name)
        _, z = _finite_pair(base, nul, name)
        m_tail, m_null = float((x - y).sum()), float((x - z).sum())
        assert m_tail > 0, name
        assert np.isclose(m_tail, m_null, rtol=1e-6), (name, m_tail, m_null)


def test_random_null_does_not_systematically_remove_the_tail():
    """The null's defining property.

    NOT "never touches a tail row": the subset is drawn uniformly, so it can
    include one by chance -- on the real panel it did not (max 81.284 either
    way), on a small fixture it does. The property that separates the arms is
    that the null leaves values FAR ABOVE THE CAP in place, while the tail arm
    removes every one of them by construction. Asserting the stronger
    "max unchanged" made this test fail against a correct null.
    """
    p = panel(11)
    base = rates.build_targets(p, _winsor=False)
    caps = rates.target_caps(p)
    rates.WINSOR_MODE = "random"
    nul = rates.build_targets(p, _winsor=True)
    rates.WINSOR_MODE = "tail"
    cut = rates.build_targets(p, _winsor=True)
    for name in ("xg_per90", "xa_per90"):
        x, y = _finite_pair(base, cut, name)
        _, z = _finite_pair(base, nul, name)
        cap = caps[name]
        assert y.max() == pytest.approx(cap), name        # arm: tail removed
        assert z.max() > cap * 2, name                    # null: tail survives


def test_random_null_is_seeded_and_reproducible():
    p = panel(12)
    rates.WINSOR_MODE = "random"
    rates.WINSOR_SEED = 0
    a = rates.build_targets(p, _winsor=True)
    b = rates.build_targets(p, _winsor=True)
    rates.WINSOR_SEED = 1
    c = rates.build_targets(p, _winsor=True)
    xa, xb = _finite_pair(a, b, "xg_per90")
    assert np.array_equal(xa, xb), "same seed must reproduce"
    _, xc = _finite_pair(a, c, "xg_per90")
    assert not np.array_equal(xa, xc), "different seeds must differ"


def test_unknown_mode_is_rejected_loudly():
    p = panel(13)
    rates.WINSOR_MODE = "band"
    with pytest.raises(ValueError, match="WINSOR_MODE"):
        rates.build_targets(p, _winsor=True)


# --------------------------------------------------------------------------
# the gate's own measurement
# --------------------------------------------------------------------------
def test_captain_added_sums_the_argmax_points_per_gameweek():
    rng = np.random.default_rng(0)
    rows = []
    for gw in range(1, 6):
        for i in range(60):
            rows.append(dict(gameweek=gw, fixtures=1, xp=float(i),
                             points=float(100 if i == 59 else 0)))
    d = pd.DataFrame(rows)
    assert G3.captain_added(d) == pytest.approx(500.0)


def test_captain_added_skips_thin_gameweeks_and_blanks():
    d = pd.DataFrame([dict(gameweek=1, fixtures=1, xp=1.0, points=7.0)] * 10)
    assert G3.captain_added(d) == 0.0           # under 50 rows
    big = pd.DataFrame([dict(gameweek=1, fixtures=0, xp=1.0, points=7.0)] * 60)
    assert G3.captain_added(big) == 0.0         # blanked rows excluded
