"""
O80 -- the MDE must use the degrees of freedom everything beside it uses.

`verify.clustered` puts t on G-1 df for the p-value and the confidence
interval, and then multiplies the SE by the constant 2.8 for the MDE. That
constant is z(0.975) + z(0.80) = 2.802, the G -> infinity limit, so the MDE
alone ignores how many seasons the result rests on.

The consequence is not a uniform bias, it changes SIGN at G = 5: below that
the 2.8 bar sits BELOW the significance bar it is printed next to, so a
result can read "resolvable" while failing its own t-test.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from fpl2 import verify


def _t(df, q=0.975):
    return float(stats.t.ppf(q, df))


# --- the factor ------------------------------------------------------------

def test_factor_is_the_two_t_quantiles():
    for G in (3, 5, 8, 12):
        assert verify.mde_factor(G) == pytest.approx(
            _t(G - 1) + _t(G - 1, 0.80))


def test_factor_shrinks_toward_the_shipped_constant():
    """2.8 is the limit, so the factor must fall toward it, never below."""
    seq = [verify.mde_factor(G) for G in range(3, 60)]
    assert all(a > b for a, b in zip(seq, seq[1:])), "must be decreasing"
    assert seq[-1] > 2.802
    assert verify.mde_factor(5000) == pytest.approx(2.802, abs=0.005)


def test_a_power_bar_always_exceeds_the_significance_bar():
    """
    The invariant the shipped constant breaks. Detecting an effect 80% of
    the time is strictly harder than detecting it once, so the MDE factor
    must exceed t_crit at EVERY G. 2.8 does not: at G = 3 and G = 4 it is
    below.
    """
    for G in range(3, 40):
        assert verify.mde_factor(G) > _t(G - 1)
    assert 2.8 < _t(2), "G=3: the shipped bar is below t_crit"
    assert 2.8 < _t(3), "G=4: the shipped bar is below t_crit"
    assert 2.8 > _t(4), "G=5: and above it from here on -- the sign flips"


def test_too_few_clusters_is_refused():
    with pytest.raises(verify.VerificationError, match="at least 2"):
        verify.mde_factor(1)


# --- clustered() -----------------------------------------------------------

def _diff(G=8, n_per=40, effect=1.0, seed=0):
    rng = np.random.default_rng(seed)
    d, g = [], []
    for k in range(G):
        shift = rng.normal(effect, 0.5)
        d.extend(rng.normal(shift, 1.0, n_per))
        g.extend([k] * n_per)
    return np.array(d), np.array(g)


def test_the_shipped_fields_are_untouched():
    """Every recorded result must still reproduce. 2.8, exactly."""
    d, g = _diff()
    r = verify.clustered(d, g)
    assert r["mde"] == pytest.approx(2.8 * r["se"])
    assert r["resolvable"] == (abs(r["mean"]) > 2.8 * r["se"])


def test_the_corrected_fields_use_g():
    d, g = _diff(G=8)
    r = verify.clustered(d, g)
    assert r["G"] == 8
    assert r["mde_t"] == pytest.approx(verify.mde_factor(8) * r["se"])
    assert r["mde_t"] > r["mde"]


def test_corrected_resolvable_is_the_stricter_one_above_g5():
    d, g = _diff(G=8)
    r = verify.clustered(d, g)
    assert not (r["resolvable_t"] and not r["resolvable"]), \
        "above G=5 the corrected bar must never be the looser one"


def test_significant_uses_the_t_bar_not_the_mde():
    d, g = _diff(G=8)
    r = verify.clustered(d, g)
    assert r["crit"] == pytest.approx(_t(r["G"] - 1))
    assert r["significant"] == (abs(r["t"]) > r["crit"])


def test_significant_and_unresolvable_can_coexist():
    """
    THE POINT. S73b's ordering sits here: t 2.49 clears the G=8 bar of 2.365
    while the effect is under its own MDE. That is not a contradiction and
    the two flags must be free to disagree.
    """
    seen = set()
    for seed in range(400):
        d, g = _diff(G=8, effect=0.35, seed=seed)
        r = verify.clustered(d, g)
        seen.add((r["significant"], r["resolvable_t"]))
        if (True, False) in seen:
            break
    assert (True, False) in seen, "never produced significant-but-unresolvable"


def test_at_g3_the_shipped_bar_can_pass_an_insignificant_effect():
    """
    The anti-conservative case, constructed. With G = 3 the t-bar is 4.303
    and the shipped MDE bar is 2.8, so t in between reads 'resolvable' while
    failing its own significance test.
    """
    found = None
    for seed in range(2000):
        d, g = _diff(G=3, n_per=30, effect=0.9, seed=seed)
        r = verify.clustered(d, g)
        if r["resolvable"] and not r["significant"]:
            found = r
            break
    assert found is not None, "could not construct the G=3 failure"
    assert not found["resolvable_t"], \
        "the corrected bar must not pass it either"
    assert 2.8 < abs(found["t"]) < found["crit"]
