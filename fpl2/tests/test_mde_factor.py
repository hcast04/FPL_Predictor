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
from pathlib import Path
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


def test_mde_is_the_corrected_one(): 
    """O81: the DEFAULT is now right. A new caller cannot inherit 2.8."""
    d, g = _diff(G=8)
    r = verify.clustered(d, g)
    assert r["G"] == 8
    assert r["mde"] == pytest.approx(verify.mde_factor(8) * r["se"])
    assert r["resolvable"] == (abs(r["mean"]) > r["mde"])
    assert r["mde_t"] == r["mde"], "mde_t is an alias"


def test_the_legacy_constant_is_still_reachable():
    """A recorded number must stay reproducible: mde_z is the old 2.8."""
    d, g = _diff(G=8)
    r = verify.clustered(d, g)
    assert r["mde_z"] == pytest.approx(2.8 * r["se"])
    assert r["resolvable_z"] == (abs(r["mean"]) > 2.8 * r["se"])


def test_the_conversion_between_them_is_exact():
    """mde = mde_z * factor(G) / 2.8 -- how a ledger entry is re-read."""
    for G in (3, 5, 8, 10):
        d, g = _diff(G=G)
        r = verify.clustered(d, g)
        assert r["mde"] == pytest.approx(
            r["mde_z"] * verify.mde_factor(G) / 2.8)


def test_the_corrected_bar_is_stricter_above_g5():
    d, g = _diff(G=8)
    r = verify.clustered(d, g)
    assert r["mde"] > r["mde_z"]
    assert not (r["resolvable"] and not r["resolvable_z"]), \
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
        if r["resolvable_z"] and not r["significant"]:
            found = r
            break
    assert found is not None, "could not construct the G=3 failure"
    assert not found["resolvable"], \
        "the corrected bar must not pass it either"
    assert 2.8 < abs(found["t"]) < found["crit"]


# --- O81: one definition ---------------------------------------------------

SWEPT = ("run_managers", "run_us_stale", "run_formation", "run_form_blend",
         "run_stale_mask", "run_xi_signal", "run_xi_decomp")


def _load(name):
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(name, root / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("name", SWEPT)
def test_each_script_delegates_to_the_one_definition(name):
    """
    THE REGRESSION. Each of these carried its own copy of `clustered` with
    the same wrong constant, so correcting verify.py alone changed nothing
    for them. They must now return what verify.clustered returns.
    """
    mod = _load(name)
    d, g = _diff(G=8)
    # run_formation defaults scale=38.0 and its call sites rely on it, so
    # the comparison must use that script's own default, not verify's.
    scale = 38.0 if name == "run_formation" else 1.0
    got = mod.clustered(d, g)
    want = verify.clustered(d, g, scale=scale)
    for k in ("mean", "se", "t", "G", "mde", "mde_z"):
        assert got[k] == pytest.approx(want[k]), f"{name}: {k} diverged"


@pytest.mark.parametrize("name", SWEPT)
def test_no_script_still_hard_codes_the_constant(name):
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / f"{name}.py").read_text()
    body = src.split("def clustered(")[1].split("\ndef ")[0]
    assert "2.8" not in body, f"{name}: clustered() still hard-codes 2.8"
    assert "verify.clustered" in body, f"{name}: does not delegate"


def test_run_formation_keeps_its_own_default_scale():
    """
    Its call sites pass no `scale` and rely on the 38.0 default. A sweep
    that imposed verify's 1.0 would silently divide every figure by 38.
    """
    mod = _load("run_formation")
    d, g = _diff(G=8)
    assert mod.clustered(d, g)["mean"] == pytest.approx(
        verify.clustered(d, g, scale=38.0)["mean"])


# --- O82: the cluster() family --------------------------------------------

CLUSTER_SHAPES = {
    "run_ablation": ("mean", "t", "p", "ci_lo", "ci_hi"),
    "run_o50": ("mean", "t", "p", "ci_lo", "ci_hi"),
    "run_template": ("mean", "t", "p", "ci_lo", "ci_hi"),
    "run_us_features": ("mean", "se", "t", "p", "ci_lo", "ci_hi", "G"),
    "run_bakeoff_score": ("mean", "se", "t", "p", "ci_lo", "ci_hi"),
    "run_chips10": ("mean", "t", "p", "ci_lo", "ci_hi", "G"),
}


@pytest.mark.parametrize("name,shape", sorted(CLUSTER_SHAPES.items()))
def test_cluster_tuple_shape_is_preserved(name, shape):
    """
    Five variants returned five different tuples and the call sites unpack
    them positionally. Change a shape and the caller silently binds `p` to
    `se`.
    """
    mod = _load(name)
    d, g = _diff(G=8)
    got = mod.cluster(d, g)
    assert len(got) == len(shape), f"{name}: tuple length changed"
    want = verify.clustered(d, g)
    for value, key in zip(got, shape):
        assert value == pytest.approx(want[key]), f"{name}: {key} diverged"


def test_freehit_policy_cluster_delegates():
    mod = _load("run_freehit_policy")
    d, g = _diff(G=8)
    got, want = mod.cluster(d, g), verify.clustered(d, g)
    for k in ("mean", "se", "t", "p", "G", "mde", "mde_z"):
        assert got[k] == pytest.approx(want[k])


def test_chips10_exposes_no_mde_so_s50_is_untouched():
    """
    S50 is the project's strongest finding. Its producer never computed an
    MDE -- the verdict rests on the t-bar -- so O80/O81/O82 cannot move it.
    """
    mod = _load("run_chips10")
    d, g = _diff(G=8)
    assert len(mod.cluster(d, g)) == 6
    src = (Path(__file__).resolve().parents[1] / "run_chips10.py").read_text()
    assert "mde" not in src.lower().split("def cluster(")[1].split("\ndef ")[0]


@pytest.mark.parametrize("name", sorted(
    set(CLUSTER_SHAPES) | {"run_freehit_policy", "run_opt_bakeoff",
                           "run_opt_horizon", "run_opt_bakeoff2",
                           "run_opt_bakeoff2_combine", "run_captain_blend",
                           "run_freehit"}))
def test_no_cluster_script_hard_codes_the_constant(name):
    from pathlib import Path as _P
    src = (_P(__file__).resolve().parents[1] / f"{name}.py").read_text()
    assert "2.8 * se" not in src and "2.8*se" not in src, \
        f"{name}: still hard-codes the G -> infinity constant"
