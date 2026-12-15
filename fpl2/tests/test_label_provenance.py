"""
O74 -- a label must describe the artefact it is attached to.

`plan_gw.py` printed "from GW14 information" over a GW16 forecast that was
built through GW15. The number came from `fpl2_live_chip_out.pkl`, a stale
sibling in the same cache that the projection branch never reads. These tests
pin the two halves of the fix: `config.stamp` can carry the fact, and
`plan_gw.information_label` reads it from there and nowhere else.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fpl2 import config as C  # noqa: E402


def _plan_gw():
    """Import plan_gw.py by path; it is a script, not a package module."""
    spec = importlib.util.spec_from_file_location("plan_gw", ROOT / "plan_gw.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- config.stamp carries facts ------------------------------------------

def test_stamp_carries_extra_facts(tmp_path):
    p = tmp_path / "proj.pkl"
    p.write_bytes(b"x")
    C.stamp(p, "run_live_project.py", information_through=15, decides=16)
    meta = C.provenance(p)
    assert meta["produced_by"] == "run_live_project.py"
    assert meta["information_through"] == 15
    assert meta["decides"] == 16


def test_stamp_without_facts_is_unchanged(tmp_path):
    """Backward compatibility: every existing caller passes no facts."""
    p = tmp_path / "slot.pkl"
    p.write_bytes(b"x")
    C.stamp(p, "run_g4.py")
    meta = C.provenance(p)
    assert set(meta) == {"produced_by", "written"}


def test_stamp_refuses_to_overwrite_its_own_fields(tmp_path):
    p = tmp_path / "proj.pkl"
    p.write_bytes(b"x")
    # `written` is the only sidecar field a fact can actually reach --
    # `produced_by` is a named parameter, so Python refuses it first.
    with pytest.raises(ValueError, match="written"):
        C.stamp(p, "run_live_project.py", written="1999-01-01")
    with pytest.raises(TypeError):
        C.stamp(p, "run_live_project.py", produced_by="a_lie")
    assert not (tmp_path / "proj.pkl.meta.json").exists()


def test_facts_survive_as_json(tmp_path):
    p = tmp_path / "proj.pkl"
    p.write_bytes(b"x")
    C.stamp(p, "run_live_project.py", horizon=[16, 19])
    raw = json.loads((tmp_path / "proj.pkl.meta.json").read_text())
    assert raw["horizon"] == [16, 19]


# --- the label itself -----------------------------------------------------

def test_label_reports_the_stamped_cut(tmp_path):
    p = tmp_path / "fpl2_live_proj.pkl"
    p.write_bytes(b"x")
    C.stamp(p, "run_live_project.py", information_through=15, decides=16)
    assert _plan_gw().information_label(p) == "from GW15 information"


def test_label_says_unrecorded_when_unstamped(tmp_path):
    p = tmp_path / "fpl2_live_proj.pkl"
    p.write_bytes(b"x")
    label = _plan_gw().information_label(p)
    assert "UNRECORDED" in label
    # It must not invent a gameweek it does not know.
    assert "GW" not in label.split("re-run")[0]


def test_label_says_unrecorded_for_an_old_sidecar(tmp_path):
    """A sidecar written before O74 has no `information_through`."""
    p = tmp_path / "fpl2_live_proj.pkl"
    p.write_bytes(b"x")
    C.stamp(p, "run_live_project.py")          # pre-O74 shape
    assert "UNRECORDED" in _plan_gw().information_label(p)


def test_label_ignores_the_chip_pickle(tmp_path, monkeypatch):
    """
    THE REGRESSION. A stale `fpl2_live_chip_out.pkl` sitting in the cache
    must not reach the label. The old code read its `gameweek.max()`; if it
    ever does again, the stamped 15 below will come out as 14.
    """
    pd = pytest.importorskip("pandas")
    cache = tmp_path / "cache"
    cache.mkdir()
    stale = pd.DataFrame({"gameweek": [13, 14], "xp": [1.0, 2.0]})
    stale.to_pickle(cache / "fpl2_live_chip_out.pkl")
    monkeypatch.setattr(C, "cache", lambda n: cache / n)

    p = cache / "fpl2_live_proj.pkl"
    p.write_bytes(b"x")
    C.stamp(p, "run_live_project.py", information_through=15, decides=16)
    assert _plan_gw().information_label(p) == "from GW15 information"


def test_label_does_not_guess_target_minus_one(tmp_path):
    """
    An unstamped projection for GW16 must not silently report GW15. That
    guess is right exactly when nothing has gone wrong, which is the one
    case where the label does not matter.
    """
    p = tmp_path / "fpl2_live_proj.pkl"
    p.write_bytes(b"x")
    assert "GW15" not in _plan_gw().information_label(p)
