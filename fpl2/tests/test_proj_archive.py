"""
O76 -- the ex-ante forecast must survive the next planner run.

`run_live_project.py` wrote one slot and overwrote it weekly, so S76 could
only be run in the gap between a gameweek finishing and the next rebuild.
These tests pin the archive's key (the week DECIDED, not the weeks covered)
and the resolution order in `run_gw_review.py`, which must refuse to score a
multi-week-ahead forecast as though it were the live one.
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


def _review():
    spec = importlib.util.spec_from_file_location(
        "run_gw_review", ROOT / "run_gw_review.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _frame(decides, horizon=4):
    gws = list(range(decides, decides + horizon))
    return pd.DataFrame({"gameweek": [g for g in gws for _ in range(3)],
                         "player_code": [1, 2, 3] * len(gws),
                         "xp": [1.0, 2.0, 3.0] * len(gws)})


@pytest.fixture()
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "CACHE", tmp_path)
    monkeypatch.setattr(C, "PROJ_ARCHIVE", tmp_path / "proj_archive")
    monkeypatch.setattr(C, "cache", lambda n: tmp_path / n)
    monkeypatch.setattr(
        C, "proj_archive",
        lambda gw: ((tmp_path / "proj_archive").mkdir(exist_ok=True) or None)
        or (tmp_path / "proj_archive" / f"fpl2_live_proj_gw{int(gw)}.pkl"))
    return tmp_path


# --- the key ---------------------------------------------------------------

def test_archive_is_keyed_by_the_week_decided(cache):
    a, b = C.proj_archive(16), C.proj_archive(17)
    assert a != b
    assert "gw16" in a.name and "gw17" in b.name


# --- resolution order ------------------------------------------------------

def test_archive_is_preferred_over_the_live_slot(cache):
    _frame(16).to_pickle(C.cache("fpl2_live_proj.pkl"))
    _frame(16).to_pickle(C.proj_archive(16))
    C.stamp(C.proj_archive(16), "run_live_project.py",
            information_through=15, decides=16)
    path, pr, meta = _review().resolve_projection(16)
    assert path == C.proj_archive(16)
    assert meta["decides"] == 16
    assert set(pr.gameweek) == {16}


def test_live_slot_used_when_it_decided_this_week(cache):
    _frame(16).to_pickle(C.cache("fpl2_live_proj.pkl"))
    C.stamp(C.cache("fpl2_live_proj.pkl"), "run_live_project.py",
            information_through=15, decides=16)
    path, pr, _ = _review().resolve_projection(16)
    assert path == C.cache("fpl2_live_proj.pkl")
    assert set(pr.gameweek) == {16}


def test_unstamped_slot_accepted_when_it_starts_at_this_week(cache):
    """Slots written before O74 carry no sidecar; min(gameweek) implies it."""
    _frame(16).to_pickle(C.cache("fpl2_live_proj.pkl"))
    path, pr, _ = _review().resolve_projection(16)
    assert path == C.cache("fpl2_live_proj.pkl")
    assert set(pr.gameweek) == {16}


# --- the refusals ----------------------------------------------------------

def test_refuses_a_multi_week_ahead_forecast(cache):
    """
    THE REGRESSION. A slot built to decide GW16 contains GW18 rows. Those are
    a two-week-ahead guess, not the forecast GW18 was decided on, and scoring
    them would credit or blame the model for a prediction nobody acted on.
    """
    _frame(16).to_pickle(C.cache("fpl2_live_proj.pkl"))
    C.stamp(C.cache("fpl2_live_proj.pkl"), "run_live_project.py",
            information_through=15, decides=16)
    with pytest.raises(SystemExit, match="2-week-ahead"):
        _review().resolve_projection(18)


def test_refuses_a_multi_week_ahead_unstamped_slot(cache):
    _frame(16).to_pickle(C.cache("fpl2_live_proj.pkl"))
    with pytest.raises(SystemExit, match="week-ahead"):
        _review().resolve_projection(18)


def test_refuses_when_nothing_covers_the_week(cache):
    _frame(16).to_pickle(C.cache("fpl2_live_proj.pkl"))
    with pytest.raises(SystemExit, match="no ex-ante forecast for GW15"):
        _review().resolve_projection(15)


def test_refuses_with_no_slot_and_no_archive(cache):
    with pytest.raises(SystemExit, match="no ex-ante forecast"):
        _review().resolve_projection(16)


# --- the archive survives the next rebuild ---------------------------------

def test_archive_survives_the_slot_being_overwritten(cache):
    """The whole point of O76."""
    _frame(16).to_pickle(C.proj_archive(16))
    C.stamp(C.proj_archive(16), "run_live_project.py",
            information_through=15, decides=16)
    # next week's planner run replaces the slot entirely
    _frame(17).to_pickle(C.cache("fpl2_live_proj.pkl"))
    C.stamp(C.cache("fpl2_live_proj.pkl"), "run_live_project.py",
            information_through=16, decides=17)
    path, pr, meta = _review().resolve_projection(16)
    assert path == C.proj_archive(16)
    assert meta["information_through"] == 15
    assert set(pr.gameweek) == {16}


def test_backfilled_fact_round_trips(cache):
    _frame(15).to_pickle(C.proj_archive(15))
    C.stamp(C.proj_archive(15), "run_live_project.py",
            information_through=14, decides=15, backfilled="by hand")
    _, _, meta = _review().resolve_projection(15)
    assert meta["backfilled"] == "by hand"
