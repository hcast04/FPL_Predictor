"""
O77 -- run_g8.py had O72's defect, and its poison concealed its own cause.

    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out.to_pickle(EXT_CACHE)

Same two lines as `run_g9.py` (O72), same source (understat.com, serving a
26,719-byte holding page since 2026-11-05 -- M32), same (0, 0) frame at 321
bytes on disk. What makes this one worse is the memoisation:

    if EXT_CACHE.exists():
        return pd.read_pickle(EXT_CACHE)

The second run takes that branch, SKIPS the fetch, and the twenty
`! ESP-La Liga 2223: Expecting value ...` lines that name the real cause
never appear again. All the operator sees is

    KeyError: "None of [Index(['player_code', 'season'])] are in the [columns]"

which points at pandas and says nothing about an external source. O72's
poison hurt five other consumers; this one hid the cause from the script
that produced it.

These fail against the unfixed producer.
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


def _g8():
    spec = importlib.util.spec_from_file_location("run_g8", ROOT / "run_g8.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _good(season="2026-27", n=3):
    return pd.DataFrame({C.PLAYER_KEY: range(n),
                         "season": [season] * n,
                         "ext_available": [1.0] * n,
                         "ext_minutes": [900.0] * n})


@pytest.fixture()
def g8(tmp_path, monkeypatch):
    mod = _g8()
    monkeypatch.setattr(mod, "EXT_CACHE", tmp_path / "fpl2_ext_all.pkl")
    monkeypatch.setattr(mod, "SEASONS", ["2026-27"])
    return mod


# --- validity, not presence (R95) ------------------------------------------

def test_usable_rejects_an_empty_frame(g8):
    assert not g8._usable(pd.DataFrame())


def test_usable_rejects_a_frame_missing_the_join_keys(g8):
    assert not g8._usable(pd.DataFrame({"ext_minutes": [900.0]}))


def test_usable_accepts_the_shape_main_needs(g8):
    assert g8._usable(_good())


# --- the producer refuses to write nothing (O72's rule) --------------------

def test_refuses_when_every_fetch_is_empty(g8, monkeypatch):
    monkeypatch.setattr(g8.external, "build_for_season",
                        lambda *a, **k: pd.DataFrame())
    with pytest.raises(RuntimeError, match="understat.com"):
        g8.external_frame(pd.DataFrame())


def test_does_not_write_a_cache_when_it_refuses(g8, monkeypatch):
    """THE REGRESSION. The old code wrote the (0, 0) frame right here."""
    monkeypatch.setattr(g8.external, "build_for_season",
                        lambda *a, **k: pd.DataFrame())
    with pytest.raises(RuntimeError):
        g8.external_frame(pd.DataFrame())
    assert not g8.EXT_CACHE.exists()


def test_the_refusal_names_the_source_and_the_check(g8, monkeypatch):
    monkeypatch.setattr(g8.external, "build_for_season",
                        lambda *a, **k: pd.DataFrame())
    with pytest.raises(RuntimeError) as e:
        g8.external_frame(pd.DataFrame())
    msg = str(e.value)
    assert "pull_understat.py" in msg      # how to check the outage
    assert "M32" in msg                    # what the outage is
    assert "REFUSING" in msg


# --- an unusable cache is treated as absent --------------------------------

def test_discards_a_poisoned_cache_and_refetches(g8, monkeypatch, capsys):
    pd.DataFrame().to_pickle(g8.EXT_CACHE)          # the 321-byte artefact
    calls = []

    def fetch(panel, season, **k):
        calls.append(season)
        return _good(season)

    monkeypatch.setattr(g8.external, "build_for_season", fetch)
    out = g8.external_frame(pd.DataFrame())
    assert calls == ["2026-27"], "the poisoned cache must NOT short-circuit"
    assert g8._usable(out)
    assert "DISCARDING" in capsys.readouterr().out


def test_a_poisoned_cache_no_longer_hides_the_cause(g8, monkeypatch, capsys):
    """
    The defining symptom. With the cache present and the source still down,
    the operator must see the source named -- not a bare pandas KeyError.
    """
    pd.DataFrame().to_pickle(g8.EXT_CACHE)
    monkeypatch.setattr(g8.external, "build_for_season",
                        lambda *a, **k: pd.DataFrame())
    with pytest.raises(RuntimeError, match="understat.com"):
        g8.external_frame(pd.DataFrame())
    assert "DISCARDING" in capsys.readouterr().out


def test_a_usable_cache_is_returned_without_fetching(g8, monkeypatch):
    _good().to_pickle(g8.EXT_CACHE)
    C.stamp(g8.EXT_CACHE, "run_g8.py", rows=3)
    monkeypatch.setattr(g8.external, "build_for_season",
                        lambda *a, **k: pytest.fail("refetched a good cache"))
    assert len(g8.external_frame(pd.DataFrame())) == 3


# --- provenance (O73/O74) ---------------------------------------------------

def test_a_written_cache_is_stamped(g8, monkeypatch):
    monkeypatch.setattr(g8.external, "build_for_season",
                        lambda p, s, **k: _good(s))
    g8.external_frame(pd.DataFrame())
    meta = C.provenance(g8.EXT_CACHE)
    assert meta["produced_by"] == "run_g8.py"
    assert meta["rows"] == 3
