"""
O78 -- tell an outage apart from a scraper bug, once, where it is noticed.

`soccerdata` raises the same `JSONDecodeError: Expecting value: line 1
column 1 (char 0)` whether understat.com is down or its HTML has changed.
The remedies are opposite -- wait, versus fix the scraper -- so the message
on its own is useless. `pull_understat.py` had a probe that settled it and
nothing else could reach it; `external.fetch` printed the raw error twenty
times (5 leagues x 4 seasons) for what was one outage.

The probe now lives in `fpl2.understat` and `external.fetch` asks it on the
FIRST failure, announces once, and stops trying leagues that cannot succeed.
"""
from __future__ import annotations

import sys
import types

import pandas as pd
import pytest

from fpl2 import external, understat

HOLDING = ("<!DOCTYPE html><html><head><title>Understat.com</title></head>"
           "<body><h1>We will come back soon</h1></body></html>")
SERVING = ("<html><body><script>var playersData = JSON.parse('\\x5B\\x5D');"
           "</script></body></html>")


class _Resp:
    def __init__(self, html):
        self._html = html

    def read(self):
        return self._html.encode("utf8")


def _clear():
    # Guarded so the BEHAVIOURAL tests below still run against a pre-O78
    # `external` that has neither global. Without this the fixture errors
    # first and the whole file reads as "the API is new" (R103), hiding the
    # fact that the old `fetch` really did try all five leagues and never
    # ask the site.
    if hasattr(external, "_SITE"):
        external._SITE = None
    if hasattr(external, "_ANNOUNCED"):
        external._ANNOUNCED = False


@pytest.fixture(autouse=True)
def _reset():
    """The probe memoises per process; tests must not inherit each other."""
    _clear()
    yield
    _clear()


def _urlopen(html=None, exc=None):
    def f(*a, **k):
        if exc is not None:
            raise exc
        return _Resp(html)
    return f


# --- the probe -------------------------------------------------------------

def test_holding_page_reads_as_down(monkeypatch):
    monkeypatch.setattr("urllib.request.urlopen", _urlopen(HOLDING))
    up, why = understat.site_is_up()
    assert up is False
    assert "holding page" in why
    assert "We will come back soon" in why


def test_embedded_data_reads_as_up(monkeypatch):
    monkeypatch.setattr("urllib.request.urlopen", _urlopen(SERVING))
    up, why = understat.site_is_up()
    assert up is True
    assert "embedded data" in why


def test_an_unreachable_site_is_an_answer_not_an_exception(monkeypatch):
    monkeypatch.setattr("urllib.request.urlopen",
                        _urlopen(exc=OSError("connection refused")))
    up, why = understat.site_is_up()
    assert up is False
    assert "unreachable" in why and "OSError" in why


def test_the_probe_reports_the_page_size(monkeypatch):
    """26,719 bytes is the fact M32 and O77 are both anchored on."""
    monkeypatch.setattr("urllib.request.urlopen", _urlopen(HOLDING))
    _, why = understat.site_is_up()
    assert f"({len(HOLDING)}B)" in why


# --- fetch, when the site is down -----------------------------------------

def _fake_soccerdata(monkeypatch, fail=True):
    calls = []

    class Understat:
        def __init__(self, leagues, seasons, **k):
            calls.append((leagues[0], seasons[0]))

        def read_player_season_stats(self):
            if fail:
                raise ValueError("Expecting value: line 1 column 1 (char 0)")
            return pd.DataFrame({"player": ["x"], "minutes": [900]})

    mod = types.ModuleType("soccerdata")
    mod.Understat = Understat
    monkeypatch.setitem(sys.modules, "soccerdata", mod)
    return calls


def test_a_down_site_is_probed_once_across_many_calls(monkeypatch):
    """THE REGRESSION. Twenty failures must ask the site once, not twenty."""
    _fake_soccerdata(monkeypatch)
    probes = []

    def probe(*a, **k):
        probes.append(1)
        return False, "holding page (26719B): 'We will come back soon'"

    monkeypatch.setattr(understat, "site_is_up", probe, raising=False)
    for code in ("2223", "2324", "2425", "2526"):
        assert external.fetch(code).empty
    assert len(probes) == 1


def test_a_down_site_stops_further_leagues(monkeypatch):
    """Nineteen more attempts cannot succeed and only lengthen the log."""
    calls = _fake_soccerdata(monkeypatch)
    monkeypatch.setattr(understat, "site_is_up",
                        lambda *a, **k: (False, "holding page (26719B): 'x'"),
                        raising=False)
    external.fetch("2223")
    assert len(calls) == 1, f"tried {len(calls)} leagues after the site read DOWN"


def test_the_outage_is_explained_once_then_summarised(monkeypatch, capsys):
    _fake_soccerdata(monkeypatch)
    monkeypatch.setattr(understat, "site_is_up",
                        lambda *a, **k: (False, "holding page (26719B): 'x'"),
                        raising=False)
    for code in ("2223", "2324"):
        external.fetch(code)
    out = capsys.readouterr().out
    assert out.count("NOT a scraper bug") == 1
    assert out.count("skipping") == 2
    assert "understat.com is DOWN" in out


# --- fetch, when the site is up -------------------------------------------

def test_a_serving_site_means_a_scraper_bug_and_does_not_short_circuit(
        monkeypatch, capsys):
    calls = _fake_soccerdata(monkeypatch)
    monkeypatch.setattr(understat, "site_is_up",
                        lambda *a, **k: (True, "page carries embedded data"),
                        raising=False)
    external.fetch("2223")
    out = capsys.readouterr().out
    assert "SCRAPER bug" in out
    assert len(calls) == len(external.LEAGUES), "must try every league"
    assert "is DOWN" not in out


def test_a_working_fetch_never_probes(monkeypatch):
    _fake_soccerdata(monkeypatch, fail=False)
    monkeypatch.setattr(understat, "site_is_up",
                        lambda *a, **k: pytest.fail("probed on a clean run"),
                        raising=False)
    assert not external.fetch("2223").empty


# --- the script keeps its entry point --------------------------------------

def test_pull_understat_still_exposes_site_is_up(monkeypatch):
    """It delegates now, but the name it has always called must still work."""
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "pull_understat", root / "pull_understat.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr("urllib.request.urlopen", _urlopen(HOLDING))
    up, why = mod.site_is_up()
    assert up is False and "holding page" in why
