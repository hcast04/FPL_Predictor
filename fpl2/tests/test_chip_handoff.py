"""
O91 -- the chip decision must be an artefact, not a line of terminal output.

O85's fourth and last site. `run_live_chip.py` computed `decision` and printed
it; `fpl2_live_chip_out.pkl` carries the FORECAST FRAME, not the chip call, so
nothing joined this script's answer to `plan_gw.py` -- which must know it,
because a chip changes what scores (O89). The join was a human reading two
terminal outputs, and O85 recorded that as the root of its first site.

The decision is now stamped to `C.chip_archive(decide_gw)`, keyed by THE WEEK
IT DECIDED for the same reason as the projection archive (O76): a chip call
for GW17 is not a chip call for GW18, and a consumer that cannot tell the
difference will act on a stale one silently.

These tests cover the CONSUMER, which is where the damage would be. Every path
that declines to use a stamped decision must say which one it took: a stale
file, a corrupt file and a policy that said "play nothing" are three different
facts, and treating the first as the third is exactly how a chip week gets
priced as a chipless one.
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


def _planner():
    spec = importlib.util.spec_from_file_location("plan_gw", ROOT / "plan_gw.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P = _planner()
GW = 18


def write(tmp_path, decision, decide_gw=GW, stamp=True, raw=None):
    p = tmp_path / f"fpl2_live_chip_gw{decide_gw}.json"
    if raw is not None:
        p.write_text(raw)
    else:
        p.write_text(json.dumps({"decide_gw": decide_gw, "decision": decision,
                                 "available": ["3xc", "freehit"],
                                 "played": ["bboost", "wildcard"],
                                 "information_through": decide_gw - 1}))
    if stamp:
        C.stamp(p, "run_live_chip.py")
    return p


# --------------------------------------------------------------------------
# the archive path -- keyed by the week it decided
# --------------------------------------------------------------------------

def test_the_archive_is_keyed_by_the_week_it_decided():
    assert C.chip_archive(18).name == "fpl2_live_chip_gw18.json"
    assert C.chip_archive(18) != C.chip_archive(17)


def test_the_archive_directory_is_inside_the_project_cache():
    assert C.CHIP_ARCHIVE.parent == C.CACHE
    assert C.chip_archive(18).parent == C.CHIP_ARCHIVE


# --------------------------------------------------------------------------
# reading a stamped decision
# --------------------------------------------------------------------------

def test_a_stamped_decision_is_used(tmp_path):
    chip, note = P.chip_from_policy(write(tmp_path, "bboost"), GW)
    assert chip == "bboost"
    assert "chip policy" in note and "run_live_chip.py" in note


@pytest.mark.parametrize("dec", ["bboost", "3xc", "freehit", "wildcard"])
def test_every_real_chip_round_trips(tmp_path, dec):
    assert P.chip_from_policy(write(tmp_path, dec), GW)[0] == dec


def test_play_nothing_is_not_the_same_as_no_file(tmp_path):
    """Both yield None, and the two notes must be distinguishable -- one says
    the policy was asked and declined, the other that it was never asked."""
    decided, note_decided = P.chip_from_policy(write(tmp_path, None), GW)
    missing, note_missing = P.chip_from_policy(tmp_path / "absent.json", GW)
    assert decided is None and missing is None
    assert "PLAY NOTHING" in note_decided
    assert "no chip decision stamped" in note_missing
    assert note_decided != note_missing


# --------------------------------------------------------------------------
# THE defect this guards: a decision for another week
# --------------------------------------------------------------------------

def test_a_decision_for_another_week_is_refused_and_named(tmp_path):
    """O76. The file is readable, stamped and valid -- and about GW17."""
    p = write(tmp_path, "bboost", decide_gw=17)
    chip, note = P.chip_from_policy(p, GW)
    assert chip is None
    assert "decides GW17" in note and "not GW18" in note
    assert "IGNORED" in note


def test_a_missing_week_key_is_refused_rather_than_assumed(tmp_path):
    p = tmp_path / "fpl2_live_chip_gw18.json"
    p.write_text(json.dumps({"decision": "bboost"}))
    chip, note = P.chip_from_policy(p, GW)
    assert chip is None and "IGNORED" in note


# --------------------------------------------------------------------------
# broken input is reported, never silently treated as "no chip"
# --------------------------------------------------------------------------

def test_a_corrupt_file_is_reported(tmp_path):
    chip, note = P.chip_from_policy(write(tmp_path, None, raw="{not json"), GW)
    assert chip is None
    assert "unreadable" in note and "IGNORED" in note


def test_a_decision_naming_something_that_is_not_a_chip_is_refused(tmp_path):
    chip, note = P.chip_from_policy(write(tmp_path, "benchboost"), GW)
    assert chip is None
    assert "not a chip" in note and "IGNORED" in note


def test_an_unstamped_file_is_still_read_but_says_the_producer_is_unknown(
        tmp_path):
    """Presence is not provenance (O73/R95). The decision is usable; the note
    must not claim a producer that was never recorded."""
    chip, note = P.chip_from_policy(write(tmp_path, "3xc", stamp=False), GW)
    assert chip == "3xc"
    assert "unknown script" in note


# --------------------------------------------------------------------------
# precedence: what you typed beats what the policy stamped
# --------------------------------------------------------------------------

def test_the_environment_wins_over_the_stamp(tmp_path):
    p = write(tmp_path, "bboost")
    chip, note = P.resolve_chip("3xc", GW, p)
    assert chip == "3xc"
    assert "yours" in note and "policy said bboost" in note


def test_agreeing_with_the_stamp_does_not_raise_a_disagreement(tmp_path):
    chip, note = P.resolve_chip("bboost", GW, write(tmp_path, "bboost"))
    assert chip == "bboost"
    assert "NOTE" not in note


def test_none_means_none_and_says_what_it_overruled(tmp_path):
    """Unsetting the variable defers to the stamp; FPL_CHIP=none overrules it.
    Those are different intentions and must not collapse into one."""
    p = write(tmp_path, "bboost")
    chip, note = P.resolve_chip("none", GW, p)
    assert chip is None
    assert "NO CHIP by request" in note and "bboost" in note


def test_none_with_nothing_stamped_is_still_explicit(tmp_path):
    chip, note = P.resolve_chip("none", GW, tmp_path / "absent.json")
    assert chip is None
    assert "by request" in note


def test_an_unset_variable_defers_to_the_stamp(tmp_path):
    assert P.resolve_chip(None, GW, write(tmp_path, "bboost"))[0] == "bboost"


def test_an_unset_variable_with_nothing_stamped_is_no_chip(tmp_path):
    chip, note = P.resolve_chip(None, GW, tmp_path / "absent.json")
    assert chip is None
    assert "run run_live_chip.py" in note


def test_every_resolution_carries_a_sentence(tmp_path):
    """R111. A chip that arrives from a FILE instead of a human makes saying
    so more important, not less, because nobody typed it."""
    cases = [(None, write(tmp_path, "bboost")), (None, tmp_path / "gone.json"),
             ("3xc", write(tmp_path, "bboost")), ("none", tmp_path / "g2.json")]
    for env, path in cases:
        _, note = P.resolve_chip(env, GW, path)
        assert note and len(note) > 10


# --------------------------------------------------------------------------
# "none" is a legal value of the variable, and only there
# --------------------------------------------------------------------------

def test_none_is_accepted_by_the_validator():
    assert P.check_chip("none") is None
    assert P.check_chip(None) is None


def test_a_misspelling_still_stops_the_run():
    with pytest.raises(SystemExit):
        P.check_chip("nochip")
