"""
O72 -- a present-but-EMPTY artefact defeats C.require.

`run_g9.py`'s understat_frame built the priors, and on failure did this:

    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out.to_pickle(UNDERSTAT_CACHE)          # writes the EMPTY frame

understat.com serves one "We will come back soon" page during an outage
(M32), so every season fails, `frames` is empty, and a (0,0) DataFrame is
written to a cache FIVE scripts consume. The next run then takes the
`UNDERSTAT_CACHE.exists()` branch and returns that empty frame forever.

This is the failure mode O69's `C.require` does NOT catch: it checks
existence, not validity. An absent artefact raises a useful error naming its
producer; an empty one sails straight through the guard.

Observed 2026-12-11: the cache was written at 321 bytes, shape (0, 0).

These fail against the unfixed producer.
"""
from __future__ import annotations

import pathlib
import re

import pandas as pd
import pytest

from fpl2 import config as C

REPO = pathlib.Path(__file__).resolve().parents[2]
G9 = REPO / "fpl2" / "run_g9.py"


class TestTheProducerRefusesToWriteNothing:
    def test_g9_does_not_pickle_an_unchecked_frame(self):
        """The write must be guarded by an emptiness check."""
        t = G9.read_text()
        m = re.search(r"out\.to_pickle\(UNDERSTAT_CACHE\)", t)
        assert m, "the cache write moved; re-point this test"
        before = t[:m.start()]
        # the guard must sit between building `out` and writing it
        tail = before[before.rindex("out = pd.concat"):]
        assert "out.empty" in tail, \
            "run_g9.py writes the priors cache without checking it is non-empty"

    def test_the_refusal_names_the_outage_and_the_guard_gap(self):
        t = G9.read_text()
        assert "understat.com" in t and "O72" in t, \
            "the error must say the source is down and why an empty file is worse"


class TestRequireDocumentsItsLimit:
    """
    C.require cannot catch this, and must say so -- otherwise the next person
    reads a require()-guarded read as safe.
    """

    def test_require_docstring_states_it_checks_presence_only(self):
        doc = C.require.__doc__ or ""
        assert "O72" in doc, "C.require must document that it checks presence, not validity"

    def test_require_still_passes_an_empty_artefact(self, tmp_path):
        """Documents the actual behaviour: existence is all it checks."""
        p = tmp_path / "empty.pkl"
        pd.DataFrame().to_pickle(p)
        assert C.require(p, produced_by="whatever") == p   # passes, by design


class TestNoEmptyUnderstatCacheIsPresent:
    def test_cache_absent_or_non_empty(self):
        p = C.cache("fpl2_ext_understat.pkl")
        if p.exists():
            assert not pd.read_pickle(p).empty, \
                f"{p} is present but EMPTY -- delete it; it poisons 5 consumers"
