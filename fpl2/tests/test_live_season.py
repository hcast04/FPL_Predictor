"""
O65 -- rebuilding the panel from source silently destroys the live season.

`data.load_raw()` reads the historical CSV, which ends at the last COMPLETE
season. The season in progress reaches the panel only through the FPL API
cache. So `build_panel(load_raw(...))` returns a panel that looks complete,
passes every sanity check, and ends in May.

It cost 9,267 rows of 2026-27 during the M40 fix. It was caught only because
the row delta was -9,579 where M40 predicted -322; had the two numbers been
closer, a panel missing the live season would have been written to the shared
cache and every downstream run would have silently used it.

The guard is on the WRITE, not the build: historical-only panels are a
legitimate thing to construct (reproducing an old result), but writing one
over the shared cache never is.

These tests fail against the unfixed `data.py`.
"""
from __future__ import annotations

import pandas as pd
import pytest

from fpl2 import config as C, data


class TestTheCanonicalLoaderExists:
    """37 call sites hand-roll `concat([load_raw(), live])`. One should not."""

    def test_load_raw_live_is_public(self):
        assert hasattr(data, "load_raw_live")

    def test_it_includes_the_live_season(self):
        base = data.load_raw()
        both = data.load_raw_live()
        assert set(base["season"]).issubset(set(both["season"]))
        assert len(both) > len(base)

    def test_the_live_season_is_the_newest(self):
        both = data.load_raw_live()
        assert max(both["season"]) == data.live_season()

    def test_live_season_is_absent_from_the_historical_csv(self):
        """The whole point: load_raw alone cannot see it."""
        assert data.live_season() not in set(data.load_raw()["season"])


class TestWriteRefusesToTruncate:
    def test_writing_a_panel_without_the_live_season_raises(self, tmp_path):
        hist = data.build_panel(data.load_raw())
        with pytest.raises(ValueError, match="live season"):
            data.write_panel(hist, path=tmp_path / "p.pkl")

    def test_the_refusal_names_what_is_missing(self, tmp_path):
        hist = data.build_panel(data.load_raw())
        with pytest.raises(ValueError) as e:
            data.write_panel(hist, path=tmp_path / "p.pkl")
        assert data.live_season() in str(e.value)

    def test_a_complete_panel_writes(self, tmp_path):
        full = data.build_panel(data.load_raw_live())
        out = tmp_path / "p.pkl"
        data.write_panel(full, path=out)
        assert out.exists()
        assert data.live_season() in set(pd.read_pickle(out)["season"])

    def test_the_override_is_explicit_and_works(self, tmp_path):
        """Deliberately writing a historical-only panel must be possible."""
        hist = data.build_panel(data.load_raw())
        out = tmp_path / "p.pkl"
        data.write_panel(hist, path=out, allow_incomplete=True)
        assert out.exists()


class TestTheSharedCacheIsIntact:
    def test_the_live_panel_on_disk_has_the_live_season(self):
        p = pd.read_pickle(C.cache("fpl2_panel_us.pkl"))
        assert data.live_season() in set(p["season"]), \
            "the shared panel cache has been truncated -- rebuild it"


class TestItPicksTheRightFile:
    """
    The tests above all passed while `load_raw_live` loaded the WRONG frame.

    The first `_live_cache_path` globbed `fpl2_live*.pkl` and took the last
    alphabetically -- which is `fpl2_live_proj.pkl`, not `fpl2_live2627.pkl`.
    It returned 115,976 rows instead of 122,527, and `live_season()` still
    said "2026-27" because the wrong file carries that season too. Every
    assertion above was satisfied by a broken function.

    These are the tests that can tell the two apart.
    """

    def test_the_chosen_file_is_a_season_cache(self):
        p = data._live_cache_path()
        assert p is not None
        assert data._LIVE_RE.match(p.name), \
            f"{p.name} is not a fpl2_live<YYYY>.pkl season cache"

    def test_the_neighbours_are_not_matched(self):
        for name in ("fpl2_live_proj.pkl", "fpl2_live_chip_out.pkl",
                     "fpl2_live_fixtures.pkl"):
            assert not data._LIVE_RE.match(name), f"{name} must not match"

    def test_it_equals_the_hand_rolled_concat_it_replaces(self):
        """
        The decisive one. `load_raw_live()` must be indistinguishable from the
        two lines it was extracted from, or it is not a refactor.
        """
        import pandas as pd
        mine = data.load_raw_live()
        theirs = pd.concat(
            [data.load_raw(), pd.read_pickle(C.cache("fpl2_live2627.pkl"))],
            ignore_index=True)
        assert mine.shape == theirs.shape, f"{mine.shape} != {theirs.shape}"
        for c in mine.columns:
            assert c in theirs.columns
            a = mine[c].astype(str).reset_index(drop=True)
            b = theirs[c].astype(str).reset_index(drop=True)
            assert a.equals(b), f"column {c!r} differs"
