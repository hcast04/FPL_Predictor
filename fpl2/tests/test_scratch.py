"""
O68 -- intermediate artefacts live in /tmp, and nothing creates the directory.

The 15 bakeoff-family scripts default their scratch to `/tmp/bakeoff`:

    SCRATCH = Path(os.environ.get("BAKE_DIR", "/tmp/bakeoff"))

`/tmp` is cleared on reboot and NOTHING in the repo ever calls
`SCRATCH.mkdir(...)`, so on a fresh machine the first write into it fails.
The `BAKE_DIR` escape hatch exists but is documented nowhere.

Same reasoning that moved CACHE out of $HOME in 2026-10-29: everything
belonging to this project belongs inside it.

These fail against the unfixed config.
"""
from __future__ import annotations

import os
import re
import pathlib

import pytest

from fpl2 import config as C

REPO = pathlib.Path(__file__).resolve().parents[2]


class TestScratchIsDurable:
    def test_scratch_exists(self):
        assert C.SCRATCH.is_dir()

    def test_scratch_is_inside_the_project(self):
        assert C.ROOT in C.SCRATCH.parents, f"{C.SCRATCH} is outside the project"

    def test_scratch_is_not_in_tmp(self):
        assert not str(C.SCRATCH).startswith("/tmp"), \
            "/tmp is cleared on reboot -- that is the whole defect"

    def test_bake_dir_still_overrides(self, monkeypatch, tmp_path):
        """The escape hatch must survive the fix."""
        monkeypatch.setenv("BAKE_DIR", str(tmp_path / "elsewhere"))
        import importlib
        cfg = importlib.reload(C)
        try:
            assert cfg.SCRATCH == tmp_path / "elsewhere"
            assert cfg.SCRATCH.is_dir()
        finally:
            monkeypatch.delenv("BAKE_DIR", raising=False)
            importlib.reload(C)


class TestRequireNamesTheProducer:
    """
    A bare FileNotFoundError on a pickle says nothing about which script
    makes it. The producer-first ordering is implicit and undocumented (O68).
    """

    def test_missing_artefact_names_its_producer(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="run_g9.py"):
            C.require(tmp_path / "absent.pkl", produced_by="run_g9.py")

    def test_present_artefact_is_returned(self, tmp_path):
        p = tmp_path / "there.pkl"
        p.write_bytes(b"x")
        assert C.require(p, produced_by="whatever") == p


class TestNoScriptStillDefaultsToTmp:
    """The regression guard: this is what actually broke."""

    def test_no_bakeoff_default_in_tmp(self):
        bad = [f.name for f in sorted((REPO / "fpl2").glob("*.py"))
               if re.search(r'BAKE_DIR[^)]*"/tmp/', f.read_text())]
        assert bad == [], f"still defaulting scratch to /tmp: {bad}"

    def test_no_script_reads_the_live_cache_from_tmp(self):
        """O67's guard, kept here so the whole /tmp family is covered."""
        bad = [f.name for f in sorted((REPO / "fpl2").glob("*.py"))
               if "/tmp/fpl2_live" in f.read_text()]
        assert bad == [], f"still reading the live cache from /tmp: {bad}"


class TestTheWholeTmpFamilyIsGone:
    """
    18 intermediate artefacts lived under /tmp. Only one of them existed when
    this was found; the rest had been cleared by a reboot, taking the captain,
    g8/g9, gate and noise-floor families with them.
    """

    def test_no_script_references_a_tmp_fpl2_artefact(self):
        bad = {f.name: re.findall(r'"/tmp/fpl2_[^"]*"', f.read_text())
               for f in sorted((REPO / "fpl2").glob("*.py"))}
        bad = {k: v for k, v in bad.items() if v}
        assert bad == {}, f"still under /tmp: {bad}"

    def test_artefacts_resolve_inside_the_project(self):
        assert C.ROOT in C.cache("anything.pkl").parents


class TestConsumersNameTheirProducer:
    """
    `run_captain_squad.py` needs a pickle only `run_captain_floor.py` writes.
    Without `require()` that is a bare FileNotFoundError on a path.
    """

    CONSUMERS = ["run_captain_squad.py", "run_captain_control.py",
                 "run_captain_rules.py", "run_ceiling_minperiods.py",
                 "run_ceiling_gate.py", "run_g9_xi.py", "run_g9_sim.py",
                 "run_g9_detail.py"]

    @pytest.mark.parametrize("name", CONSUMERS)
    def test_consumer_uses_require(self, name):
        t = (REPO / "fpl2" / name).read_text()
        assert "C.require(" in t, f"{name} reads a produced artefact unguarded"

    def test_the_producer_does_not_require_its_own_output(self):
        """run_captain_floor.py MAKES the forecasts -- it must rebuild, not raise."""
        t = (REPO / "fpl2" / "run_captain_floor.py").read_text()
        assert "if FC.exists():" in t
        assert 'C.require(FC' not in t
