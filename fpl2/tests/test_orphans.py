"""
O69 -- two artefacts that NOTHING in the repo produces.

`run_g4.py` and `run_gate_g2.py` both open `fpl2_features.pkl` and
`fpl2_featnames.pkl`. No script writes either. They were an ad-hoc command in
some past session, and when /tmp was cleared both scripts became unrunnable --
no producer-first ordering fixes that, because there is no producer.

They are not a missing cache. They are `features.build(panel, tf)`, which is
called 64 times elsewhere in the repo. The recipe below is INFERRED from how
the frame is consumed, not recovered, so these scripts may not reproduce the
figures recorded before the artefact was lost. That caveat is the point of
the test asserting the inference is written down.

These fail against the unfixed scripts.
"""
from __future__ import annotations

import pathlib
import re

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
ORPHANED = ["run_g4.py", "run_gate_g2.py"]


class TestTheyBuildWhatTheyNeed:
    @pytest.mark.parametrize("name", ORPHANED)
    def test_does_not_read_an_unproduced_artefact_blind(self, name):
        """
        A direct read is the defect. Mentioning the filename in a comment is
        not -- the exists() guard now lives inside `features.build_cached`,
        which is where it belongs.
        """
        t = (REPO / "fpl2" / name).read_text()
        for art in ("fpl2_features.pkl", "fpl2_featnames.pkl"):
            for form in (f'read_pickle(C.cache("{art}"))',
                         f'open(C.cache("{art}")',
                         f'read_pickle("/tmp/{art}")',
                         f'open("/tmp/{art}"'):
                assert form not in t, \
                    f"{name} reads {art} directly; it has no producer"

    @pytest.mark.parametrize("name", ORPHANED)
    def test_can_build_the_features_itself(self, name):
        t = (REPO / "fpl2" / name).read_text()
        assert ("features.build_cached(" in t or "features.build(" in t), \
            f"{name} must be able to build the frame nothing else produces"

    @pytest.mark.parametrize("name", ORPHANED)
    def test_the_inference_is_documented(self, name):
        """
        The recipe is a guess. If that is not written down, someone will read
        a figure from these scripts as comparable to the recorded ones.
        """
        t = (REPO / "fpl2" / name).read_text()
        assert "O69" in t and "INFERRED" in t.upper()


class TestTheOrderingIsNamed:
    def test_gate_g2_names_its_xp_producer(self):
        """run_g4.py writes fpl2_xp.pkl; run_gate_g2.py consumes it."""
        t = (REPO / "fpl2" / "run_gate_g2.py").read_text()
        assert "C.require(" in t
        assert "run_g4.py" in t


class TestMessagesDoNotLieAboutPaths:
    """O68 moved these artefacts; two print statements still said /tmp."""

    def test_no_script_announces_a_tmp_destination(self):
        bad = {}
        for f in sorted((REPO / "fpl2").glob("*.py")):
            hits = re.findall(r'print\([^)]*/tmp/fpl2_[^)]*\)', f.read_text())
            if hits:
                bad[f.name] = hits
        assert bad == {}, f"messages still naming /tmp: {bad}"
