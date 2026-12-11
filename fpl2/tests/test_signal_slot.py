"""
O73 -- `fpl2_xp.pkl` is a SLOT, and nothing recorded what was in it.

Three scripts write it, with the same schema but from DIFFERENT models:

    run_g4.py           the xG/xA attacking-target model
    run_g8.py           the external-priors model
    run_ceiling_gate.py the sustained-rate ceiling model

That is deliberate, not an accident -- run_ceiling_gate.py's own message says
"run_gate_g1.py can now run against the ceiling model". The slot exists so a
signal can be swapped in and G1 re-run against it.

The defect is that G1, G2 and run_simple_gate read whichever ran last and
print a verdict without saying WHICH MODEL they judged. G1 is the gate that
decides whether the rebuilt model replaces legacy; "G1 FAIL" means nothing
without the name of the signal that failed.

Fixed by stamping the slot with its producer (a sidecar, so the pickle format
is unchanged) and making every consumer print it.

These fail against the unstamped code.
"""
from __future__ import annotations

import json
import pathlib

import pytest

from fpl2 import config as C

REPO = pathlib.Path(__file__).resolve().parents[2]
SLOT = "fpl2_xp.pkl"
PRODUCERS = ["run_g4.py", "run_g8.py", "run_ceiling_gate.py"]
CONSUMERS = ["run_gate_g1.py", "run_gate_g2.py", "run_simple_gate.py"]


class TestStampRoundTrip:
    def test_stamp_then_read_back(self, tmp_path):
        p = tmp_path / "sig.pkl"
        p.write_bytes(b"x")
        C.stamp(p, "run_g4.py")
        assert C.provenance(p)["produced_by"] == "run_g4.py"

    def test_unstamped_file_reports_none(self, tmp_path):
        p = tmp_path / "bare.pkl"
        p.write_bytes(b"x")
        assert C.provenance(p) is None

    def test_restamping_overwrites(self, tmp_path):
        p = tmp_path / "sig.pkl"
        p.write_bytes(b"x")
        C.stamp(p, "run_g4.py")
        C.stamp(p, "run_ceiling_gate.py")
        assert C.provenance(p)["produced_by"] == "run_ceiling_gate.py"

    def test_stamp_records_when(self, tmp_path):
        p = tmp_path / "sig.pkl"
        p.write_bytes(b"x")
        C.stamp(p, "run_g8.py")
        assert "written" in C.provenance(p)


class TestEveryProducerStamps:
    @pytest.mark.parametrize("name", PRODUCERS)
    def test_producer_stamps_the_slot(self, name):
        t = (REPO / "fpl2" / name).read_text()
        assert SLOT in t, f"{name} no longer writes the slot; re-point this test"
        assert "C.stamp(" in t, \
            f"{name} writes {SLOT} without recording that it did"


class TestEveryConsumerReportsIt:
    @pytest.mark.parametrize("name", CONSUMERS)
    def test_consumer_prints_provenance(self, name):
        t = (REPO / "fpl2" / name).read_text()
        # `describe` is the public one-line reporter; it calls `provenance`.
        assert ("C.describe(" in t or "C.provenance(" in t), \
            f"{name} judges the slot without saying which model is in it"


class TestTheLiveSlotIsStamped:
    def test_present_slot_carries_provenance(self):
        p = C.cache(SLOT)
        if not p.exists():
            pytest.skip("slot absent")
        assert C.provenance(p) is not None, \
            f"{p} exists but nothing records which model wrote it"
