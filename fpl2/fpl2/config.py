"""Constants and paths. Nothing here depends on anything else in the package."""
from __future__ import annotations
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]      # the FPL project root
DATA = ROOT / "data"
HISTORICAL = DATA / "historical_fpl.csv.gz"
ARCHIVE = DATA / "online_forecast_archive_v1.json.gz"
FOLD_CACHE = DATA / "walk_forward_fold_cache_base_v2_4_0"

# Working caches: fitted panels, live forecasts, experiment outputs.
#
# These lived in $HOME as `~/fpl2_*.pkl` until 2026-10-29 -- 51 files and
# 505 MB sprayed across the home directory, plus a 223 MB `~/soccerdata`.
# Everything belonging to this project belongs INSIDE this project.
CACHE = DATA / "cache"
CACHE.mkdir(parents=True, exist_ok=True)


def cache(name: str):
    """Path to a working cache file, creating the directory on first use."""
    return CACHE / name


# Per-gameweek archive of live forecasts (O76).
#
# `run_live_project.py` writes ONE slot, `fpl2_live_proj.pkl`, and overwrites
# it every week. S76 scores a finished gameweek against the forecast that was
# on disk before its deadline -- so the moment the planner is rebuilt for the
# next week, the previous week's ex-ante forecast is gone.
#
# It cannot be reconstructed afterwards. The features are strictly lagged, so
# THEY could be rewound, but the fitted model, the published fixture list and
# the availability flags have all moved on, and `_strength_as_of` rewinds
# opponent strength and nothing else. GW15 2026-27 survived only because a
# backup had been taken by hand before the GW16 rebuild.
PROJ_ARCHIVE = CACHE / "proj_archive"


def proj_archive(decide_gw: int):
    """
    The forecast made for `decide_gw`, keyed by THE WEEK IT DECIDED.

    Not by the weeks it covers. A projection built to decide GW16 holds
    GW16-19, but its GW17 rows are a three-week-ahead guess; the ex-ante GW17
    forecast is the one built when GW17 was `is_next`, which is a different
    file. Reviewing GW17 against GW16's archive would score a forecast nobody
    ever acted on, and would do it silently.
    """
    PROJ_ARCHIVE.mkdir(parents=True, exist_ok=True)
    return PROJ_ARCHIVE / f"fpl2_live_proj_gw{int(decide_gw)}.pkl"


# Per-gameweek archive of CHIP DECISIONS (O91).
#
# `run_live_chip.py` computed `decision` and printed it. It was never written
# anywhere, so the only thing carrying "policy says: bboost" to `plan_gw.py`
# -- which must know it, because a chip changes what scores (O89) -- was a
# human reading two terminal outputs. O85 recorded that as the root of its
# first site and it outlived three fixes.
#
# Keyed by THE WEEK IT DECIDED, for the same reason as `proj_archive`: a chip
# decision for GW17 is not a chip decision for GW18, and a consumer that
# cannot tell the difference will act on a stale one silently.
CHIP_ARCHIVE = CACHE / "chip_archive"


def chip_archive(decide_gw: int):
    """The chip decision made for `decide_gw`, keyed by the week it decided."""
    CHIP_ARCHIVE.mkdir(parents=True, exist_ok=True)
    return CHIP_ARCHIVE / f"fpl2_live_chip_gw{int(decide_gw)}.json"


# Scratch for intermediate experiment artefacts (O68).
#
# The 15 bakeoff-family scripts defaulted this to `/tmp/bakeoff`, which /tmp
# clears on reboot, and NOTHING in the repo ever created the directory -- so
# on a fresh machine the first write into it failed. Same reasoning as CACHE
# above: everything belonging to this project belongs inside it. The BAKE_DIR
# escape hatch is kept, and is now documented by existing.
SCRATCH = Path(os.environ.get("BAKE_DIR") or (DATA / "scratch"))
SCRATCH.mkdir(parents=True, exist_ok=True)


def stamp(path, produced_by: str, **facts):
    """
    Record which script wrote `path` (O73), plus any facts it wants to carry.

    `fpl2_xp.pkl` is a SLOT, not an artefact: `run_g4.py`, `run_g8.py` and
    `run_ceiling_gate.py` all write it, with the same schema but from
    different models, so that `run_gate_g1.py` can be re-run against
    whichever signal you want to test. That is deliberate.

    What was missing is any record of WHICH signal is in there. "G1 FAIL"
    means nothing without the name of the model that failed.

    Written as a sidecar so the pickle format is untouched and old readers
    keep working.

    `**facts` (O74) is for anything else a CONSUMER would otherwise have to
    infer from a sibling file. `plan_gw.py` printed "from GW14 information"
    while running on a GW15 forecast, because it read the gameweek off the
    stale chip pickle -- a different artefact that it never used for the
    number it was labelling. A fact that describes an artefact belongs ON
    that artefact, not on whatever else happens to be in the cache.

    Keys must be JSON-serialisable and must not collide with `produced_by`
    or `written`.
    """
    import json
    from datetime import datetime, timezone

    clash = {"produced_by", "written"} & set(facts)
    if clash:
        raise ValueError(
            f"stamp() facts may not overwrite {sorted(clash)}; those are the "
            f"sidecar's own fields (O74)."
        )
    path = Path(path)
    meta = path.with_name(path.name + ".meta.json")
    meta.write_text(json.dumps(
        {"produced_by": produced_by,
         "written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         **facts},
        indent=2) + "\n")


def provenance(path):
    """Who wrote `path`, or None if it is unstamped. See `stamp` (O73)."""
    import json

    meta = Path(path).with_name(Path(path).name + ".meta.json")
    if not meta.exists():
        return None
    try:
        return json.loads(meta.read_text())
    except (ValueError, OSError):
        return None


def describe(path) -> str:
    """One line naming the model in a slot, for a consumer to print (O73)."""
    p = provenance(path)
    if p is None:
        return (f"{Path(path).name}: producer UNKNOWN -- nothing recorded "
                f"which model wrote it (O73)")
    return (f"{Path(path).name}: written by {p['produced_by']} "
            f"at {p.get('written', '?')}")


def require(path, produced_by: str):
    """
    Return `path`, or raise a FileNotFoundError that NAMES its producer.

    Intermediate artefacts have an implicit producer-first ordering that
    nothing documents (O68): `run_captain_squad.py` needs a forecast pickle
    that only `run_captain_floor.py` writes, and the bare FileNotFoundError
    you get without this says nothing about which script to run.

    LIMIT (O72): this checks PRESENCE, not validity. A present-but-empty
    artefact passes straight through -- `run_g9.py` once wrote a (0, 0)
    priors frame during an understat outage and five consumers would have
    read it as real. Validity is the PRODUCER's job: refuse to write
    nothing, rather than hoping the consumer notices.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"{p} is missing. It is produced by `{produced_by}` -- run that "
            f"first. (Intermediate artefacts are producer-first; see O68.)"
        )
    return p


# `soccerdata` writes its scrape cache to ~/soccerdata unless SOCCERDATA_DIR
# says otherwise, which put 223 MB of this project's FBref and Understat
# pages in the home directory alongside a second copy already inside `data/`.
# Setting it at import time keeps every collector pointed into the project.
SOCCERDATA_DIR = DATA / "soccerdata_cache"
os.environ.setdefault("SOCCERDATA_DIR", str(SOCCERDATA_DIR))

# --- FPL rules. These are the game, not choices. ---------------------------
SQUAD_QUOTA = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}
XI_BOUNDS = {"GK": (1, 1), "DEF": (3, 5), "MID": (2, 5), "FWD": (1, 3)}
SQUAD_SIZE = 15
XI_SIZE = 11
MAX_PER_CLUB = 3
BUDGET = 100.0            # GBP millions
POSITIONS = ("GK", "DEF", "MID", "FWD")
HIT_COST = 4              # points per transfer beyond the free allowance
MAX_BANKED_TRANSFERS = 5

# --- evaluation --------------------------------------------------------------
HOLDOUT_SEASONS = ("2023-24", "2024-25", "2025-26")
MIN_PLAYERS_PER_GAMEWEEK = 50   # below this a gameweek is unusable

# The join key. web_name is NOT unique ("Palmer" is two different players).
PLAYER_KEY = "player_code"
