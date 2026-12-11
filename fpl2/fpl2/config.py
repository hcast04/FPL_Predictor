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


# Scratch for intermediate experiment artefacts (O68).
#
# The 15 bakeoff-family scripts defaulted this to `/tmp/bakeoff`, which /tmp
# clears on reboot, and NOTHING in the repo ever created the directory -- so
# on a fresh machine the first write into it failed. Same reasoning as CACHE
# above: everything belonging to this project belongs inside it. The BAKE_DIR
# escape hatch is kept, and is now documented by existing.
SCRATCH = Path(os.environ.get("BAKE_DIR") or (DATA / "scratch"))
SCRATCH.mkdir(parents=True, exist_ok=True)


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
