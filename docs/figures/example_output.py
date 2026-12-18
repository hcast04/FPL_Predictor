#!/usr/bin/env python3
"""
Print the README's "example output" tables from the live projection cache.

Presentation only. Reads `data/cache/fpl2_live_proj.pkl`, the ex-ante forecast
written by `fpl2/run_live_project.py`, and runs the project's own optimiser on
it unchanged. Nothing is fitted here.

    .venv/bin/python docs/figures/example_output.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "fpl2"))
from fpl2 import config as C, optimise  # noqa: E402

PROJ = ROOT / "data" / "cache" / "fpl2_live_proj.pkl"
POS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD", "GK": "GK", "DEF": "DEF",
       "MID": "MID", "FWD": "FWD", "GKP": "GK"}


def main() -> None:
    if not PROJ.exists():
        raise SystemExit("missing data/cache/fpl2_live_proj.pkl -- run "
                         "fpl2/run_live_project.py first")
    meta = json.loads(PROJ.with_suffix(".pkl.meta.json").read_text())
    p = pd.read_pickle(PROJ)
    gw = meta["decides"]
    w = p[p["gameweek"].eq(gw)].copy()
    w["pos"] = w["position"].map(POS).fillna(w["position"].astype(str))

    print(f"projection written {meta['written']}, information through "
          f"GW{meta['information_through']}, decides GW{gw}\n")

    top = w.sort_values("xp", ascending=False).head(10)
    print("| Player | Pos | Price | P(start) | Exp. minutes | Goals/90 | "
          "Team clean sheet | xP |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in top.itertuples():
        print(f"| {r.player_name} | {r.pos} | £{r.cost:.1f}m | {r.p_start:.2f} | "
              f"{r.expected_minutes:.0f} | {r.pred_goals_per90:.2f} | "
              f"{r.clean_sheet_prob:.2f} | {r.xp:.2f} |")

    pool = w[w["cost"].gt(0)].copy()
    sq = optimise.optimise_squad(pool, "xp", budget=C.BUDGET)
    xi = optimise.best_xi(sq, "xp")
    cap = optimise.pick_captain(xi, "xp")
    bench = sq[~sq[C.PLAYER_KEY].isin(xi[C.PLAYER_KEY])].sort_values(
        "xp", ascending=False)
    order = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}
    xi = xi.assign(o=xi["pos"].map(order)).sort_values(["o", "xp"],
                                                       ascending=[True, False])
    shape = "-".join(str((xi["pos"] == k).sum()) for k in ("DEF", "MID", "FWD"))
    print(f"\nSquad for GW{gw} alone, £{sq['cost'].sum():.1f}m of £{C.BUDGET:.0f}m, "
          f"formation {shape}, XI xP {xi['xp'].sum():.1f} "
          f"(+{cap['xp']:.1f} armband)\n")
    print("XI: " + ", ".join(
        f"{r.player_name}{' (C)' if r.player_code == cap['player_code'] else ''}"
        for r in xi.itertuples()))
    print("Bench: " + ", ".join(bench["player_name"]))


if __name__ == "__main__":
    main()
