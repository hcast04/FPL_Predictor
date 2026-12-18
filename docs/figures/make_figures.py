#!/usr/bin/env python3
"""
Regenerate the three figures used in the root README.

Presentation only: nothing here fits a model or changes a result.

    .venv/bin/python docs/figures/make_figures.py

Where each number comes from:

  chip_value_by_season.png   data/cache/fpl2_chips10.pkl, written by
                             fpl2/run_chips10.py (ledger S50). Statistics are
                             recomputed here with fpl2.verify.clustered, the
                             project's single implementation.
  rebuilt_vs_legacy.png      data/cache/fpl2_gate_g1.csv (fpl2/run_gate_g1.py)
                             and data/cache/fpl2_noise_floor.csv
                             (fpl2/run_noise_floor.py). Ledger G1b.
  model_bakeoff.png          TRANSCRIBED from the ledger's S52 table. The
                             per-arm fits lived in a scratch directory that was
                             later cleared (ledger O68/O71), so this one cannot
                             be recomputed from a cache. Intervals are rebuilt
                             from the recorded mean and season-clustered t:
                             se = mean / t, CI = mean +/- t(0.975, 7) * se.

data/cache is not tracked (it is ~500 MB of regenerable artefacts), so on a
fresh clone the first two figures need their producer scripts run first. The
script says which file is missing rather than drawing a partial figure.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
CACHE = ROOT / "data" / "cache"
sys.path.insert(0, str(ROOT / "fpl2"))
from fpl2 import verify  # noqa: E402

# Reference palette: one highlight hue, one comparison hue, neutral greys.
BLUE, ORANGE = "#257de0", "#f47230"
GREY, GREY_LIGHT = "#8c8c8c", "#d9d9d9"
INK, INK_2 = "#191919", "#666666"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": GREY_LIGHT, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#eeeeee", "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.facecolor": "white",
    "savefig.facecolor": "white", "savefig.dpi": 150,
})


def need(path: Path) -> Path:
    if not path.exists():
        raise SystemExit(f"missing {path.relative_to(ROOT)} -- run its producer "
                         f"script first (see this file's docstring)")
    return path


def title(fig, head: str, sub: str) -> None:
    fig.text(0.02, 0.975, head, ha="left", va="top", fontsize=12,
             fontweight="bold", color=INK)
    fig.text(0.02, 0.915, sub, ha="left", va="top", fontsize=9, color=INK_2,
             linespacing=1.4)


# --------------------------------------------------------------------------
def chip_value() -> None:
    R = pd.read_pickle(need(CACHE / "fpl2_chips10.pkl"))
    d = R["value_on"] - R["value_off"]
    r = verify.clustered(d, R["season"])
    seasons = sorted(R["season"].unique())
    per = [d[R["season"].eq(s)] for s in seasons]

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    x = np.arange(len(seasons))
    rng = np.random.default_rng(0)
    for i, v in enumerate(per):
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=14,
                   color=GREY, alpha=0.55, linewidths=0, zorder=2)
        ax.plot([i - 0.28, i + 0.28], [v.mean()] * 2, color=BLUE, lw=2.4, zorder=3)
        ax.text(i, max(v.max(), v.mean()) + 18, f"{v.mean():+.0f}", ha="center",
                fontsize=9, color=INK)
    ax.axhline(0, color=INK_2, lw=1)
    ax.axhspan(r["ci_lo"], r["ci_hi"], color=BLUE, alpha=0.08, lw=0, zorder=1)
    ax.axhline(r["mean"], color=BLUE, lw=1, ls="--", zorder=1)
    ax.set_xticks(x, seasons)
    ax.set_xlim(-0.6, len(seasons) - 0.4)
    ax.set_ylabel("season points, chips on minus chips off")
    title(fig, "Playing the chips is worth about 120 points a season",
          f"Same {len(per[0])} starting squads per season, simulated with and without "
          f"the chip policy. Dots = squads, bars = season mean.\n"
          f"Pooled {r['mean']:+.0f}, 95% CI [{r['ci_lo']:+.0f}, {r['ci_hi']:+.0f}] (dashed line, "
          f"shaded band).\nSeason-clustered t = {r['t']:.2f} on {r['G'] - 1} df, "
          f"p = {r['p']:.3f}. Positive in {sum(v.mean() > 0 for v in per)} of {len(per)} "
          f"seasons.")
    fig.subplots_adjust(top=0.73, bottom=0.08, left=0.09, right=0.98)
    fig.savefig(OUT / "chip_value_by_season.png")
    plt.close(fig)
    print(f"chips: mean {r['mean']:+.1f} t {r['t']:.2f} p {r['p']:.4f} "
          f"CI [{r['ci_lo']:+.1f}, {r['ci_hi']:+.1f}] G {r['G']}")


# --------------------------------------------------------------------------
def rebuilt_vs_legacy() -> None:
    g = pd.read_csv(need(CACHE / "fpl2_gate_g1.csv"))
    nf = pd.read_csv(need(CACHE / "fpl2_noise_floor.csv"))
    nf = nf[np.isclose(nf["sigma"], 0.01)].set_index("season")
    bar_all = 3 * nf.loc["ALL (mean of seasons)", "sd"]

    labels = list(g["season"]) + ["Mean of\nthree seasons"]
    margins = list(g["margin"]) + [g["margin"].mean()]
    bands = [3 * nf.loc[s, "sd"] for s in g["season"]] + [bar_all]

    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    y = np.arange(len(labels))[::-1]
    for yi, m, b in zip(y, margins, bands):
        ax.barh(yi, 2 * b, left=-b, height=0.5, color=GREY_LIGHT, zorder=1)
        ax.plot([m], [yi], "o", ms=9, color=BLUE, zorder=3)
        ax.text(m, yi + 0.36, f"{m:+.0f}", ha="center", fontsize=9, color=INK)
        ax.text(max(b, m) + 14, yi, f"noise band ±{b:.0f}", va="center",
                fontsize=8.5, color=INK_2)
    ax.axvline(0, color=INK_2, lw=1)
    ax.set_yticks(y, labels)
    ax.set_xlim(-400, 470)
    ax.set_xlabel("season points, rebuilt model minus legacy notebook")
    ax.grid(axis="y", visible=False)
    title(fig, "The rebuilt model is indistinguishable from the legacy notebook",
          "Same simulator, budget and rules; only the forecast differs. Grey = 3 sd "
          "of the season total under\n1% information-free jitter, measured before "
          "the comparison. Verdict rule: |mean| ≤ band → EQUIVALENT.")
    fig.subplots_adjust(top=0.76, bottom=0.13, left=0.15, right=0.98)
    fig.savefig(OUT / "rebuilt_vs_legacy.png")
    plt.close(fig)
    print(f"G1b: margins {margins}  bands {[round(b) for b in bands]}")


# --------------------------------------------------------------------------
# Ledger S52, "THE RESULT, against the repaired reference m_full_us".
# (arm, plain-language label, mean, clustered t). G = 8 seasons.
S52 = [
    ("e_rank_mean_q", "Rank ensemble (mean + quantile)", 8.0, 0.96),
    ("d_xgb", "Direct XGBoost", 7.3, 1.04),
    ("d_xgb_fpl", "Direct XGBoost, FPL xG only", 4.9, 0.65),
    ("d_hgb", "Direct gradient boosting", 4.4, 0.48),
    ("d_hurdle", "Direct hurdle model", 3.8, 0.42),
    ("d_per90", "Direct per-90 model", -0.5, -0.07),
    ("m_gbdt_us", "Component, GBDT rates", -2.4, -0.32),
    ("d_xgb_q80", "Direct XGBoost, 80th percentile", -2.9, -0.36),
    ("m_s47_xgonly", "Component, Understat xG, FPL xA", -7.8, -2.97),
    ("d_xgb_pos", "Direct XGBoost per position", -11.5, -1.41),
    ("m_pool_us", "Component, rates pooled over positions", -17.4, -4.62),
    ("d_glm", "Direct Poisson GLM", -19.1, -2.93),
    ("e_rank_mdl_xgb", "Rank ensemble (component + XGBoost)", -21.0, -1.83),
    ("e_rank_fpl_us", "Rank ensemble (FPL + Understat)", -36.6, -3.40),
    ("m_full_fpl", "Component, before the data repair", -55.5, -3.56),
    ("m_gbdt_fpl", "Component GBDT, before the data repair", -56.4, -4.12),
    ("b_price", "Baseline: price", -61.8, -6.65),
    ("b_form10", "Baseline: 10-week form", -61.8, -2.13),
    ("b_form5", "Baseline: 5-week form", -69.3, -2.18),
]


def bakeoff() -> None:
    tc = stats.t.ppf(0.975, 7)
    df = pd.DataFrame(S52, columns=["arm", "label", "mean", "t"])
    df["se"] = (df["mean"] / df["t"]).abs()
    df["lo"], df["hi"] = df["mean"] - tc * df["se"], df["mean"] + tc * df["se"]

    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    y = np.arange(len(df))[::-1]
    for yi, r in zip(y, df.itertuples()):
        base = r.arm.startswith("b_")
        c = GREY if base else BLUE
        ax.plot([r.lo, r.hi], [yi, yi], color=c, lw=2, solid_capstyle="round")
        ax.plot([r.mean], [yi], "o", ms=6, color=c,
                markeredgecolor="white", markeredgewidth=1.2)
    ax.axvline(0, color=INK_2, lw=1)
    ax.set_yticks(y, df["label"], fontsize=9)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("season-equivalent points vs the shipped component model\n"
                  "(95% CI, season-clustered)")
    title(fig, "No alternative model beat the shipped one",
          "19 challengers, 8 held-out seasons, identical fixed squads; only the forecast "
          "changes.\nBlue = models, grey = naive baselines. Transcribed from ledger S52.")
    fig.subplots_adjust(top=0.85, bottom=0.10, left=0.37, right=0.97)
    fig.savefig(OUT / "model_bakeoff.png")
    plt.close(fig)
    print("bakeoff: drawn from", len(df), "recorded arms")


if __name__ == "__main__":
    chip_value()
    rebuilt_vs_legacy()
    bakeoff()
