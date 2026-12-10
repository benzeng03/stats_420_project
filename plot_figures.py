"""All charts for the report, drawn from the inputs that stats_420_project.ipynb saves in data/processed/plot_data/.

Run the notebook first, then from anywhere:
    python plot_figures.py                   # all charts
    python plot_figures.py level1 level3     # only these

Charts (saved in figures/):
    weekly_promo     share of first exits receiving a promotion within X_HOURS hours, by week ("Study design")
    reminder_delay   minutes from leaving the site to the next promotion, switch on, added to cart ("Study design")
    level1           success with and without a promotion, by period (Level 1)
    trend_fit        weekly success, the fitted linear trend and the fitted reminder effect, main specification (Level 2)
    level3           ETT and ETU over the logical range of the unidentified delta (Level 3)
    exclusion        reminder effect beta as a function of the switch's direct effect gamma (exclusion sensitivity)
"""
import json
import os
import sys
from datetime import date

os.chdir(os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from preprocess import PLOT_DATA

FIG_DIR = "figures"
BLUE, ORANGE, GRAY, RED = "#2a78d6", "#eb6834", "#9aa0a6", "#d03b3b"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"   # text, secondary text, hairline grid


def load(name):
    """(table, scalars) saved by the notebook's save_plot_data; either may be None"""
    t, j = f"{PLOT_DATA}/{name}.parquet", f"{PLOT_DATA}/{name}.json"
    if not (os.path.isfile(t) or os.path.isfile(j)):
        sys.exit(f"{name}: chart inputs not found in {PLOT_DATA}; run the notebook first")
    return (pl.read_parquet(t) if os.path.isfile(t) else None), (json.load(open(j)) if os.path.isfile(j) else None)


def save(fig, name):
    path = f"{FIG_DIR}/{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


def weekly_promo():
    weekly, s = load("weekly_promo")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(weekly["week"], weekly["cart"], color=BLUE, lw=2, label="Added to cart")
    ax.plot(weekly["week"], weekly["no_cart"], color=ORANGE, lw=2, label="No cart")
    for day, label in s["switches"]:
        day = date.fromisoformat(day)
        ax.axvline(day, color="gray", lw=1, ls="--")
        ax.text(day, 102, f"{label}\n{day}", ha="center", va="bottom", fontsize=8, color="dimgray")
    ax.set_ylim(0, 100)
    ax.set_ylabel("% receiving a promotion")
    ax.set_title(f"Promotion within {s['x_hours']:g} hours of first leaving the site, by week", pad=32)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    save(fig, "weekly_promo")


def reminder_delay():
    delay, s = load("reminder_delay")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(delay["minute"] + 0.5, delay["pct"], width=0.85, color=BLUE)
    ax.axvline(s["exit_minutes"], color="gray", lw=1, ls="--")                       # t0
    ax.axvline(s["exit_minutes"] + 60 * s["x_hours"], color="gray", lw=1, ls=":")    # end of the X window
    ax.set(xlabel="Minutes from leaving the site to the next promotion", ylabel="% of first exits",
           title=f"Cart reminders are sent about 30 minutes after leaving (n = {s['n']:,})", xlim=(0, s["max_min"]))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "reminder_delay")


def level1():
    level1, _ = load("level1")
    rows = [("on", "Reminder on"), ("off", "Reminder off"), ("all", "Both periods")]
    UP, DOWN = BLUE, RED                          # promotion higher / lower than no promotion
    fig, ax = plt.subplots(figsize=(8.5, 4))
    fig.subplots_adjust(left=0.19, right=0.96, top=0.74, bottom=0.15)
    lo = min(min(level1["P(Y|X=0)"]), min(level1["P(Y|X=1)"]))
    hi = max(max(level1["P(Y|X=0)"]), max(level1["P(Y|X=1)"]))
    for i, (period, label) in enumerate(rows):
        r = level1.filter(pl.col("periods") == period).row(0, named=True)
        p0, p1, diff = r["P(Y|X=0)"], r["P(Y|X=1)"], r["diff"]
        color, side = (UP, 1) if p1 > p0 else (DOWN, -1)
        # arrow from no promotion (gray dot) to promotion (arrowhead)
        ax.annotate("", xy=(p1, i), xytext=(p0, i), zorder=2,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.35", color=color, lw=3, shrinkA=6, shrinkB=7))
        ax.scatter(p0, i, s=90, color=GRAY, edgecolor="white", linewidth=2, zorder=3)
        ax.scatter(p1, i, s=110, color=color, edgecolor="white", linewidth=2, zorder=3)
        ax.text(p0 - 0.3 * side, i, f"{p0:.1f}%", ha="right" if side > 0 else "left", va="center", fontsize=9, color=INK2)
        ax.text(p1 + 0.4 * side, i, f"{p1:.1f}%", ha="left" if side > 0 else "right", va="center", fontsize=9,
                color=INK, fontweight="bold")
        word = "higher" if diff > 0 else "lower"
        ax.text((p0 + p1) / 2, i - 0.2, f"{abs(diff):.1f} pp {word} with promotion", ha="center", va="bottom",
                fontsize=9.5, color=INK)
    ax.set_yticks(range(len(rows)), [f"{label}\n" for _, label in rows], fontsize=10, color=INK)
    for i, (period, _) in enumerate(rows):
        r = level1.filter(pl.col("periods") == period).row(0, named=True)
        ax.annotate(f"n = {r['n_X1'] + r['n_X0']:,}", (0, i), xycoords=("axes fraction", "data"), xytext=(-10, -9),
                    textcoords="offset points", ha="right", va="center", fontsize=8, color=INK2, annotation_clip=False)
    ax.set_ylim(len(rows) - 0.5, -0.7)          # first row on top
    ax.set_xlim(lo - 1.8, hi + 1.8)
    ax.set_xlabel("% of journeys ending in a shipped order", color=INK2)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=INK2)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=9, mfc=GRAY, mec="white", mew=2, label="No promotion (X = 0)"),
               plt.Line2D([], [], marker="o", ls="", ms=10, mfc=UP, mec="white", mew=2, label="Promotion (X = 1): higher"),
               plt.Line2D([], [], marker="o", ls="", ms=10, mfc=DOWN, mec="white", mew=2, label="Promotion (X = 1): lower")]
    fig.legend(handles=handles, frameon=False, loc="lower left", bbox_to_anchor=(0.185, 0.755), ncol=3, fontsize=9,
               handletextpad=0.4, columnspacing=1.5)
    fig.suptitle("Level 1: success after the first exit, with and without a promotion", x=0.19, ha="left", y=0.97,
                 fontsize=12, color=INK)
    fig.text(0.19, 0.88, "First exits that added to cart; ongoing journeys excluded; arrow points from no promotion to promotion",
             fontsize=9, color=INK2)
    save(fig, "level1")


def trend_fit():
    wk, s = load("trend_fit")
    effect = wk["fit"] - wk["trend"]          # blue - orange = beta x weekly share receiving a promotion
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    for a in (ax, axr):
        for start, end in s["on"]:
            a.axvspan(date.fromisoformat(start), date.fromisoformat(end), color=BLUE, alpha=0.07, lw=0)
        a.spines[["top", "right"]].set_visible(False)
    ax.scatter(wk["week_start"], 100 * wk["y"], s=10, color="black", alpha=0.6, label="observed weekly success (H removed)")
    ax.plot(wk["week_start"], 100 * wk["fit"], color=BLUE, lw=1.8, label="fit: linear trend + reminder effect")
    ax.plot(wk["week_start"], 100 * wk["trend"], color=ORANGE, ls="--", lw=1.5, label="linear trend only (no reminder)")
    ax.set_ylabel("success rate (%)")
    ax.set_title(f"Main specification t + H, no jump: 2SLS {100 * s['beta']:+.2f} pp "
                 f"[{100 * s['lo']:+.2f}, {100 * s['hi']:+.2f}], trend {100 * s['slope_per_year']:+.2f} pp/year", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.text(0.01, 0.03, "shaded: reminder switch on", transform=ax.transAxes, fontsize=8.5, color="#555555")
    axr.axhline(0, color="#888888", lw=0.8)
    axr.fill_between(wk["week_start"], 0, 100 * effect, color=BLUE, alpha=0.1, lw=0)
    axr.plot(wk["week_start"], 100 * effect, color=BLUE, lw=2)
    axr.set_ylabel("fit − trend (pp)")
    axr.set_title("Fitted reminder effect: blue line − orange line = 2SLS effect × weekly share receiving a promotion",
                  fontsize=9, loc="left", color=INK2)
    axr.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.tight_layout()
    save(fig, "trend_fit_t")


def level3():
    q, s = load("level3")
    mix = lambda w, l, delta: (1 - w) * l + w * delta
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, r in zip(axes, q.iter_rows(named=True)):
        name, w = r["quantity"], r["w"]
        grid = np.linspace(r["dlo"], r["dhi"], 101)
        ax.fill_between(100 * grid, 100 * mix(w, s["late_lo"], grid), 100 * mix(w, s["late_hi"], grid), color=BLUE, alpha=0.15,
                        label="LATE 95% CI")
        ax.plot(100 * grid, 100 * mix(w, s["late"], grid), color=BLUE, lw=2, label=name)
        ax.plot(100 * s["late"], 100 * s["late"], "o", color=BLUE, label="delta = LATE")
        ax.axhline(100 * r["backdoor"], color=ORANGE, ls="--", lw=1.5, label="back-door (no unmeasured confounding)")
        if name == "ETT":
            ax.axhline(100 * s["gap"], color="gray", ls=":", lw=1.5, label="Level 1 gap")
        ax.axhline(0, color="black", lw=0.8)
        who = "always-takers" if name == "ETT" else "never-takers"
        ax.set(xlabel=f"delta = effect on {who} (pp), logical range", title=f"{name} (weight of {who}: {100 * w:.0f}%)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    axes[0].set_ylabel("pp")
    fig.suptitle(f"Level 3: effect of the cart reminder on the treated and the untreated (ISO weeks 1-{s['max_week']})", y=1.02)
    fig.tight_layout()
    save(fig, "level3")


def exclusion():
    _, s = load("exclusion")
    rf, se_rf, fs = s["rf"], s["se_rf"], s["fs"]
    gammas = np.linspace(-0.03, 0.03, 101)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.fill_between(100 * gammas, 100 * (rf - gammas - 1.96 * se_rf) / fs, 100 * (rf - gammas + 1.96 * se_rf) / fs,
                    color=BLUE, alpha=0.15, label="95% CI")
    ax.plot(100 * gammas, 100 * (rf - gammas) / fs, color=BLUE, lw=2, label="beta(gamma) = (RF - gamma) / FS")
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color="gray", lw=1, ls=":", label="gamma = 0 (exclusion holds)")
    ax.axvline(100 * s["nocart_rf"], color=ORANGE, lw=1.5, ls="--", label="benchmark: no-cart reduced form")
    ax.set(xlabel="gamma = direct effect of the switch on success (pp)", ylabel="beta = effect of the reminder (pp)",
           title=f"Exclusion sensitivity, weeks 1-{s['max_week']}")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "exclusion_sensitivity")


CHARTS = {f.__name__: f for f in [weekly_promo, reminder_delay, level1, trend_fit, level3, exclusion]}

if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    names = sys.argv[1:] or list(CHARTS)
    unknown = [n for n in names if n not in CHARTS]
    if unknown:
        sys.exit(f"unknown chart(s) {unknown}; choose from {list(CHARTS)}")
    for n in names:
        CHARTS[n]()
