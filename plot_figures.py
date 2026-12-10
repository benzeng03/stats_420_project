"""All charts for the report, drawn from the inputs that stats_420_project.ipynb saves in data/processed/plot_data/.

The notebook calls these functions after saving each chart's inputs. To redraw from the saved inputs:
    python plot_figures.py                   # all charts
    python plot_figures.py level1 dag     # only these

Charts (saved in figures/ as PNG and PDF):
    weekly_promo     share of first exits receiving a promotion in the X window (t0 to t0 + t1 minutes after the last action), by week
    reminder_delay   minutes from the last action to the next promotion, switch on, added to cart
    level1           success with and without a promotion, by period (Level 1)
    trend_fit        weekly success, the fitted trend with and without the reminder effect, main specification (Level 2)
    success_trend    weekly success of all journeys (by start week) and of the analysis sample, with linear fits (Appendix C)
    dag              causal diagram of the main IV model (needs no notebook inputs)
    dag_given_w      the same diagram with W = (T, H) boxed (conditioned on) and their arrows faded
"""
import json
import os
import sys
from datetime import date, timedelta

os.chdir(os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import polars as pl

from preprocess import PLOT_DATA

FIG_DIR = "figures"
DPI = 300
# Okabe-Ito colours that keep >= 3:1 contrast on white (scientific-visualization skill); every colour is paired
# with a second cue (marker shape or line style) so the charts also read in grayscale / for colour-blind readers
BLUE, ORANGE, GRAY = "#0072B2", "#D55E00", "#666666"     # series 1, series 2, comparison / observed
INK, INK2, GRID, REF = "#000000", "#444444", "#e6e6e6", "#808080"   # text, annotations, grid, reference lines
WIDTH = 6.5                                     # inches: full text width of a letter-size report page

# One house style for every chart (modelled on weekly_promo): centred title, no subtitle, light grid on the value
# axis, no top/right spines, frameless legend outside on the right, dashed gray reference lines
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 10, "axes.titlepad": 8, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.direction": "out",
    "figure.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",      # editable text in vector output
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 1.5,
})
LEGEND = dict(loc="upper left", bbox_to_anchor=(1, 1))     # legend outside, top right


def load(name):
    """(table, scalars) saved by the notebook's save_plot_data; either may be None"""
    t, j = f"{PLOT_DATA}/{name}.parquet", f"{PLOT_DATA}/{name}.json"
    if not (os.path.isfile(t) or os.path.isfile(j)):
        sys.exit(f"{name}: chart inputs not found in {PLOT_DATA}; run the notebook first")
    return (pl.read_parquet(t) if os.path.isfile(t) else None), (json.load(open(j)) if os.path.isfile(j) else None)


def save(fig, name):
    """PNG for the notebook/markdown and a vector PDF for the LaTeX report"""
    for ext in ("png", "pdf"):
        path = f"{FIG_DIR}/{name}.{ext}"
        fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def ref_line(ax, x, label=None, y=1.01):
    """Dashed gray vertical reference line, optionally labelled just above the plot"""
    ax.axvline(x, color=REF, lw=1, ls="--")
    if label:
        ax.text(x, y, label, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7, color=INK2)


def weekly_promo():
    weekly, s = load("weekly_promo")
    fig, ax = plt.subplots(figsize=(WIDTH, 3))
    ax.plot(weekly["week"], weekly["cart"], color=BLUE, label="Added to cart")
    ax.plot(weekly["week"], weekly["no_cart"], color=ORANGE, ls="--", label="No cart")
    for day, label in s["switches"]:
        ref_line(ax, date.fromisoformat(day), f"{label}\n{day}")
    ax.set_ylim(0, 100)
    ax.set_ylabel("% receiving a promotion")
    ax.set_title(f"Promotion {s['t0']}–{s['t0'] + s['t1']} minutes after the last action before the first exit, by week", pad=26)
    ax.grid(axis="y")
    ax.legend(**LEGEND)
    save(fig, "weekly_promo")


def reminder_delay():
    delay, s = load("reminder_delay")
    fig, ax = plt.subplots(figsize=(WIDTH, 2.8))
    ax.bar(delay["minute"] + 0.5, delay["pct"], width=0.85, color=BLUE)
    ref_line(ax, s["t0"], "t0")
    ref_line(ax, s["t0"] + s["t1"], "t0 + t1")
    ax.set_xlim(0, s["max_min"])
    ax.set_xlabel("Minutes from the last action to the next promotion")
    ax.set_ylabel("% of first exits")
    ax.set_title("Time from the last action before the first exit to the next promotion", pad=20)
    ax.grid(axis="y")
    save(fig, "reminder_delay")


def level1():
    level1, _ = load("level1")
    rows = [("on", "Reminder on"), ("off", "Reminder off"), ("all", "Both periods")]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
    a = level1.filter(pl.col("periods") == "all").row(0, named=True)    # E[Y]: sample mean over both periods
    ey = (a["n_X1"] * a["P(Y|X=1)"] + a["n_X0"] * a["P(Y|X=0)"]) / (a["n_X1"] + a["n_X0"])
    ax.axvline(ey, color=REF, lw=1, ls="--", zorder=1)
    for i, (period, _) in enumerate(rows):
        r = level1.filter(pl.col("periods") == period).row(0, named=True)
        p0, p1 = r["P(Y|X=0)"], r["P(Y|X=1)"]
        c = BLUE if p1 >= p0 else ORANGE        # blue = higher with a promotion, vermillion = lower
        ax.annotate("", xy=(p1, i), xytext=(p0, i), zorder=2,     # arrow from no promotion to promotion
                    arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.3", color=c, lw=1.5, shrinkA=5, shrinkB=6))
        ax.plot(p0, i, "s", ms=7, color=GRAY, mec="white", mew=1.5, zorder=3)
        ax.plot(p1, i, "o", ms=7, color=c, mec="white", mew=1.5, zorder=3)
        mid = (p0 + p1) / 2
        if abs(mid - ey) < 0.35:                # keep the label clear of the E[Y] line
            mid = ey + 0.35
        ax.text(mid, i - 0.18, f"{r['diff']:+.1f} pp", ha="center", va="bottom", fontsize=8, color=INK2,
                bbox=dict(facecolor="white", edgecolor="none", pad=1), zorder=4)
    ax.set_yticks(range(len(rows)), [label for _, label in rows])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(len(rows) - 0.5, -0.6)          # first row on top
    ax.set_xlabel("% of journeys ending in a shipped order")
    ax.set_title("Success with and without a promotion after leaving with items in the cart")
    ax.grid(axis="x")
    ax.legend(handles=[plt.Line2D([], [], marker="s", ls="", ms=7, color=GRAY, mec="white", label="No promotion"),
                       plt.Line2D([], [], marker="o", ls="", ms=7, color=BLUE, mec="white", label="Promotion: higher"),
                       plt.Line2D([], [], marker="o", ls="", ms=7, color=ORANGE, mec="white", label="Promotion: lower"),
                       plt.Line2D([], [], color=REF, lw=1, ls="--", label=f"E[Y] = {ey:.2f}%")], **LEGEND)
    save(fig, "level1")


def trend_fit():
    wk, s = load("trend_fit")
    fig, ax = plt.subplots(figsize=(WIDTH, 3))
    first, last = wk["week_start"].min().date(), wk["week_start"].max().date() + timedelta(days=7)
    for k, (start, end) in enumerate(s["on"]):      # shading clipped to the weeks with data
        ax.axvspan(max(date.fromisoformat(start), first), min(date.fromisoformat(end), last), color=BLUE, alpha=0.07, lw=0,
                   label="Reminder on" if k == 0 else None)
    ax.plot(wk["week_start"], 100 * wk["y"], "o", ms=2.5, color=GRAY, label="Observed (H removed)")
    ax.plot(wk["week_start"], 100 * wk["fit"], color=BLUE, label="Fit: trend + reminder")
    ax.plot(wk["week_start"], 100 * wk["trend"], color=ORANGE, lw=1.2, ls="--", label="Fit without reminder")
    ax.set_ylabel("% ending in a shipped order")
    ax.set_title("Weekly success and the fitted 2SLS model")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.grid(axis="y")
    ax.legend(**LEGEND)
    save(fig, "trend_fit_t")



def success_trend():
    wk, s = load("success_trend")
    fig, ax = plt.subplots(figsize=(WIDTH, 3))
    for k, (start, end) in enumerate(s["on"]):
        ax.axvspan(date.fromisoformat(start), min(date.fromisoformat(end), wk["week"].max()), color=BLUE, alpha=0.07,
                   lw=0, label="Reminder on" if k == 0 else None)
    ax.fill_between(wk["week"], 100 * wk["all_lo"], 100 * wk["all"], color=GRAY, alpha=0.35, lw=0,
                    label="All journeys: range due to ongoing")
    ax.plot(wk["week"], 100 * wk["all"], color=INK2, lw=1.0, label="All journeys (by start week)")
    ax.plot(wk["week"], 100 * wk["sample"], "o", ms=2.2, color=ORANGE, label="Analysis sample (by exit week)")
    t = [0.0, (date(2023, 1, 2) - date(2021, 1, 4)).days / 365.25]
    x = [date(2021, 1, 4), date(2023, 1, 2)]
    for name, color, ls, label in [("all", INK2, "--", "Linear fit, all journeys"),
                                   ("sample", ORANGE, "-", "Linear fit, analysis sample")]:
        f = s["fits"][name]
        ax.plot(x, [f["intercept"] + f["slope"] * u for u in t], color=color, ls=ls, lw=1.4, label=label)
    ax.set_ylim(0, None)
    ax.set_ylabel("% ending in a shipped order")
    ax.set_title("Weekly success rate: all journeys and the analysis sample")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.grid(axis="y")
    ax.legend(**LEGEND)
    save(fig, "success_trend")


def draw_dag(ax, nodes, edges, bidirected=(), labels=None, fontsize=12, boxed=(), faded=0.3):
    """Causal diagram: each node is its italic letter, solid arrows for directed edges, curved dashed double-headed
    arcs for unobserved confounding.
    nodes: {name: (x, y)}; edges: [(a, b)] for a -> b; bidirected: [(a, b, rad)] for a <-> b, rad = curvature
    (positive bends to the left of a -> b); labels: {name: LaTeX text}, default $name$;
    boxed: nodes drawn inside a square (conditioned on); arrows leaving them are drawn in black mixed with
    white, keeping the share faded of the colour"""
    labels = labels or {}
    s = fontsize / 10                                         # arrows and line widths scale with the letters
    light = mcolors.to_hex([faded * c + 1 - faded for c in mcolors.to_rgb(INK)])   # opaque, so heads don't overlap
    box = 1.9 * fontsize                                      # side of the square around a boxed node (points)
    shrink = {n: (0.62 * box if n in boxed else 0.85 * fontsize) for n in nodes}   # stop arrows before the letter
    hl, hw = 3.2 * s, 1.4 * s                                 # arrowhead length and half-width (points)
    for a, b in edges:
        ax.add_patch(FancyArrowPatch(nodes[a], nodes[b], arrowstyle=f"-|>,head_length={hl},head_width={hw}",
                                     color=light if a in boxed else INK, lw=0.6 * s,
                                     shrinkA=shrink[a], shrinkB=shrink[b], zorder=1))
    for a, b, rad in bidirected:
        # solid heads (no outline, so slightly larger) and a dashed arc that stops inside them, so it does not show past
        # the tips and the dash pattern does not break the heads
        ends = {"A": 1.25 * shrink[a], "B": 1.25 * shrink[b]}
        style = dict(connectionstyle=f"arc3,rad={rad}", color=INK, zorder=1)
        ax.add_patch(FancyArrowPatch(nodes[a], nodes[b], arrowstyle=f"<|-|>,head_length={1.15 * hl},head_width={1.15 * hw}",
                                     lw=0, shrinkA=ends["A"], shrinkB=ends["B"], **style))
        ax.add_patch(FancyArrowPatch(nodes[a], nodes[b], arrowstyle="-", lw=0.6 * s, ls=(0, (2.5, 2)), capstyle="butt",
                                     shrinkA=ends["A"] + 0.8 * hl, shrinkB=ends["B"] + 0.8 * hl, **style))
    for name, (x, y) in nodes.items():
        ax.text(x, y, labels.get(name, f"${name}$"), ha="center", va="center", fontsize=fontsize, color=INK, zorder=3)
        if name in boxed:
            ax.plot(x, y, "s", ms=box, mfc="none", mec=INK, mew=0.6 * s, zorder=2)
    ax.set_aspect("equal")
    ax.axis("off")
    xs, ys = zip(*nodes.values())
    pad = 0.35 if boxed else 0.3
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(min(ys) - pad, max(ys) + pad)


# Edges of the notebook's linear SCM: X <- pi Z + gamma_X W + lambda_X U_XY + U_X, Y <- beta X + gamma_Y W + lambda_Y U_XY + U_Y,
# W = (T, H); the switch Z is set by calendar time T
DAG_NODES = {"Z": (0, 0), "X": (1.6, 0), "Y": (3.2, 0), "T": (1.6, 1.3), "H": (2.4, -1.3)}
DAG_EDGES = [("T", "Z"), ("Z", "X"), ("X", "Y"), ("T", "X"), ("T", "Y"), ("H", "X"), ("H", "Y")]


def _dag(name, boxed=()):
    with plt.rc_context({"mathtext.fontset": "stix"}):        # Times-like italic letters, as on the slides
        fig, ax = plt.subplots(figsize=(2.6, 2.2))
        draw_dag(ax, DAG_NODES, DAG_EDGES, bidirected=[("X", "Y", 0.35)], fontsize=12, boxed=boxed)
        save(fig, name)


def dag():
    """Causal diagram of the main model"""
    _dag("dag")


def dag_given_w():
    """Same diagram with W = (T, H) conditioned on: T and H boxed, their arrows faded"""
    _dag("dag_given_w", boxed=("T", "H"))


CHARTS = {f.__name__: f for f in [weekly_promo, reminder_delay, level1, trend_fit, success_trend, dag, dag_given_w]}

if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    names = sys.argv[1:] or list(CHARTS)
    unknown = [n for n in names if n not in CHARTS]
    if unknown:
        sys.exit(f"unknown chart(s) {unknown}; choose from {list(CHARTS)}")
    for n in names:
        CHARTS[n]()
        print(f"drew {n}")
