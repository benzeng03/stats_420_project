"""Helper functions for stats_420_project.ipynb. The notebook keeps the design choices (windows, dates, samples)
and passes them in; event ids come from preprocess.py.

Sections: chart inputs | study design | pre-exit history H | Level 1 | Level 2 (2SLS) | Level 3 | exclusion | robustness value
"""
import json

import numpy as np
import polars as pl
from scipy.interpolate import BSpline

from preprocess import APPROVED, CATALOG, DAY_LEVEL, ORDER, PLOT_DATA, PROMO

ed, ts = pl.col("ed_id"), pl.col("ts")


# ---------------------------------------------------------------- chart inputs
def save_plot_data(name, table=None, **scalars):
    """Save a chart's inputs for plot_figures.py: PLOT_DATA/<name>.parquet (table) and PLOT_DATA/<name>.json (scalars)"""
    if table is not None:
        table.write_parquet(f"{PLOT_DATA}/{name}.parquet")
    if scalars:
        json.dump(scalars, open(f"{PLOT_DATA}/{name}.json", "w"), indent=1, default=str)


# ---------------------------------------------------------------- study design
# t0 = minutes without customer activity after which the customer has left the site;
# t1 = minutes after that moment during which a promotion counts as the cart reminder (X).
# Column "t0" of the exits table is the moment the customer is known to have left = last action + t0 minutes.
def build_exits(p, t0, t1):
    """First exit after approval of each journey in one bucket: an approved customer who has not ordered browses /
    views the cart / checks out / adds to cart and then has no customer activity for t0 minutes (promotions are sent
    by the company, so they do not count). X = any promotion in [last action + t0, last action + t0 + t1] minutes."""
    ev = pl.scan_parquet(p)
    exits = (
        ev.filter(~ed.is_in(DAY_LEVEL)).sort("journey_id", "step")
          .with_columns(
              ed.is_in(APPROVED).cum_sum().over("journey_id").alias("n_approved"),
              ed.is_in(ORDER).cum_sum().over("journey_id").alias("n_orders"),
              (ed == 11).cum_sum().over("journey_id").alias("n_add_cart"),
              # time of the next customer activity (promotions do not count)
              pl.when(ed != PROMO).then(ts).backward_fill().shift(-1).over("journey_id").alias("next_act_ts"),
          )
          .filter(ed.is_in([4, 5, 6, 11]),          # browse, view cart, checkout, add to cart
                  pl.col("n_approved") > 0, pl.col("n_orders") == 0,
                  pl.col("next_act_ts").is_null() | (pl.col("next_act_ts") - ts > pl.duration(minutes=t0)))
          .group_by("journey_id", maintain_order=True).first()     # first exit only
          .select("journey_id", "customer_id",
                  (ts + pl.duration(minutes=t0)).alias("t0"),
                  (pl.col("n_add_cart") > 0).alias("cart"),
                  pl.col("n_promos").alias("n_prior_promos"),      # promotions up to the last action
                  "shipped")
    )
    promo_in_window = (
        ev.filter(ed == PROMO).select("journey_id", "ts").join(exits.select("journey_id", "t0"), on="journey_id", how="inner")
          .filter(ts >= pl.col("t0"), ts <= pl.col("t0") + pl.duration(minutes=t1))
          .select("journey_id").unique().with_columns(pl.lit(True).alias("X"))
    )
    return (exits.join(promo_in_window, on="journey_id", how="left")
                 .with_columns(pl.col("X").fill_null(False)).collect())


def in_any(periods):
    """Column t0 falls in one of the (start, end) date ranges"""
    return pl.any_horizontal([pl.col("t0").dt.date().is_between(a, b) for a, b in periods])


def add_period_y(exits_all, on, off):
    """period (on / off / null near a switch) and Y = shipped"""
    return exits_all.with_columns(
        pl.when(in_any(on)).then(pl.lit("on")).when(in_any(off)).then(pl.lit("off")).alias("period"),
        pl.col("shipped").alias("Y"),
    )


# ---------------------------------------------------------------- pre-exit history H
H_LOG = ["n_events", "n_add_cart", "n_catalogs", "days_since_approval", "journey_days"]   # entered as log(1 + x)
H_BIN = ["reached_checkout", "prequal_3rd_party"]
H_CAT = ["exit_event", "approved_by"]


def build_history(p, exits_all, t0):
    """H for each first exit in one bucket, using only events up to the moment the customer left"""
    left = exits_all.select("journey_id", (pl.col("t0") - pl.duration(minutes=t0)).alias("left_at")).lazy()
    ev = pl.scan_parquet(p).select("journey_id", "step", "ed_id", "ts").join(left, on="journey_id", how="inner")
    activity = ~ed.is_in([PROMO, *DAY_LEVEL])
    return (
        ev.filter(ts <= pl.col("left_at")).sort("journey_id", "step")   # step breaks ties in ts
          .group_by("journey_id").agg(
              ed.filter(activity).last().alias("exit_event"),               # last action before leaving
              activity.sum().alias("n_events"),                             # customer actions before leaving
              (ed == 11).sum().alias("n_add_cart"),
              (ed == 6).any().alias("reached_checkout"),
              ed.is_in(CATALOG).sum().alias("n_catalogs"),                  # catalogs mailed / emailed
              (ed == 22).any().alias("prequal_3rd_party"),                  # came through a 3rd-party pre-application
              ed.filter(ed.is_in(APPROVED)).first().alias("approved_by"),   # 12 = web, 15 = phone
              ((pl.col("left_at").first() - ts.filter(ed.is_in(APPROVED)).min()).dt.total_seconds() / 86400)
                  .alias("days_since_approval"),
              ((pl.col("left_at").first() - ts.min()).dt.total_seconds() / 86400).alias("journey_days"),
          )
          .collect()
    )


# ---------------------------------------------------------------- Level 1
def assoc(df, y="Y"):
    """P(Y|X=1), P(Y|X=0), difference and day-clustered 95% CI, in percentage points"""
    yv = pl.col(y).cast(pl.Float64)
    p1, p0 = df.filter(pl.col("X"))[y].mean(), df.filter(~pl.col("X"))[y].mean()
    n1, n0 = df["X"].sum(), (~df["X"]).sum()
    # each customer's contribution to the difference (influence function), summed within day
    by_day = (df.select(pl.col("t0").dt.date().alias("day"),
                        pl.when(pl.col("X")).then((yv - p1) / n1).otherwise(-(yv - p0) / n0).alias("r"))
                .group_by("day").agg(pl.col("r").sum()))
    se = np.sqrt((by_day["r"] ** 2).sum())
    return {"n_X1": n1, "n_X0": n0, "P(Y|X=1)": 100 * p1, "P(Y|X=0)": 100 * p0,
            "diff": 100 * (p1 - p0), "ci_low": 100 * (p1 - p0 - 1.96 * se), "ci_high": 100 * (p1 - p0 + 1.96 * se)}


# ---------------------------------------------------------------- Level 2: 2SLS
def add_time(df):
    """Z, ISO year / week, weekday and calendar time t (years since 2021-01-04); keeps ISO years 2021-2022"""
    return (df.with_columns((pl.col("period") == "on").alias("Z"),
                            pl.col("t0").dt.iso_year().alias("year"),
                            pl.col("t0").dt.week().alias("week"),
                            pl.col("t0").dt.weekday().alias("weekday"),
                            ((pl.col("t0") - pl.datetime(2021, 1, 4, time_zone="UTC")).dt.total_seconds() / (365.25 * 86400)).alias("t"))
              .filter(pl.col("year").is_in([2021, 2022])))


def controls(df, use_h=True, weekday=False, week=False):
    """Intercept + linear t (+ weekday / week-of-year dummies) (+ H)"""
    tc = df["t"].to_numpy().astype(float) - 1                       # centred at 2022-01-04
    cats = (["weekday"] if weekday else []) + (["week"] if week else []) + (H_CAT if use_h else [])
    parts_ = [np.ones((df.height, 1)), tc[:, None]]
    if cats:
        parts_.append(df.select(cats).cast(pl.String).fill_null("NA").to_dummies(drop_first=True).to_numpy())
    if use_h:
        parts_.append(df.select([pl.col(c).fill_null(0).log1p() for c in H_LOG] + [pl.col(c).cast(pl.Float64) for c in H_BIN]).to_numpy())
    return np.column_stack(parts_).astype(float)


def cluster_meat(scores, groups):
    """Σ over clusters of (sum of scores)(sum of scores)'"""
    _, g = np.unique(groups, return_inverse=True)
    sums = np.zeros((g.max() + 1, scores.shape[1]))
    np.add.at(sums, g, scores)
    G = sums.shape[0]
    return sums.T @ sums * G / (G - 1)


def first_coef(y, D_fit, D_res, groups):
    """Coefficient on the first column of D_fit and its clustered SE; residuals use D_res (= D_fit for OLS)"""
    A = np.linalg.pinv(D_fit.T @ D_fit)                # pinv: a control can be constant in a subsample
    b = A @ D_fit.T @ y
    u = y - D_res @ b
    V = A @ cluster_meat(D_fit * u[:, None], groups) @ A
    return b[0], np.sqrt(V[0, 0])


def tsls(df, y="Y", **kw):
    """Naive OLS of Y on X, first stage, reduced form and 2SLS, all with the same controls (kw go to controls);
    SEs clustered by ISO year-week"""
    C = controls(df, **kw)
    Y, X, Z = (df[c].cast(pl.Float64).to_numpy() for c in (y, "X", "Z"))
    groups = (df["year"] * 100 + df["week"]).to_numpy()
    W = np.column_stack([Z, C])                              # instrument + controls
    xhat = W @ np.linalg.lstsq(W, X, rcond=None)[0]          # first-stage fitted values
    D = np.column_stack([X, C])
    out = {"n": df.height, "clusters": len(np.unique(groups))}
    for name, (fit, res, target) in {"OLS (naive)": (D, D, Y), "first stage": (W, W, X),
                                     "reduced form": (W, W, Y), "2SLS": (np.column_stack([xhat, C]), D, Y)}.items():
        b, se = first_coef(target, fit, res, groups)
        out[name] = (b, se)
    out["F"] = (out["first stage"][0] / out["first stage"][1]) ** 2
    return out


def fast_iv(y, x, z, C, groups):
    """First stage, reduced form and 2SLS (coefficient on x) with SEs clustered by groups; normal equations to save memory"""
    W = np.column_stack([z, C])
    xhat = W @ (np.linalg.pinv(W.T @ W) @ (W.T @ x))
    out = {"first stage": first_coef(x, W, W, groups), "reduced form": first_coef(y, W, W, groups)}
    out["2SLS"] = first_coef(y, np.column_stack([xhat, C]), np.column_stack([x, C]), groups)
    return out


def knot_spline_iv(df, degree, switch_days):
    """2SLS with the year gap as a degree-`degree` spline in day of year, knots only at the switch dates inside the sample"""
    doy = df["t0"].dt.ordinal_day().to_numpy().astype(float)
    lo, hi = doy.min(), doy.max()
    inner = sorted(d.timetuple().tm_yday for d in switch_days if lo < d.timetuple().tm_yday < hi)
    knots = np.r_[[lo] * (degree + 1), inner, [hi] * (degree + 1)]
    B = BSpline.design_matrix(doy, knots, degree).toarray()             # rows sum to 1, so this includes the year main effect
    C = np.column_stack([
        np.ones(df.height),
        df.select(["week", "weekday"] + H_CAT).cast(pl.String).fill_null("NA").to_dummies(drop_first=True).to_numpy(),
        df.select([pl.col(c).fill_null(0).log1p() for c in H_LOG] + [pl.col(c).cast(pl.Float64) for c in H_BIN]).to_numpy(),
        B * (df["year"] == 2022).to_numpy()[:, None],
    ]).astype(float)
    Y, X, Z = (df[c].cast(pl.Float64).to_numpy() for c in ("Y", "X", "Z"))
    return fast_iv(Y, X, Z, C, (df["year"] * 100 + df["week"]).to_numpy()), inner


# ---------------------------------------------------------------- Level 3
def predict_at(W, target, z):
    """Fit target ~ [Z, controls] (W) by OLS, then predict for everyone with Z set to z"""
    b = np.linalg.lstsq(W, target, rcond=None)[0]
    return np.column_stack([np.full(W.shape[0], z), W[:, 1:]]) @ b


def mix(w, late, delta):
    """Effect on a group made of compliers (share 1 - w, effect LATE) and always- or never-takers (share w, effect delta)"""
    return (1 - w) * late + w * delta


# ---------------------------------------------------------------- exclusion restriction
def later_promos(p, df, t1, other_days):
    """Journeys of df (one bucket) with any promotion in (column t0 + t1 minutes, column t0 + other_days days]"""
    t = df.select("journey_id", "t0").lazy()
    return (pl.scan_parquet(p).filter(ed == PROMO).select("journey_id", "ts").join(t, on="journey_id", how="inner")
              .filter(ts > pl.col("t0") + pl.duration(minutes=t1), ts <= pl.col("t0") + pl.duration(days=other_days))
              .select("journey_id").unique().with_columns(pl.lit(True).alias("M_later")).collect())


def exclusion_check(iv_m, iv_nocart, keep):
    """Breakdown points for the exclusion restriction and the DiD-IV against the no-cart group, rows `keep`"""
    m, mm, nc = tsls(iv_m.filter(keep)), tsls(iv_m.filter(keep), y="M_later"), tsls(iv_nocart.filter(keep))
    (rf, se_rf), fs = m["reduced form"], m["first stage"][0]
    (rf_nc, se_nc), fs_nc = nc["reduced form"], nc["first stage"][0]
    d_m = mm["reduced form"][0]
    b_did, se_did = (rf - rf_nc) / (fs - fs_nc), np.sqrt(se_rf ** 2 + se_nc ** 2) / (fs - fs_nc)
    g0 = rf
    lo, hi = rf - 1.96 * se_rf, rf + 1.96 * se_rf
    g_ci = lo if lo > 0 else (hi if hi < 0 else np.nan)      # nan: the CI already includes 0
    return {"2SLS": m["2SLS"][0], "reduced_form": rf, "first_stage": fs,
            "gamma_for_beta_0": g0, "gamma_for_CI_to_reach_0": g_ci,
            "switch_to_later_promo": d_m, "theta_for_beta_0": g0 / d_m, "theta_for_CI_to_reach_0": g_ci / d_m,
            "nocart_first_stage": fs_nc, "nocart_reduced_form": rf_nc,
            "DiD_IV": b_did, "DiD_IV_lo": b_did - 1.96 * se_did, "DiD_IV_hi": b_did + 1.96 * se_did}


# ---------------------------------------------------------------- robustness value
def residualize(a, B):
    """Residuals of a (vector or matrix) after OLS on B"""
    return a - B @ np.linalg.lstsq(B, a, rcond=None)[0]


def partial_r2(a_res, b_res):
    """R^2 of residualized a on residualized b (b may have several columns)"""
    fit = b_res @ np.linalg.lstsq(b_res, a_res, rcond=None)[0]
    return float(fit @ fit / (a_res @ a_res))


def rv_of(f):
    """Robustness value for partial Cohen's f = |t| / sqrt(df)"""
    return 0.5 * (np.sqrt(f ** 4 + 4 * f ** 2) - f ** 2)
