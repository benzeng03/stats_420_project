"""Helper functions for stats_420_project.ipynb. The notebook keeps the design choices (windows, dates, samples)
and passes them in; event ids come from preprocess.py.

Sections: chart inputs | study design | pre-exit history H | Level 2 (2SLS) | Level 3 (effect homogeneity) | robustness value
| appendix (AIPW check of U_XY, form of the time trend)
"""
import json

import numpy as np
import polars as pl
import xgboost as xgb
from scipy import stats

from preprocess import APPROVED, CATALOG, DAY_LEVEL, EVENTS_RAW, ORDER, PLOT_DATA, PROMO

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
# Column "exit_ts" of the exits table is the moment the customer is known to have left = last action + t0 minutes.
def build_exits(p, t0, t1):
    """First exit after approval of each journey in one bucket: an approved customer who has not ordered browses /
    views the cart / checks out / adds to cart and then has no customer activity for t0 minutes (promotions are sent
    by the company, so they do not count). X = any promotion in [last action + t0, last action + t0 + t1] minutes;
    promo_min = minutes from the last action to the next promotion (null if none)."""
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
                  (ts + pl.duration(minutes=t0)).alias("exit_ts"),
                  ts.alias("last_ts"),
                  (pl.col("n_add_cart") > 0).alias("cart"),
                  pl.col("n_promos").alias("n_prior_promos"),      # promotions up to the last action
                  "shipped")
    )
    promos = (ev.filter(ed == PROMO).select("journey_id", "ts")
                .join(exits.select("journey_id", "last_ts", "exit_ts"), on="journey_id", how="inner"))
    promo_in_window = (
        promos.filter(ts >= pl.col("exit_ts"), ts <= pl.col("exit_ts") + pl.duration(minutes=t1))
              .select("journey_id").unique().with_columns(pl.lit(True).alias("X"))
    )
    next_promo = (
        promos.filter(ts > pl.col("last_ts")).group_by("journey_id")
              .agg(((ts.min() - pl.col("last_ts").first()).dt.total_seconds() / 60).alias("promo_min"))
    )
    return (exits.join(promo_in_window, on="journey_id", how="left").join(next_promo, on="journey_id", how="left")
                 .with_columns(pl.col("X").fill_null(False)).drop("last_ts").collect())


def in_any(periods):
    """Column exit_ts falls in one of the (start, end) date ranges"""
    return pl.any_horizontal([pl.col("exit_ts").dt.date().is_between(a, b) for a, b in periods])


def add_period_y(exits, on, off):
    """period (on / off / null near a switch) and Y = shipped"""
    return exits.with_columns(
        pl.when(in_any(on)).then(pl.lit("on")).when(in_any(off)).then(pl.lit("off")).alias("period"),
        pl.col("shipped").alias("Y"),
    )


# ---------------------------------------------------------------- figures of the study design
def weekly_promo_share(exits, start):
    """Weekly share (%) of first exits with X = 1 (a promotion in the X window), with and without items in the cart,
    weeks from the date start on"""
    return (exits.filter(pl.col("exit_ts").dt.date() >= start)
                 .group_by(pl.col("exit_ts").dt.truncate("1w").dt.date().alias("week"))
                 .agg((100 * pl.col("X").filter(pl.col("cart")).mean()).alias("cart"),
                      (100 * pl.col("X").filter(~pl.col("cart")).mean()).alias("no_cart"))
                 .sort("week"))


def promo_delay(df, max_min):
    """Distribution of the minutes from the last action to the next promotion, in 1-minute bins up to max_min,
    as % of all rows of df (rows with no promotion, or a later one, are in the denominator)"""
    return (df.filter(pl.col("promo_min") < max_min)
              .group_by(pl.col("promo_min").floor().cast(pl.Int32).alias("minute"))
              .agg((100 * pl.len() / df.height).alias("pct"))
              .sort("minute"))


# ---------------------------------------------------------------- pre-exit history H
H_LOG = ["n_events", "n_browse", "n_view_cart", "n_add_cart", "n_app_views", "n_catalogs", "n_promos",
         "days_since_approval", "journey_days"]                                                  # entered as log(1 + x)
H_BIN = ["reached_checkout", "prequal_3rd_party", "campaign_click", "campaign_email_click", "web_application_submit",
         "site_registration", "declined_before_approval"]
H_CAT = ["exit_event", "approved_by"]


def build_history(p, exits, t0):
    """H for each first exit in one bucket, using only events up to the moment the customer left"""
    left = exits.select("journey_id", (pl.col("exit_ts") - pl.duration(minutes=t0)).alias("left_at")).lazy()
    ev = pl.scan_parquet(p).select("journey_id", "step", "ed_id", "ts").join(left, on="journey_id", how="inner")
    activity = ~ed.is_in([PROMO, *DAY_LEVEL])
    return (
        ev.filter(ts <= pl.col("left_at")).sort("journey_id", "step")   # step breaks ties in ts
          .group_by("journey_id").agg(
              ed.filter(activity).last().alias("exit_event"),               # last action before leaving
              activity.sum().alias("n_events"),                             # customer actions before leaving
              (ed == 4).sum().alias("n_browse"),
              (ed == 5).sum().alias("n_view_cart"),
              (ed == 11).sum().alias("n_add_cart"),
              (ed == 19).sum().alias("n_app_views"),                         # views of the web application page
              (ed == 6).any().alias("reached_checkout"),
              ed.is_in(CATALOG).sum().alias("n_catalogs"),                  # catalogs mailed / emailed
              (ed == PROMO).sum().alias("n_promos"),                        # promotions received before leaving
              (ed == 22).any().alias("prequal_3rd_party"),                  # came through a 3rd-party pre-application
              (ed == 2).any().alias("campaign_click"),                      # clicked a marketing campaign
              (ed == 24).any().alias("campaign_email_click"),               # clicked a campaign email
              (ed == 3).any().alias("web_application_submit"),              # submitted the credit application on the web
              (ed == 23).any().alias("site_registration"),
              (ts.filter(ed.is_in([13, 16])).min() < ts.filter(ed.is_in(APPROVED)).min())   # web / phone declined
                  .fill_null(False).alias("declined_before_approval"),
              ed.filter(ed.is_in(APPROVED)).first().alias("approved_by"),   # 12 = web, 15 = phone
              ((pl.col("left_at").first() - ts.filter(ed.is_in(APPROVED)).min()).dt.total_seconds() / 86400)
                  .alias("days_since_approval"),
              ((pl.col("left_at").first() - ts.min()).dt.total_seconds() / 86400).alias("journey_days"),
          )
          .collect()
    )


# ---------------------------------------------------------------- Level 2: 2SLS
def add_time(df):
    """Z, ISO year / week, calendar month, weekday and calendar time t (years since 2021-01-04); keeps ISO years 2021-2022"""
    return (df.with_columns((pl.col("period") == "on").alias("Z"),
                            pl.col("exit_ts").dt.iso_year().alias("year"),
                            pl.col("exit_ts").dt.week().alias("week"),
                            pl.col("exit_ts").dt.month().alias("month"),
                            pl.col("exit_ts").dt.weekday().alias("weekday"),
                            ((pl.col("exit_ts") - pl.datetime(2021, 1, 4, time_zone="UTC")).dt.total_seconds() / (365.25 * 86400)).alias("t"))
              .filter(pl.col("year").is_in([2021, 2022])))


def controls(df, use_h=True, weekday=False, week=False, month=False, year=False, poly=1):
    """Intercept + polynomial trend in t of degree poly (+ weekday / week-of-year / calendar-month / ISO-year dummies)
    (+ H)"""
    tc = df["t"].to_numpy().astype(float) - 1                       # centred at 2022-01-04
    cats = [c for c, on in (("weekday", weekday), ("week", week), ("month", month), ("year", year)) if on] + (H_CAT if use_h else [])
    parts_ = [np.ones((df.height, 1))] + [tc[:, None] ** k for k in range(1, poly + 1)]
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
    out["coef"] = np.linalg.lstsq(np.column_stack([xhat, C]), Y, rcond=None)[0]   # all 2SLS coefficients: X, then controls
    return out


def weekly_fit(df, coef):
    """Weekly means for the trend-fit chart, main specification (default controls: intercept, t, H). coef = tsls(df)["coef"].
    y = observed success with H removed (centred so the level is the sample's); trend = intercept + linear t;
    x = share promoted; fit = trend + beta x"""
    C = controls(df)
    Y, X = (df[c].cast(pl.Float64).to_numpy() for c in ("Y", "X"))
    beta, c_t, c_h = coef[0], coef[1:3], coef[3:]
    h_part = C[:, 2:] @ c_h
    return (pl.DataFrame({"week_start": df["exit_ts"].dt.truncate("1w").dt.replace_time_zone(None),
                          "y": Y - (h_part - h_part.mean()), "trend": C[:, :2] @ c_t + h_part.mean(), "x": X})
              .group_by("week_start").agg(pl.col("y", "trend", "x").mean()).sort("week_start")
              .with_columns((pl.col("trend") + beta * pl.col("x")).alias("fit")))


# ---------------------------------------------------------------- Level 3: effect homogeneity
def above_median(c):
    """Subgroup label: above the sample median of column c, or at or below it"""
    return pl.when(pl.col(c) > pl.col(c).median()).then(pl.lit("above median")).otherwise(pl.lit("at or below median"))


def subgroup_tsls(df, splits):
    """Main 2SLS (same controls, all interacted with the subgroup) within the subgroups of each split, and a Wald test that
    the subgroup effects are equal. splits = {split name: polars expression giving each row's subgroup label}.
    Estimating the subgroups jointly gives the same estimates as separate tsls() runs, plus their covariance
    (SEs clustered by ISO year-week, so subgroups sharing a week are not treated as independent).
    Returns one row per subgroup; p_equal (the split's Wald test) is repeated on every row of the split"""
    C = controls(df)
    Y, X, Z = (df[c].cast(pl.Float64).to_numpy() for c in ("Y", "X", "Z"))
    weeks = (df["year"] * 100 + df["week"]).to_numpy()
    rows = []
    for split, expr in splits.items():
        g = df.select(expr.alias("g"))["g"]
        labels = sorted(g.unique().to_list())
        G = np.column_stack([(g == l).to_numpy() for l in labels]).astype(float)
        CG = np.column_stack([C * G[:, [j]] for j in range(len(labels))])
        D = np.column_stack([X[:, None] * G, CG])                  # X in each subgroup + subgroup-specific controls
        W = np.column_stack([Z[:, None] * G, CG])                  # Z in each subgroup + the same controls
        fs = np.linalg.lstsq(W, X, rcond=None)[0][: len(labels)]   # first stage in each subgroup
        Dhat = W @ np.linalg.lstsq(W, D, rcond=None)[0]
        A = np.linalg.pinv(Dhat.T @ Dhat)
        b = A @ Dhat.T @ Y
        V = A @ cluster_meat(Dhat * (Y - D @ b)[:, None], weeks) @ A
        k = len(labels)
        b, V = b[:k], V[:k, :k]
        R = np.column_stack([np.eye(k - 1), -np.ones(k - 1)])     # effects equal across subgroups
        d = R @ b
        p_equal = float(stats.chi2.sf(d @ np.linalg.solve(R @ V @ R.T, d), k - 1))
        for j, l in enumerate(labels):
            se = np.sqrt(V[j, j])
            rows.append({"split": split, "group": str(l), "n": int(G[:, j].sum()), "first_stage": fs[j],
                         "2SLS": b[j], "se": se, "lo": b[j] - 1.96 * se, "hi": b[j] + 1.96 * se, "p_equal": p_equal})
    return pl.DataFrame(rows)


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


def control_blocks(df):
    """Controls of the main specification (excluding the intercept), one block per observed variable; same columns as controls(df)"""
    blocks = {"t (linear trend)": df["t"].to_numpy()[:, None] - 1,
              **{c: df.select(c).cast(pl.String).fill_null("NA").to_dummies(drop_first=True).to_numpy().astype(float) for c in H_CAT},
              **{c: np.log1p(df[c].fill_null(0).to_numpy().astype(float))[:, None] for c in H_LOG},
              **{c: df[c].cast(pl.Float64).to_numpy()[:, None] for c in H_BIN}}
    assert 1 + sum(v.shape[1] for v in blocks.values()) == controls(df).shape[1]
    return blocks


def robustness_value(df):
    """Reduced form Y ~ Z + controls by OLS (Frisch-Waugh) and its robustness value.
    The point estimate reaches 0 when the bias factor reaches |t_OLS| / sqrt(df), which does not depend on how the SE is
    clustered, so the RV for the point estimate (and the critical bias factor) uses the ordinary OLS t. The RV for the CI
    to reach 0 uses the t from the SE clustered by ISO year-week (the same SE as the 2SLS CI).
    Returns (alpha, residual df, one-row table)"""
    Y, Z = (df[c].cast(pl.Float64).to_numpy() for c in ("Y", "Z"))
    W = np.column_stack([np.ones((df.height, 1)), *control_blocks(df).values()])
    z_res, y_res = residualize(Z, W), residualize(Y, W)
    alpha = (z_res @ y_res) / (z_res @ z_res)
    u = y_res - alpha * z_res
    df_resid = df.height - W.shape[1] - 1
    t_ols = alpha / np.sqrt((u @ u) / df_resid / (z_res @ z_res))
    weeks = (df["year"] * 100 + df["week"]).to_numpy()
    t_cl = alpha / (np.sqrt(cluster_meat((z_res * u)[:, None], weeks)[0, 0]) / (z_res @ z_res))
    f, f_cl = abs(t_ols) / np.sqrt(df_resid), abs(t_cl) / np.sqrt(df_resid)
    f_star = 1.96 / np.sqrt(df_resid - 1)                  # f needed for the CI to reach 0
    table = pl.DataFrame([{"t (OLS)": t_ols, "t (clustered)": t_cl, "f": f, "RV %": 100 * rv_of(f),
                           "RV for CI to reach 0 %": 100 * rv_of(max(f_cl - f_star, 0)),
                           "critical bias factor": np.sqrt(rv_of(f) ** 2 / (1 - rv_of(f)))}])
    return alpha, df_resid, table


def loco_benchmark(df, crit):
    """Leave-one-confounder-out: hide each observed control block in turn; partial R^2 with Z and Y, bias factor,
    and its ratio to the critical bias factor crit"""
    Y, Z = (df[c].cast(pl.Float64).to_numpy() for c in ("Y", "Z"))
    blocks = control_blocks(df)
    one = np.ones((df.height, 1))
    rows = []
    for name, Wj in blocks.items():
        W_other = np.column_stack([one] + [v for k, v in blocks.items() if k != name])
        r2_zu = partial_r2(residualize(Z, W_other), residualize(Wj, W_other))
        ZW = np.column_stack([Z, W_other])
        r2_yu = partial_r2(residualize(Y, ZW), residualize(Wj, ZW))
        bf = np.sqrt(r2_zu * r2_yu / (1 - r2_zu))
        rows.append({"hidden control": name, "R2_ZU %": 100 * r2_zu, "R2_YU %": 100 * r2_yu,
                     "bias factor": bf, "bias factor / critical": bf / crit})
    return pl.DataFrame(rows).sort("bias factor", descending=True)


# ---------------------------------------------------------------- appendix
def _xgb_fit(F, y, seed, classify):
    """xgboost model; the number of rounds is chosen by early stopping on a random 10% of the rows"""
    idx = np.random.default_rng(seed).permutation(len(y))
    cut = len(y) // 10
    kw = dict(n_estimators=2000, learning_rate=0.05, max_depth=6, subsample=0.8, tree_method="hist",
              early_stopping_rounds=30, n_jobs=-1, random_state=seed, verbosity=0)
    m = (xgb.XGBClassifier(eval_metric="logloss", colsample_bytree=0.8, **kw) if classify
         else xgb.XGBRegressor(eval_metric="rmse", **kw))
    m.fit(F[idx[cut:]], y[idx[cut:]], eval_set=[(F[idx[:cut]], y[idx[:cut]])], verbose=False)
    return m


def aipw(df, n_folds=5, seed=420):
    """Cross-fitted AIPW (course 04) of the effect of X on Y, adjusting for W = (t, H) only: pi(W) = P(X=1 | W) and
    mu(x, W) = E[Y | X=x, W] by xgboost, pi truncated to [0.001, 0.999]. Returns ATE and ETT with SEs clustered by
    ISO year-week, and the share of pi outside [0.05, 0.95]"""
    df = df.sort("journey_id")                                    # folds and fits must not depend on the row order
    W = np.delete(controls(df), 0, axis=1)                        # t + H, no intercept
    X, Y = (df[c].cast(pl.Float64).to_numpy() for c in ("X", "Y"))
    weeks = (df["year"] * 100 + df["week"]).to_numpy()
    n = len(Y)
    folds = np.random.default_rng(seed).integers(0, n_folds, n)
    pi, mu1, mu0 = np.empty(n), np.empty(n), np.empty(n)
    for k in range(n_folds):
        tr, te = folds != k, folds == k
        pi[te] = _xgb_fit(W[tr], X[tr], seed + k, True).predict_proba(W[te])[:, 1]
        m = _xgb_fit(np.column_stack([X[tr], W[tr]]), Y[tr], seed + k, True)
        mu1[te] = m.predict_proba(np.column_stack([np.ones(te.sum()), W[te]]))[:, 1]
        mu0[te] = m.predict_proba(np.column_stack([np.zeros(te.sum()), W[te]]))[:, 1]
    pi = pi.clip(0.001, 0.999)
    scores = {"ATE": mu1 - mu0 + X * (Y - mu1) / pi - (1 - X) * (Y - mu0) / (1 - pi),
              "ETT": (X * (Y - mu0) - (1 - X) * pi / (1 - pi) * (Y - mu0)) / X.mean()}
    out = {"n": n, "P(X=1) %": 100 * X.mean(), "raw diff": 100 * (Y[X == 1].mean() - Y[X == 0].mean())}
    for name, sc in scores.items():
        est = sc.mean()
        se = np.sqrt(cluster_meat((sc - est)[:, None], weeks)[0, 0]) / n
        out |= {name: 100 * est, f"{name} lo": 100 * (est - 1.96 * se), f"{name} hi": 100 * (est + 1.96 * se)}
    out["pi outside [0.05, 0.95] %"] = 100 * np.mean((pi < 0.05) | (pi > 0.95))
    return out


def aipw_by_period(df, seed=420):
    """aipw() for all periods, switch on and switch off; estimates in percentage points"""
    rows = [{"sample": name, **aipw(d, seed=seed)}
            for name, d in [("all periods", df), ("switch on", df.filter(pl.col("Z"))), ("switch off", df.filter(~pl.col("Z")))]]
    return pl.DataFrame(rows)


def xgb_time_iv(df, n_folds=5, seed=420):
    """Partially linear IV with an unrestricted time trend: Y = beta X + g(t) + gamma H. H is partialled out linearly
    (with an intercept); then E[. | t] of the residuals of Y, X and Z is fitted by xgboost, cross-fitted with whole ISO
    weeks held out; beta = sum z~ y~ / sum z~ x~. Returns 2SLS, first stage and reduced form as (estimate, SE) with SEs
    clustered by ISO year-week, in the same form as tsls()"""
    df = df.sort("journey_id")                                    # folds and fits must not depend on the row order
    C = np.delete(controls(df), 1, axis=1)                        # intercept + H, no t
    Q, _ = np.linalg.qr(C)
    R = np.column_stack([v - Q @ (Q.T @ v) for v in (df[c].cast(pl.Float64).to_numpy() for c in ("Y", "X", "Z"))])
    t = df["t"].to_numpy().astype(float)[:, None]
    weeks = (df["year"] * 100 + df["week"]).to_numpy()
    _, week_id = np.unique(weeks, return_inverse=True)
    folds = np.random.default_rng(seed).permutation(week_id.max() + 1)[week_id] % n_folds
    for k in range(n_folds):
        tr, te = folds != k, folds == k
        for j in range(3):
            R[te, j] -= _xgb_fit(t[tr], R[tr, j], seed + k, False).predict(t[te])
    y, x, z = R.T

    def ratio(target, regressor):                                 # sum z~ target / sum z~ regressor, clustered SE
        b = (z @ target) / (z @ regressor)
        return b, np.sqrt(cluster_meat((z * (target - b * regressor))[:, None], weeks)[0, 0]) / abs(z @ regressor)
    return {"2SLS": ratio(y, x), "first stage": ratio(x, z), "reduced form": ratio(y, z)}


TIME_FORMS = [("linear t (main)", {}), ("t + t^2", {"poly": 2}), ("t + t^2 + t^3", {"poly": 3}),
              ("linear t + month", {"month": True}), ("linear t + year", {"year": True}), ("xgboost g(t)", None)]


def time_form_check(df, placebo=None, seed=420):
    """2SLS with the main controls, the linear trend in t replaced by t + t^2, t + t^2 + t^3, linear t + calendar-month
    dummies, linear t + ISO-year dummy, or g(t) by xgboost. With placebo (another sample, e.g. exits without items in
    the cart), also its first stage and reduced form (effect of Z on Y) under the same time trend. All in pp"""
    def fit(d, kw):
        return xgb_time_iv(d, seed=seed) if kw is None else tsls(d, **kw)
    rows = []
    for name, kw in TIME_FORMS:
        r = fit(df, kw)
        (b, se), fs = r["2SLS"], r["first stage"][0]
        row = {"time trend": name, "2SLS": 100 * b, "lo": 100 * (b - 1.96 * se), "hi": 100 * (b + 1.96 * se),
               "first stage": 100 * fs}
        if placebo is not None:
            q = fit(placebo, kw)
            (a, se_a), fs_p = q["reduced form"], q["first stage"][0]
            row |= {"placebo first stage": 100 * fs_p, "placebo RF": 100 * a,
                    "placebo RF lo": 100 * (a - 1.96 * se_a), "placebo RF hi": 100 * (a + 1.96 * se_a)}
        rows.append(row)
    return pl.DataFrame(rows)


def success_trend(parts, sample, end="2023-07-01"):
    """Weekly success rate of all journeys by the week they start (before `end`), and of the analysis sample by the
    week of the exit. Ongoing journeys have no observed outcome: the all-journey rate is given with them dropped
    ("all") and counted as failures ("all_lo"). Also the slope (pp per year) and intercept of a linear fit of
    success on t (years since 2021-01-04) within ISO years 2021-2022, for all journeys and for the sample"""
    a, b = pl.datetime(2021, 1, 4, time_zone="UTC"), pl.datetime(2023, 1, 2, time_zone="UTC")
    week = lambda c: pl.col(c).dt.truncate("1w").dt.date().alias("week")
    n_all = (pl.scan_parquet(EVENTS_RAW).group_by("customer_id", "account_id").agg(pl.col("ts").min().alias("start"))
               .group_by(week("start")).agg(pl.len().alias("n_all")).collect())
    jour = (pl.scan_parquet(parts).group_by("journey_id").agg(pl.col("ts").min().alias("start"), pl.col("shipped").first())
              .collect().with_columns(((pl.col("start") - a).dt.total_seconds() / (365.25 * 86400)).alias("t")))
    done = jour.group_by(week("start")).agg(pl.len().alias("n_done"), pl.col("shipped").sum().alias("n_ship"))
    samp = sample.group_by(week("exit_ts")).agg(pl.col("Y").mean().alias("sample"), pl.len().alias("n_sample"))
    tab = (n_all.join(done, on="week", how="left").join(samp, on="week", how="left").sort("week")
                .filter(pl.col("n_all") >= 500, pl.col("week") < pl.lit(end).str.to_date())
                .with_columns((pl.col("n_ship") / pl.col("n_done")).alias("all"),
                              (pl.col("n_ship").fill_null(0) / pl.col("n_all")).alias("all_lo"))
                .select("week", "all", "all_lo", "n_all", "sample", "n_sample"))
    fits = {}
    for name, d, y in [("all", jour.filter(pl.col("start") >= a, pl.col("start") < b), "shipped"), ("sample", sample, "Y")]:
        slope, intercept = np.polyfit(d["t"].to_numpy(), d[y].cast(pl.Float64).to_numpy(), 1)
        fits[name] = {"slope": 100 * slope, "intercept": 100 * intercept, "n": d.height}
    return tab, fits
