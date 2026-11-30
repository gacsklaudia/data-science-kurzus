"""Helper functions for the hotel booking cancellation project.

Everything that is reused across the notebook lives here: loading and cleaning,
the time-ordered folds, the model pipelines, out-of-fold evaluation, metrics and
the day-block bootstrap. The notebook keeps the narrative and the figures.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             log_loss, roc_auc_score)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder, OrdinalEncoder, SplineTransformer,
                                   StandardScaler)
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

SEED = 42
DATA_URL = ("https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/"
            "data/2020/2020-02-11/hotels.csv")
HOTELS = ["City Hotel", "Resort Hotel"]
HOTEL_COLORS = {"City Hotel": "#257de0", "Resort Hotel": "#f47230"}
SOURCE = "Source: Antonio, de Almeida & Nunes (2019), Hotel booking demand datasets, Data in Brief 22"

# Columns that describe the outcome or are (probably) only filled in at or after arrival.
LEAKY_COLUMNS = {
    "reservation_status": "is the outcome itself (Canceled / Check-Out / No-Show)",
    "reservation_status_date": "date of the outcome",
    "assigned_room_type": "assigned at check-in; a changed room almost never cancels",
    "required_car_parking_spaces": "recorded at arrival; not a single booking with a parking space cancelled",
    "booking_changes": "accumulates until arrival or cancellation, so it is not known at booking time",
    "country": "possibly filled in or corrected only at check-in (PRT may be the default); see the leakage section",
}

NUMERIC = ["lead_time", "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children", "babies",
           "is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled",
           "days_in_waiting_list", "adr", "total_of_special_requests", "arrival_month", "arrival_dow",
           "total_nights"]
CATEGORICAL = ["meal", "market_segment", "distribution_channel", "reserved_room_type", "deposit_type",
               "customer_type", "agent", "company"]
BASE_FEATURES = NUMERIC + CATEGORICAL
CAT_ALL = CATEGORICAL + ["hotel", "country"]   # 'hotel': pooled model only; 'country': sensitivity check only

# Development folds: four 3-month blocks covering one full year (expanding window).
DEV_END = pd.Timestamp("2017-05-01")          # arrivals from here on are the final test
FOLD_BLOCKS = [("2016-05-01", "2016-08-01"), ("2016-08-01", "2016-11-01"),
               ("2016-11-01", "2017-02-01"), ("2017-02-01", "2017-05-01")]
# Twelve one-month blocks over the same year: used only for the robustness re-check (section 19).
MONTHLY_BLOCKS = [(str(a.date()), str((a + pd.offsets.MonthBegin(1)).date()))
                  for a in pd.date_range("2016-05-01", "2017-04-01", freq="MS")]


# --------------------------------------------------------------------------- loading and cleaning
def load_raw(path: str = "data/hotel_bookings.csv") -> pd.DataFrame:
    """Read the raw csv (local copy if present, otherwise the public mirror)."""
    src = path if os.path.exists(path) else DATA_URL
    return pd.read_csv(src, na_values=["NULL"])


def add_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["arrival_month"] = pd.to_datetime(df["arrival_date_month"], format="%B").dt.month
    df["arrival_date"] = pd.to_datetime(dict(year=df["arrival_date_year"], month=df["arrival_month"],
                                             day=df["arrival_date_day_of_month"]))
    df["arrival_dow"] = df["arrival_date"].dt.dayofweek
    df["booking_date"] = df["arrival_date"] - pd.to_timedelta(df["lead_time"], unit="D")
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    return df


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the cleaned frame and a log of every cleaning step (rows affected)."""
    df = add_dates(raw)
    log = []

    def step(name, mask, action):
        log.append({"step": name, "rows affected": int(mask.sum()), "action": action})

    m = df["children"].isna()
    step("children missing", m, "set to 0 (only 4 rows, all with adults)")
    df.loc[m, "children"] = 0

    m = df["meal"].eq("Undefined")
    step("meal = 'Undefined'", m, "recoded to 'SC' (no meal package), as the data paper defines it")
    df.loc[m, "meal"] = "SC"

    m = df["country"].isna()
    step("country missing", m, "set to 'unknown' (country is not a model feature; used only in a sensitivity check)")
    df.loc[m, "country"] = "unknown"

    for col in ["agent", "company"]:
        m = df[col].isna()
        step(f"{col} missing", m, "recoded to category 'none': the booking did not come through one")
        df[col] = df[col].map(lambda v: "none" if pd.isna(v) else str(int(v)))

    drop = pd.Series(False, index=df.index)
    for name, m, action in [
        ("no guests (adults + children + babies = 0)", df[["adults", "children", "babies"]].sum(axis=1) == 0, "dropped"),
        ("negative average daily rate", df["adr"] < 0, "dropped"),
        ("average daily rate above 1000 EUR (one row: 5400)", df["adr"] > 1000, "dropped"),
        ("market segment or channel 'Undefined'",
         df["market_segment"].eq("Undefined") | df["distribution_channel"].eq("Undefined"), "dropped"),
    ]:
        step(name, m & ~drop, action)
        drop |= m
    df = df.loc[~drop].reset_index(drop=True)
    df["children"] = df["children"].astype(int)
    return df, pd.DataFrame(log)


def split_dev_test(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    dev = df[df["arrival_date"] < DEV_END].reset_index(drop=True)
    test = df[df["arrival_date"] >= DEV_END].reset_index(drop=True)
    return dev, test


def time_folds(dev: pd.DataFrame, blocks=None):
    """Yield (fold_no, train_idx, valid_idx): train on everything that arrived before the block."""
    for k, (start, end) in enumerate(blocks or FOLD_BLOCKS, 1):
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        tr = np.flatnonzero(dev["arrival_date"] < start)
        va = np.flatnonzero((dev["arrival_date"] >= start) & (dev["arrival_date"] < end))
        yield k, tr, va


# --------------------------------------------------------------------------- feature engineering
GROUP_KEY = ["hotel", "arrival_date", "lead_time", "stays_in_weekend_nights", "stays_in_week_nights",
             "adults", "children", "babies", "meal", "market_segment", "distribution_channel",
             "reserved_room_type", "deposit_type", "customer_type", "agent", "company", "adr"]


def add_block_size(df: pd.DataFrame) -> pd.DataFrame:
    """Number of bookings with identical booking-time attributes (same hotel, arrival day, lead time,
    so the same booking day, same agent, room, price ...). Only booking-time columns are used: no
    outcome column enters the key."""
    df = df.copy()
    df["block_size"] = df.groupby(GROUP_KEY, dropna=False)["lead_time"].transform("size")
    return df


# --------------------------------------------------------------------------- pipelines
def _cycle(period):
    """sin/cos encoding: month 12 sits next to month 1, Sunday next to Monday."""
    def f(X):
        X = np.asarray(X, dtype=float)
        return np.hstack([np.sin(2 * np.pi * X / period), np.cos(2 * np.pi * X / period)])
    return FunctionTransformer(f, feature_names_out=lambda self, names: [f"{names[0]}_sin", f"{names[0]}_cos"])


def linear_preprocessor(features, lead_time="spline", min_frequency=50):
    """Preprocessing for the logistic regression.

    lead_time: 'raw' (one slope), 'log' (log(1+days)), or 'spline' (cubic spline on log(1+days)).
    The price gets the same spline treatment; month and weekday are encoded on a circle.
    """
    num = [c for c in features if c not in CAT_ALL and c not in
           ("lead_time", "adr", "arrival_month", "arrival_dow")]
    cats = [c for c in features if c in CAT_ALL]
    parts = []
    if "lead_time" in features:
        if lead_time == "raw":
            lt = make_pipeline(StandardScaler())
        elif lead_time == "log":
            lt = make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler())
        else:
            lt = make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"), SplineTransformer(n_knots=6, degree=3))
        parts.append(("lead_time", lt, ["lead_time"]))
    if "adr" in features:
        parts.append(("adr", make_pipeline(FunctionTransformer(lambda x: np.log1p(np.clip(x, 0, 500)), feature_names_out="one-to-one"),
                                           SplineTransformer(n_knots=5, degree=3)), ["adr"]))
    if "arrival_month" in features:
        parts.append(("month", _cycle(12), ["arrival_month"]))
    if "arrival_dow" in features:
        parts.append(("weekday", _cycle(7), ["arrival_dow"]))
    if num:
        parts.append(("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                           FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler()), num))
    if cats:
        parts.append(("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency,
                                           sparse_output=False), cats))
    return ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=True)


def tree_preprocessor(features, min_frequency=50):
    cats = [c for c in features if c in CAT_ALL]
    num = [c for c in features if c not in cats]
    return ColumnTransformer(
        [("num", "passthrough", num),
         ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                encoded_missing_value=-1, min_frequency=min_frequency), cats)],
        remainder="drop", verbose_feature_names_out=False)


def make_model(name: str, features, **params) -> Pipeline:
    """The model ladder. Every model is a pipeline, so encoders are fitted on training rows only."""
    if name == "dummy":
        return Pipeline([("prep", tree_preprocessor(features)), ("model", DummyClassifier(strategy="prior"))])
    if name == "lead_time_only":
        return Pipeline([("prep", linear_preprocessor(["lead_time"], lead_time=params.get("lead_time", "spline"))),
                         ("model", LogisticRegression(max_iter=2000))])
    if name == "logistic":
        return Pipeline([("prep", linear_preprocessor(features, lead_time=params.get("lead_time", "spline"))),
                         ("model", LogisticRegression(C=params.get("C", 1.0), max_iter=3000))])
    if name == "tree":
        return Pipeline([("prep", tree_preprocessor(features)),
                         ("model", DecisionTreeClassifier(max_depth=params.get("max_depth", 8),
                                                          min_samples_leaf=params.get("min_samples_leaf", 50),
                                                          random_state=SEED))])
    if name == "random_forest":
        return Pipeline([("prep", tree_preprocessor(features)),
                         ("model", RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features="sqrt",
                                                          n_jobs=-1, random_state=SEED))])
    if name == "xgboost":
        defaults = dict(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                        min_child_weight=1, reg_lambda=1.0)
        defaults.update(params)
        return Pipeline([("prep", tree_preprocessor(features)),
                         ("model", XGBClassifier(**defaults, tree_method="hist", n_jobs=2, random_state=SEED,
                                                 eval_metric="logloss"))])
    raise ValueError(name)


# --------------------------------------------------------------------------- metrics and evaluation
def metrics(y, p, threshold=0.5) -> dict:
    y, p = np.asarray(y), np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
    return {"PR-AUC": average_precision_score(y, p), "ROC-AUC": roc_auc_score(y, p),
            "Brier": brier_score_loss(y, p), "log loss": log_loss(y, p),
            "balanced acc.": balanced_accuracy_score(y, p >= threshold)}


def recency_weights(dates: pd.Series, reference: pd.Timestamp, half_life):
    """Weight 1 for a booking that arrived just before `reference`, 1/2 one half-life earlier, ..."""
    if half_life is None:
        return None
    age = (reference - dates).dt.days.to_numpy()
    return 0.5 ** (age / half_life)


def fit_model(model: Pipeline, train: pd.DataFrame, features, half_life=None, reference=None,
              target="is_canceled") -> Pipeline:
    m = clone(model)
    w = recency_weights(train["arrival_date"], reference, half_life)
    kw = {} if w is None else {"model__sample_weight": w}
    return m.fit(train[features], train[target], **kw)


def oof_predict(model: Pipeline, dev: pd.DataFrame, features, target="is_canceled", half_life=None,
                predict_on: pd.DataFrame | None = None, blocks=None):
    """Out-of-fold predictions on the four time blocks. Returns (oof series, per-fold metric frame).

    predict_on: optionally score the same time blocks of *another* frame (e.g. the other hotel),
    while training on `dev`. Used for the cross-hotel transfer test."""
    target_frame = dev if predict_on is None else predict_on
    oof = pd.Series(np.nan, index=target_frame.index)
    rows = []
    blocks = blocks or FOLD_BLOCKS
    folds_target = {k: va for k, _, va in time_folds(target_frame, blocks)}
    for k, tr, va in time_folds(dev, blocks):
        start = pd.Timestamp(blocks[k - 1][0])
        m = fit_model(model, dev.iloc[tr], features, half_life, start, target)
        va = folds_target[k]
        p = m.predict_proba(target_frame.iloc[va][features])[:, 1]
        oof.iloc[va] = p
        rows.append({"fold": k, "n_train": len(tr), "n_valid": len(va),
                     **metrics(target_frame.iloc[va][target], p)})
    return oof, pd.DataFrame(rows)


def summarize(fold_frame: pd.DataFrame, cols=("PR-AUC", "ROC-AUC", "Brier", "balanced acc.")) -> dict:
    return {f"{c}": f"{fold_frame[c].mean():.3f} ± {fold_frame[c].std():.3f}" for c in cols}


def day_block_bootstrap(df: pd.DataFrame, p_a, p_b, metric=average_precision_score, n_boot=1000,
                        target="is_canceled", seed=SEED):
    """Bootstrap the difference metric(p_a) - metric(p_b), resampling whole arrival days.

    Bookings that arrive on the same day share weather, events and group blocks, so they are not
    independent; resampling days keeps that dependence."""
    rng = np.random.default_rng(seed)
    y = df[target].to_numpy()
    p_a, p_b = np.asarray(p_a), np.asarray(p_b)
    days = df["arrival_date"].to_numpy()
    uniq, inv = np.unique(days, return_inverse=True)
    groups = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        diffs[b] = metric(y[idx], p_a[idx]) - metric(y[idx], p_b[idx])
    point = metric(y, p_a) - metric(y, p_b)
    return point, np.percentile(diffs, [2.5, 97.5])


# --------------------------------------------------------------------------- recalibration (section 19)
def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def apply_offset(p, offset):
    """Shift predicted probabilities by a constant on the log-odds scale (ranking is unchanged)."""
    return 1 / (1 + np.exp(-(_logit(p) + offset)))


def offset_to_rate(p, rate):
    """The log-odds shift that makes the mean of p equal to `rate`."""
    from scipy.optimize import brentq
    return brentq(lambda c: apply_offset(p, c).mean() - rate, -10, 10)


def recalibration_offset(model: Pipeline, train: pd.DataFrame, features, half_life, reference: pd.Timestamp,
                         months: int = 3, target="is_canceled"):
    """Level correction from the most recent months before `reference`.

    A copy of the model is fitted on everything except the last `months` months and scored on those
    months, which it has not seen. The offset closes the gap between its mean prediction and the
    observed cancellation rate there. Only outcomes known at `reference` are used."""
    cut = reference - pd.DateOffset(months=months)
    early, recent = train[train["arrival_date"] < cut], train[train["arrival_date"] >= cut]
    m = fit_model(model, early, features, half_life, cut, target)
    p = m.predict_proba(recent[features])[:, 1]
    return offset_to_rate(p, recent[target].mean())
