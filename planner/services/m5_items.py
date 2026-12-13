"""Product-level M5 evaluation for store CA_2.

`evaluate` only writes a results file. `load_ca2_catalog` replaces the Walmart
store-total rows with these nine products. It does not touch the clothing shop.
"""

import json
import warnings
from datetime import date, datetime

import numpy as np
import pandas as pd
from django.conf import settings

from planner.services.forecast import day_features
from planner.services.model_suite import (
    _holt_winters,
    _p90_90day,
    _ridge,
    _seasonal_naive,
    _weekday,
    _xgboost,
    in_sample_scores,
)
from planner.services.walmart import MAJOR, SOURCE

HOLDOUT_DAYS = 28
HISTORY_PLOT_DAYS = 90
TRAIN_DAYS = 365
STORE_ID = "CA_2"
RESULT_PATH = settings.BASE_DIR / "data" / "m5" / "item_eval" / "ca2_product_results.json"
MODEL_NAMES = (
    "Ridge regression",
    "SARIMA + holiday calendar",
    "XGBoost",
    "Holt-Winters",
    "SARIMA, weekly only",
    "Weekday average",
    "Seasonal naive",
    "ARIMA",
    "90-day P90",
)
SARIMA_ORDER = (1, 0, 1)
SARIMA_SEASONAL = (1, 0, 1, 7)
ARIMA_ORDER = (1, 0, 1)
CALENDAR_KEYS = ("major", "pre_major", "post_major", "holiday", "payday")


class _Event:
    def __init__(self, name, day, event_type, notes=""):
        self.name = name
        self.start_date = day
        self.end_date = day
        self.event_type = event_type
        self.notes = notes


def score_window(actual, predicted):
    """MAE and RMSE include days with zero sales. WAPE has no per-day division.

    WAPE is the sum of absolute errors divided by the sum of actual units.
    When the product sold nothing across the whole test window, that
    denominator is zero and WAPE is left undefined.
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if len(actual) != len(predicted) or len(actual) == 0:
        raise ValueError("Actual and predicted test windows must be the same length.")
    error = predicted - actual
    absolute = np.abs(error)
    sold = float(np.sum(actual))
    wape = None if sold <= 0 else float(np.sum(absolute) / sold * 100.0)
    return {
        "mae": float(np.mean(absolute)),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "wape": wape,
        "sold": sold,
        "forecast_total": float(np.sum(predicted)),
        "absolute_error_sum": float(np.sum(absolute)),
        "zero_actual_days": int(np.sum(actual == 0)),
    }


def _day_columns(frame):
    columns = [column for column in frame.columns if str(column).startswith("d_")]
    return sorted(columns, key=lambda name: int(name.split("_")[1]))


def _load_store():
    sales_path = SOURCE / "sales_train_validation.csv"
    calendar_path = SOURCE / "calendar.csv"
    if not sales_path.exists() or not calendar_path.exists():
        raise ValueError("The Walmart files are not in data/m5.")
    calendar = pd.read_csv(
        calendar_path,
        usecols=["d", "date", "event_name_1", "event_name_2", "snap_CA"],
        parse_dates=["date"],
    )
    header = pd.read_csv(sales_path, nrows=0)
    day_cols = _day_columns(header)
    usecols = ["item_id", "dept_id", "cat_id", "store_id"] + day_cols
    parts = []
    for chunk in pd.read_csv(sales_path, usecols=usecols, chunksize=3000):
        part = chunk.loc[chunk["store_id"] == STORE_ID]
        if len(part):
            parts.append(part)
    if not parts:
        raise ValueError(f"{STORE_ID} is not in sales_train_validation.csv.")
    sales = pd.concat(parts, ignore_index=True)
    if sales["item_id"].duplicated().any():
        raise ValueError(f"{STORE_ID} has more than one row for an item.")
    by_day = calendar.set_index("d")
    dates = [by_day.loc[column, "date"].date() for column in day_cols]
    events = _ca_events(calendar)
    return sales, day_cols, dates, events


def _ca_events(calendar):
    events = []
    for record in calendar.itertuples(index=False):
        day = record.date.date() if isinstance(record.date, datetime) else record.date
        for name in (record.event_name_1, record.event_name_2):
            if not isinstance(name, str) or not name.strip():
                continue
            events.append(_Event(name, day, "major" if name in MAJOR else "holiday"))
        if int(record.snap_CA or 0) == 1:
            events.append(_Event("SNAP CA", day, "payday", notes="CA"))
    return events


def _pattern_frame(sales, day_cols):
    train_cols = day_cols[:-HOLDOUT_DAYS]
    values = sales[train_cols].to_numpy(dtype=float)
    zero_fraction = (values == 0).mean(axis=1)
    mean = values.mean(axis=1)
    positive_days = (values > 0).sum(axis=1)
    return pd.DataFrame(
        {
            "item_id": sales["item_id"].astype(str).to_numpy(),
            "dept_id": sales["dept_id"].astype(str).to_numpy(),
            "cat_id": sales["cat_id"].astype(str).to_numpy(),
            "train_mean": mean,
            "train_zero_fraction": zero_fraction,
            "train_positive_days": positive_days,
        }
    )


def _pick_closest(band, target, used):
    rest = band.loc[~band["item_id"].isin(used)].copy()
    rest["distance"] = (rest["train_mean"] - target).abs()
    rest = rest.sort_values(["distance", "item_id"])
    return rest.iloc[0]


def select_sample(profile):
    """Three products from each demand band, chosen before any model is fit.

    Band statistics use only the training days. Inside a band, the three
    products are those closest to the 25th, 50th, and 75th percentile of
    average daily sales. Ties go to the smaller item id.
    """
    bands = (
        (
            "regular",
            "Sells on most training days",
            (profile["train_zero_fraction"] <= 0.20) & (profile["train_mean"] >= 1),
        ),
        (
            "intermittent",
            "Many training days with no sale, and still dozens of sale days",
            (profile["train_zero_fraction"] >= 0.45)
            & (profile["train_zero_fraction"] <= 0.75)
            & (profile["train_positive_days"] >= 40),
        ),
        (
            "sparse",
            "Most training days are zero, with at least 15 sale days",
            (profile["train_zero_fraction"] >= 0.90) & (profile["train_positive_days"] >= 15),
        ),
    )
    chosen = []
    counts = {}
    for pattern, description, mask in bands:
        band = profile.loc[mask]
        counts[pattern] = int(len(band))
        if band.empty:
            continue
        targets = np.quantile(band["train_mean"], [0.25, 0.50, 0.75])
        roles = ("lower", "middle", "upper")
        used = set()
        for target, role in zip(targets, roles):
            row = _pick_closest(band, float(target), used)
            used.add(row["item_id"])
            chosen.append(
                {
                    "item_id": row["item_id"],
                    "dept_id": row["dept_id"],
                    "cat_id": row["cat_id"],
                    "pattern": pattern,
                    "pattern_description": description,
                    "role": role,
                    "representative": role == "middle",
                    "train_mean": float(row["train_mean"]),
                    "train_zero_fraction": float(row["train_zero_fraction"]),
                    "train_positive_days": int(row["train_positive_days"]),
                }
            )
    return chosen, counts


def _calendar_exog(dates, events):
    rows = []
    for day in dates:
        features = day_features(day, events)
        rows.append([features[key] for key in CALENDAR_KEYS])
    matrix = np.asarray(rows, dtype=float)
    keep = matrix[: len(dates) - HOLDOUT_DAYS].std(axis=0) > 0
    if not keep.any():
        return None, None, []
    names = [key for key, used in zip(CALENDAR_KEYS, keep) if used]
    return matrix[:-HOLDOUT_DAYS, keep], matrix[-HOLDOUT_DAYS:, keep], names


def _statespace(train_qty, order, seasonal_order=None, train_exog=None, future_exog=None, steps=None):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    steps = steps if steps is not None else HOLDOUT_DAYS
    model = SARIMAX(
        np.asarray(train_qty, dtype=float),
        exog=train_exog,
        order=order,
        seasonal_order=seasonal_order or (0, 0, 0, 0),
        enforce_stationarity=True,
        enforce_invertibility=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = model.fit(disp=False, maxiter=200, method="lbfgs")
    raw = np.asarray(fitted.forecast(steps, exog=future_exog), dtype=float)
    if not np.isfinite(raw).all():
        raise ValueError("The forecast was not a finite number.")
    clipped = np.clip(raw, 0.0, None)
    converged = bool(getattr(fitted, "mle_retvals", {}).get("converged", False))
    fitted_vals = np.asarray(fitted.fittedvalues, dtype=float)
    return clipped, converged, int(np.sum(raw < 0)), fitted_vals


def _round_block(block):
    def round_or_none(value, digits):
        if value is None:
            return None
        return round(float(value), digits)

    forecast = block.get("forecast")
    return {
        "mae": round_or_none(block.get("mae"), 4),
        "rmse": round_or_none(block.get("rmse"), 4),
        "wape": round_or_none(block.get("wape"), 2),
        "sold": round_or_none(block.get("sold"), 2),
        "forecast_total": round_or_none(block.get("forecast_total"), 2),
        "absolute_error_sum": block.get("absolute_error_sum"),
        "zero_actual_days": block.get("zero_actual_days"),
        "train_mae": round_or_none(block.get("train_mae"), 4),
        "train_rmse": round_or_none(block.get("train_rmse"), 4),
        "train_wape": round_or_none(block.get("train_wape"), 2),
        "forecast": None if forecast is None else [round(float(value), 4) for value in forecast],
        "converged": block.get("converged"),
        "clipped_days": block.get("clipped_days"),
        "error": block.get("error"),
    }


def _attach_train(block, train_block):
    if not train_block or train_block.get("error"):
        return block
    block["train_mae"] = train_block.get("mae")
    block["train_rmse"] = train_block.get("rmse")
    block["train_wape"] = train_block.get("wape")
    return block


def _remember(blocks, name, actual, forecast, **extra):
    blocks[name] = {**score_window(actual, forecast), "forecast": list(forecast), **extra}


def _score_series(values, dates, events):
    train = list(zip(dates[:-HOLDOUT_DAYS], [float(value) for value in values[:-HOLDOUT_DAYS]]))
    test_dates = dates[-HOLDOUT_DAYS:]
    actual = [float(value) for value in values[-HOLDOUT_DAYS:]]
    train_qty = values[:-HOLDOUT_DAYS]
    blocks = {}
    train_scores = in_sample_scores(train, events)
    fitted = (
        ("Ridge regression", lambda: _ridge(train, test_dates, train, events)),
        ("XGBoost", lambda: _xgboost(train, test_dates, train, events)),
        ("Weekday average", lambda: _weekday(train, test_dates)),
        ("Seasonal naive", lambda: _seasonal_naive(train, test_dates)),
        ("Holt-Winters", lambda: _holt_winters(train, HOLDOUT_DAYS)),
        ("90-day P90", lambda: _p90_90day(train, test_dates)),
    )
    for name, predict in fitted:
        try:
            _remember(blocks, name, actual, predict())
            _attach_train(blocks[name], train_scores.get(name))
        except Exception as exc:
            blocks[name] = {"error": str(exc), "forecast": None}
    try:
        train_exog, future_exog, names = _calendar_exog(dates, events)
        if train_exog is None:
            raise ValueError("Calendar columns had no variation in the training window.")
        forecast, converged, clipped, fitted_vals = _statespace(
            train_qty, SARIMA_ORDER, SARIMA_SEASONAL, train_exog, future_exog
        )
        _remember(
            blocks,
            "SARIMA + holiday calendar",
            actual,
            forecast,
            converged=converged,
            clipped_days=clipped,
            exog=names,
        )
        mask = np.isfinite(fitted_vals)
        if mask.any():
            _attach_train(
                blocks["SARIMA + holiday calendar"],
                score_window(np.asarray(train_qty, dtype=float)[mask], np.clip(fitted_vals[mask], 0.0, None)),
            )
    except Exception as exc:
        blocks["SARIMA + holiday calendar"] = {"error": str(exc), "forecast": None}
    try:
        forecast, converged, clipped, fitted_vals = _statespace(train_qty, SARIMA_ORDER, SARIMA_SEASONAL)
        _remember(
            blocks,
            "SARIMA, weekly only",
            actual,
            forecast,
            converged=converged,
            clipped_days=clipped,
        )
        mask = np.isfinite(fitted_vals)
        if mask.any():
            _attach_train(
                blocks["SARIMA, weekly only"],
                score_window(np.asarray(train_qty, dtype=float)[mask], np.clip(fitted_vals[mask], 0.0, None)),
            )
    except Exception as exc:
        blocks["SARIMA, weekly only"] = {"error": str(exc), "forecast": None}
    try:
        forecast, converged, clipped, fitted_vals = _statespace(train_qty, ARIMA_ORDER)
        _remember(blocks, "ARIMA", actual, forecast, converged=converged, clipped_days=clipped)
        mask = np.isfinite(fitted_vals)
        if mask.any():
            _attach_train(
                blocks["ARIMA"],
                score_window(np.asarray(train_qty, dtype=float)[mask], np.clip(fitted_vals[mask], 0.0, None)),
            )
    except Exception as exc:
        blocks["ARIMA"] = {"error": str(exc), "forecast": None}
    return {name: _round_block(blocks[name]) for name in MODEL_NAMES}, actual


def _summarize(products):
    # Fair shop-level WAPE uses products scored by every model that produced at
    # least one success. Fully failed models (e.g. holiday SARIMA with no calendar)
    # are excluded from that intersection so they do not wipe the fair set.
    scored_sets = []
    for name in MODEL_NAMES:
        ok = {
            product["item_id"]
            for product in products
            if not (product["models"][name].get("error") or product["models"][name].get("mae") is None)
        }
        if ok:
            scored_sets.append(ok)
    common_ids = set.intersection(*scored_sets) if scored_sets else set()

    summary = []
    for name in MODEL_NAMES:
        rows = []
        failed_names = []
        for product in products:
            block = product["models"][name]
            if block.get("error") or block.get("mae") is None:
                failed_names.append(product.get("name") or product["item_id"])
                continue
            rows.append(block)
        defined = [row for row in rows if row.get("wape") is not None]
        sold = sum(row["sold"] for row in rows)
        absolute = sum(row["absolute_error_sum"] or 0 for row in rows)
        fair_rows = [
            product["models"][name]
            for product in products
            if product["item_id"] in common_ids
            and not (product["models"][name].get("error") or product["models"][name].get("mae") is None)
        ]
        fair_sold = sum((row.get("sold") or 0) for row in fair_rows)
        fair_abs = sum(row.get("absolute_error_sum") or 0 for row in fair_rows)
        train_defined = [row for row in rows if row.get("train_wape") is not None]
        summary.append(
            {
                "name": name,
                "products_scored": len(rows),
                "products_failed": len(products) - len(rows),
                "failed_products": failed_names,
                "mean_mae": round(float(np.mean([row["mae"] for row in rows])), 4) if rows else None,
                "mean_rmse": round(float(np.mean([row["rmse"] for row in rows])), 4) if rows else None,
                "mean_wape": round(float(np.mean([row["wape"] for row in defined])), 2) if defined else None,
                "mean_train_wape": (
                    round(float(np.mean([row["train_wape"] for row in train_defined])), 2)
                    if train_defined
                    else None
                ),
                "wape_products": len(defined),
                "volume_weighted_wape": round(absolute / sold * 100.0, 2) if sold > 0 else None,
                "fair_products": len(fair_rows),
                "fair_volume_weighted_wape": (
                    round(fair_abs / fair_sold * 100.0, 2) if fair_sold > 0 and fair_rows else None
                ),
                "sold": round(sold, 2) if rows else None,
                "forecast_total": round(sum(row["forecast_total"] or 0 for row in rows), 2) if rows else None,
                "comparable": len(rows) == len(products),
            }
        )
    return summary


def evaluation_winner(payload):
    """Pick the chart model from the evaluation suite.

    Prefer models that scored every product (comparable sold totals), then lowest
    volume-weighted WAPE. Falls back to the best among partial successes.
    """
    rows = [
        row
        for row in payload.get("summary", [])
        if row.get("volume_weighted_wape") is not None
    ]
    if not rows:
        return None
    full = [row for row in rows if row.get("products_failed", 0) == 0]
    pool = full or rows
    return min(pool, key=lambda row: row["volume_weighted_wape"])["name"]


def predict_statespace_window(series, dates, events, with_calendar=False):
    """Forward SARIMA/ARIMA forecasts for the Forecast tab when that model wins."""
    if not series or not dates:
        return [0.0] * len(dates)
    history_dates = [day for day, _ in series]
    train_qty = [float(qty) for _, qty in series]
    steps = len(dates)
    if with_calendar:
        all_dates = history_dates + list(dates)
        matrix = []
        for day in all_dates:
            features = day_features(day, events)
            matrix.append([features[key] for key in CALENDAR_KEYS])
        matrix = np.asarray(matrix, dtype=float)
        keep = matrix[: len(history_dates)].std(axis=0) > 0
        if not keep.any():
            raise ValueError("Calendar columns had no variation in the training window.")
        train_exog = matrix[: len(history_dates), keep]
        future_exog = matrix[len(history_dates) :, keep]
        forecast, _converged, _clipped, _fitted = _statespace(
            train_qty, SARIMA_ORDER, SARIMA_SEASONAL, train_exog, future_exog, steps=steps
        )
        return [float(value) for value in forecast]
    forecast, _converged, _clipped, _fitted = _statespace(
        train_qty, SARIMA_ORDER, SARIMA_SEASONAL, steps=steps
    )
    return [float(value) for value in forecast]


def _chart(product, dates, actual_full, test_actual):
    train_dates = dates[:-HOLDOUT_DAYS]
    plot_dates = train_dates[-HISTORY_PLOT_DAYS:] + dates[-HOLDOUT_DAYS:]
    plot_actual = [float(value) for value in actual_full[-HISTORY_PLOT_DAYS - HOLDOUT_DAYS :]]
    gap = [None] * HISTORY_PLOT_DAYS
    series = {}
    for name, key in (
        ("Ridge regression", "ridge"),
        ("XGBoost", "xgboost"),
        ("SARIMA + holiday calendar", "sarima"),
    ):
        forecast = product["models"][name].get("forecast")
        series[key] = gap + (forecast if forecast else [None] * HOLDOUT_DAYS)
    test_rows = []
    for index, day in enumerate(dates[-HOLDOUT_DAYS:]):
        test_rows.append(
            {
                "date": day.isoformat(),
                "label": f"{day.day} {day.strftime('%b')}",
                "actual": round(test_actual[index], 2),
                "ridge": _point(product, "Ridge regression", index),
                "xgboost": _point(product, "XGBoost", index),
                "sarima": _point(product, "SARIMA + holiday calendar", index),
            }
        )
    return {
        "labels": [f"{day.day} {day.strftime('%b')}" for day in plot_dates],
        "actual": [round(value, 2) for value in plot_actual],
        "ridge": series["ridge"],
        "xgboost": series["xgboost"],
        "sarima": series["sarima"],
        "test_rows": test_rows,
        "test_starts": f"{dates[-HOLDOUT_DAYS].day} {dates[-HOLDOUT_DAYS].strftime('%b')}",
    }


def _point(product, name, index):
    forecast = product["models"][name].get("forecast")
    if not forecast:
        return None
    return round(float(forecast[index]), 2)


def evaluate():
    sales, day_cols, dates, events = _load_store()
    if len(dates) <= HOLDOUT_DAYS + 40:
        raise ValueError("The M5 sales file does not cover a 28-day test window.")
    profile = _pattern_frame(sales, day_cols)
    sample, counts = select_sample(profile)
    if len(sample) < 9:
        raise ValueError("The demand bands did not yield nine CA_2 products.")
    by_id = sales.set_index("item_id")
    products = []
    for spec in sample:
        print(f"Scoring {spec['item_id']} ({spec['pattern']})", flush=True)
        values = by_id.loc[spec["item_id"], day_cols].to_numpy(dtype=float)
        models, test_actual = _score_series(values, dates, events)
        product = {
            **spec,
            "train_mean": round(spec["train_mean"], 3),
            "train_zero_fraction": round(spec["train_zero_fraction"], 3),
            "test_zero_days": int(np.sum(values[-HOLDOUT_DAYS:] == 0)),
            "test_units": round(float(np.sum(values[-HOLDOUT_DAYS:])), 2),
            "models": models,
        }
        if spec["representative"]:
            product["chart"] = _chart(product, dates, values, test_actual)
        products.append(product)
    payload = {
        "store_id": STORE_ID,
        "files": ["sales_train_validation.csv", "calendar.csv"],
        "items_in_store": int(len(profile)),
        "band_counts": counts,
        "train_start": dates[0].isoformat(),
        "train_end": dates[-HOLDOUT_DAYS - 1].isoformat(),
        "test_start": dates[-HOLDOUT_DAYS].isoformat(),
        "test_end": dates[-1].isoformat(),
        "horizon_days": HOLDOUT_DAYS,
        "sarima_order": list(SARIMA_ORDER),
        "sarima_seasonal_order": list(SARIMA_SEASONAL),
        "selection_rule": (
            "Training days only, before the last 28 dates. Regular: zero-sale fraction "
            "at most 0.20 and mean sales at least 1. Intermittent: zero-sale fraction "
            "from 0.45 to 0.75 and at least 40 sale days. Sparse: zero-sale fraction "
            "at least 0.90 and at least 15 sale days. Within each band, the products "
            "closest to the 25th, 50th, and 75th percentile of mean daily sales."
        ),
        "metric_definitions": {
            "mae": "Average absolute difference between predicted and actual daily sales, including days when the actual sale is zero.",
            "rmse": "Square root of the average squared error. A large miss counts more than a small one.",
            "wape": "Sum of absolute errors divided by total units actually sold in the 28 test days, in percent. Undefined when those 28 days sold nothing, because the denominator would be zero.",
        },
        "leakage_notes": [
            "Each model is fit only on days through the day before the test window.",
            "The 28 test days are forecast from that origin. Later test days use the model's own earlier predictions as lags, not the actual test sales.",
            "Holiday and SNAP California flags for the test dates come from calendar.csv. Those dates were known before the sales happened.",
            "Ridge scales its features with a scaler fit on the training rows only.",
            "Which products to include was decided from training-day demand, not from test-day error.",
        ],
        "products": products,
        "summary": _summarize(products),
        "created_on": date.today().isoformat(),
    }
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(payload, indent=2))
    return payload


def rescore_one_year():
    """Refit the same nine products on the 365 days before the same 28-day test."""
    if not RESULT_PATH.exists():
        raise ValueError("Score the nine products once before shortening the training window.")
    previous = json.loads(RESULT_PATH.read_text())
    archive = RESULT_PATH.with_name("ca2_product_results_five_year.json")
    if not archive.exists():
        archive.write_text(json.dumps(previous, indent=2))
    three_models = RESULT_PATH.with_name("ca2_product_results_one_year_three_models.json")
    if not three_models.exists():
        three_models.write_text(json.dumps(previous, indent=2))
    frame, day_cols, dates, _calendar = _selected_frame()
    events = _ca_events(_calendar)
    keep = TRAIN_DAYS + HOLDOUT_DAYS
    dates = dates[-keep:]
    day_cols = day_cols[-keep:]
    by_id = frame.set_index("item_id")
    saved = {row["item_id"]: row for row in previous["products"]}
    products = []
    for spec in CATALOG:
        prior = saved.get(spec["item_id"], {})
        print(f"Scoring {spec['item_id']} on one year", flush=True)
        row = by_id.loc[spec["item_id"]]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        values = row[day_cols].to_numpy(dtype=float)
        train_values = values[:-HOLDOUT_DAYS]
        zero_fraction = float(np.mean(train_values == 0))
        if zero_fraction <= 0.20:
            pattern, description = "regular", "Sells on most training days"
        elif zero_fraction >= 0.90:
            pattern, description = "sparse", "Most training days are zero"
        else:
            pattern, description = "intermittent", "Many training days with no sale"
        models, test_actual = _score_series(values, dates, events)
        product = {
            "item_id": spec["item_id"],
            "dept_id": prior.get("dept_id") or str(row["dept_id"]),
            "cat_id": prior.get("cat_id") or str(row["cat_id"]),
            "pattern": pattern,
            "pattern_description": description,
            "role": prior.get("role", "added"),
            "representative": bool(prior.get("representative", False)),
            "train_mean": round(float(np.mean(train_values)), 3),
            "train_zero_fraction": round(float(np.mean(train_values == 0)), 3),
            "train_positive_days": int(np.sum(train_values > 0)),
            "test_zero_days": int(np.sum(values[-HOLDOUT_DAYS:] == 0)),
            "test_units": round(float(np.sum(values[-HOLDOUT_DAYS:])), 2),
            "models": models,
        }
        if prior.get("representative"):
            product["chart"] = _chart(product, dates, values, test_actual)
        products.append(product)
    payload = {
        **{key: previous[key] for key in ("store_id", "files", "items_in_store", "band_counts", "selection_rule", "metric_definitions", "sarima_order", "sarima_seasonal_order")},
        "train_days": TRAIN_DAYS,
        "train_start": dates[0].isoformat(),
        "train_end": dates[-HOLDOUT_DAYS - 1].isoformat(),
        "test_start": dates[-HOLDOUT_DAYS].isoformat(),
        "test_end": dates[-1].isoformat(),
        "horizon_days": HOLDOUT_DAYS,
        "leakage_notes": [
            "Each model is fit only on the 365 days before the test window.",
            "The 28 test days are forecast from that origin. Later test days use the model's own earlier predictions as lags, not the actual test sales.",
            "Holiday and SNAP California flags for the test dates come from calendar.csv.",
            "Frozen dinner and the jigsaw puzzle were replaced with cereal and trash bags, chosen because those two had stock in the last two weeks. The other seven products are unchanged.",
        ],
        "products": products,
        "summary": _summarize(products),
        "five_year_summary": previous.get("summary"),
        "created_on": date.today().isoformat(),
    }
    RESULT_PATH.write_text(json.dumps(payload, indent=2))
    return payload


def rescore_p90_from_db(company):
    """Add or refresh the 90-day P90 row using Walmart sales already in the database.

    The large M5 CSV files are not required. Existing model scores stay as they are.
    """
    from planner.models import Product

    if not RESULT_PATH.exists():
        raise ValueError("Walmart product scores are missing. Load the catalogue first.")
    payload = json.loads(RESULT_PATH.read_text())
    by_id = {row["item_id"]: row for row in payload["products"]}
    holdout = int(payload.get("horizon_days") or HOLDOUT_DAYS)
    for spec in CATALOG:
        product = company.products.filter(catalogue="walmart", sku=spec["sku"]).first()
        if product is None:
            raise ValueError(f"Walmart product {spec['sku']} is not in the database.")
        series = list(
            product.sales.order_by("date").values_list("date", "quantity")
        )
        if len(series) <= holdout + 40:
            raise ValueError(f"{spec['name']} does not have enough daily sales for a holdout.")
        train = [(day, float(qty)) for day, qty in series[:-holdout]]
        test = series[-holdout:]
        actual = [float(qty) for _, qty in test]
        test_dates = [day for day, _ in test]
        forecast = _p90_90day(train, test_dates)
        block = _round_block({**score_window(actual, forecast), "forecast": forecast})
        detail = by_id[spec["item_id"]]
        detail["models"]["90-day P90"] = block
    payload["summary"] = _summarize(payload["products"])
    payload["leakage_notes"] = list(payload.get("leakage_notes") or [])
    note = (
        "90-day P90 uses only the last 90 training days before the test window and "
        "predicts each test day as that window's 90th percentile. It is a production-style "
        "fallback for short or spiky history, scored separately from the other models."
    )
    if note not in payload["leakage_notes"]:
        payload["leakage_notes"].append(note)
    payload["created_on"] = date.today().isoformat()
    RESULT_PATH.write_text(json.dumps(payload, indent=2))
    return payload


CATALOG = (
    {"item_id": "HOUSEHOLD_1_425", "sku": "CA_TOWELS", "name": "Paper towels", "category": "Household"},
    {"item_id": "FOODS_2_371", "sku": "CA_BREAD", "name": "Sandwich bread", "category": "Foods"},
    {"item_id": "FOODS_1_173", "sku": "CA_JUICE", "name": "Bottled juice", "category": "Foods"},
    {"item_id": "HOUSEHOLD_1_079", "sku": "CA_SOAP", "name": "Dish soap", "category": "Household"},
    {"item_id": "FOODS_3_065", "sku": "CA_SAUCE", "name": "Pasta sauce", "category": "Foods"},
    {"item_id": "FOODS_2_202", "sku": "CA_BARS", "name": "Snack bars", "category": "Foods"},
    {"item_id": "FOODS_3_284", "sku": "CA_BEANS", "name": "Canned beans", "category": "Foods"},
    {"item_id": "FOODS_1_023", "sku": "CA_CEREAL", "name": "Cereal", "category": "Foods"},
    {"item_id": "HOUSEHOLD_1_473", "sku": "CA_BAGS", "name": "Trash bags", "category": "Household"},
)
STORE_SCORE_PATH = RESULT_PATH.parent / "store_aggregate_scores.json"


def item_id_for_sku(sku):
    for row in CATALOG:
        if row["sku"] == sku:
            return row["item_id"]
    return None


def _archive_store_scores(company):
    from planner.models import Product

    skus = set(company.products.filter(catalogue="walmart").values_list("sku", flat=True))
    store_ids = {f"{state}_{index}" for state in ("CA", "TX", "WI") for index in range(1, 5)}
    if not skus & store_ids:
        return
    run = company.forecast_runs.filter(catalogue="walmart").first()
    if run is None:
        return
    STORE_SCORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STORE_SCORE_PATH.write_text(
        json.dumps(
            {
                "kind": "store totals",
                "as_of": run.as_of.isoformat() if run.as_of else None,
                "chosen_model": run.chosen_model,
                "model_scores": run.model_scores,
                "stores": sorted(skus),
            },
            indent=2,
        )
    )


def _selected_frame():
    sales_path = SOURCE / "sales_train_validation.csv"
    calendar_path = SOURCE / "calendar.csv"
    calendar = pd.read_csv(calendar_path, parse_dates=["date"])
    day_cols = _day_columns(pd.read_csv(sales_path, nrows=0))
    wanted = {row["item_id"] for row in CATALOG}
    parts = []
    usecols = ["item_id", "dept_id", "cat_id", "store_id"] + day_cols
    for chunk in pd.read_csv(sales_path, usecols=usecols, chunksize=3000):
        part = chunk[(chunk["store_id"] == STORE_ID) & (chunk["item_id"].isin(wanted))]
        if len(part):
            parts.append(part)
    if not parts:
        raise ValueError("The nine CA_2 products were not found in the sales file.")
    frame = pd.concat(parts, ignore_index=True)
    by_day = calendar.set_index("d")
    dates = [by_day.loc[column, "date"].date() for column in day_cols]
    return frame, day_cols, dates, calendar


def _latest_prices():
    path = SOURCE / "sell_prices.csv"
    if not path.exists():
        return {}
    wanted = {row["item_id"] for row in CATALOG}
    latest = {}
    for chunk in pd.read_csv(path, chunksize=250000):
        part = chunk[(chunk["store_id"] == STORE_ID) & (chunk["item_id"].isin(wanted))]
        for record in part.itertuples(index=False):
            previous = latest.get(record.item_id)
            week = int(record.wm_yr_wk)
            if previous is None or week >= previous[0]:
                latest[record.item_id] = (week, float(record.sell_price))
    return {item_id: price for item_id, (_, price) in latest.items()}


def rescore_walmart_from_db(company):
    """Re-score the nine Walmart products from DB sales and align the Forecast chart.

    Does not need the large M5 CSV files. Uses the same 365+28 day window ending at
    the last sale before AS_OF.
    """
    from planner.services.forecast import events_for_product, rebuild_forecast
    from planner.services.walmart import AS_OF

    products = []
    for spec in CATALOG:
        print(f"Rescoring Walmart {spec['name']}", flush=True)
        product = company.products.filter(catalogue="walmart", sku=spec["sku"]).first()
        if product is None:
            raise ValueError(f"Walmart product {spec['sku']} is not loaded.")
        series = [
            (day, float(qty))
            for day, qty in product.sales.filter(date__lt=AS_OF).order_by("date").values_list(
                "date", "quantity"
            )
        ]
        if len(series) < TRAIN_DAYS + HOLDOUT_DAYS:
            raise ValueError(f"{spec['name']} needs {TRAIN_DAYS + HOLDOUT_DAYS} daily sales.")
        window = series[-(TRAIN_DAYS + HOLDOUT_DAYS) :]
        dates = [day for day, _ in window]
        values = [qty for _, qty in window]
        events = events_for_product(product, list(company.events.filter(catalogue="walmart")))
        models, _actual = _score_series(values, dates, events)
        train = values[:-HOLDOUT_DAYS]
        products.append(
            {
                "item_id": spec["item_id"],
                "sku": spec["sku"],
                "name": spec["name"],
                "category": spec["category"],
                "train_mean": round(float(sum(train) / len(train)), 3),
                "test_units": round(float(sum(values[-HOLDOUT_DAYS:])), 2),
                "test_zero_days": int(sum(1 for qty in values[-HOLDOUT_DAYS:] if qty == 0)),
                "models": models,
            }
        )
    ref = [
        (day, float(qty))
        for day, qty in company.products.filter(catalogue="walmart", sku=CATALOG[0]["sku"])
        .first()
        .sales.filter(date__lt=AS_OF)
        .order_by("date")
        .values_list("date", "quantity")
    ][-(TRAIN_DAYS + HOLDOUT_DAYS) :]
    payload = {
        "source": "Walmart M5 Forecasting Accuracy, store CA_2",
        "store_id": STORE_ID,
        "train_days": TRAIN_DAYS,
        "train_start": ref[0][0].isoformat(),
        "train_end": ref[-(HOLDOUT_DAYS + 1)][0].isoformat(),
        "test_start": ref[-HOLDOUT_DAYS][0].isoformat(),
        "test_end": ref[-1][0].isoformat(),
        "horizon_days": HOLDOUT_DAYS,
        "as_of": AS_OF.isoformat(),
        "leakage_notes": [
            "Each model is fit only on the 365 days before the test window.",
            "The 28 test days use the model's own earlier predictions as lags where needed, not the true test sales.",
            "Train WAPE is one-step / fitted performance on the training window for overfitting checks.",
            "The Forecast tab uses the evaluation-suite winner. The same 28-day holdout is used for selection and reporting (selection bias risk noted as a next-step improvement).",
        ],
        "products": products,
        "summary": _summarize(products),
        "created_on": date.today().isoformat(),
    }
    winner = evaluation_winner(payload)
    payload["chart_model"] = winner
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(payload, indent=2))
    run = rebuild_forecast(company, today=AS_OF, catalogue="walmart", force_chosen=winner)
    return payload, run


def load_ca2_catalog(company):
    """Replace the Walmart store rows with the nine CA_2 products and refit the chart."""
    from datetime import timedelta
    from decimal import Decimal

    from django.db import transaction

    from planner.models import Product, Sale
    from planner.services.forecast import rebuild_forecast
    from planner.services.walmart import AS_OF, _create_events

    _archive_store_scores(company)
    frame, day_cols, dates, calendar = _selected_frame()
    prices = _latest_prices()
    recent_start = AS_OF - timedelta(days=14)
    by_id = frame.set_index("item_id")
    series_by_sku = {}
    with transaction.atomic():
        company.forecast_runs.filter(catalogue="walmart").delete()
        company.products.filter(catalogue="walmart").delete()
        company.events.filter(catalogue="walmart").delete()
        _create_events(company, calendar)
        created = []
        for spec in CATALOG:
            quantities = [int(value) for value in by_id.loc[spec["item_id"], day_cols].to_numpy()]
            on_hand = sum(qty for day, qty in zip(dates, quantities) if recent_start <= day < AS_OF)
            price = Decimal(str(round(prices.get(spec["item_id"], 1.0), 2)))
            created.append(
                Product(
                    company=company,
                    catalogue="walmart",
                    sku=spec["sku"],
                    name=spec["name"],
                    category=spec["category"],
                    unit_cost=price,
                    selling_price=price,
                    lead_time_days=7,
                    on_hand=on_hand,
                )
            )
            series_by_sku[spec["sku"]] = list(zip(dates, quantities))
        Product.objects.bulk_create(created)
        saved = {product.sku: product for product in company.products.filter(catalogue="walmart")}
        sales = []
        for sku, series in series_by_sku.items():
            product = saved[sku]
            for day, qty in series:
                sales.append(Sale(product=product, date=day, quantity=max(qty, 0)))
        Sale.objects.bulk_create(sales, batch_size=2000)
    if RESULT_PATH.exists():
        payload = json.loads(RESULT_PATH.read_text())
        winner = evaluation_winner(payload)
        return rebuild_forecast(company, today=AS_OF, catalogue="walmart", force_chosen=winner)
    return rebuild_forecast(company, today=AS_OF, catalogue="walmart")
