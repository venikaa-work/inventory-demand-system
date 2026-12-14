"""Offline train-length ablation (90 / 180 / 365) with a fixed 28-day test.

Writes only to data/train_length_ablation.json. Does not touch evaluation JSON,
ForecastRun rows, or UI code paths.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

from django.conf import settings
from django.utils import timezone

from planner.services.m5_items import (
    HOLDOUT_DAYS,
    RESULT_PATH as WALMART_RESULT_PATH,
    evaluation_winner,
    predict_statespace_window,
    score_window,
)
from planner.services.model_suite import _ridge
from planner.services import bakery as bakery_service
from planner.services import dairy as dairy_service
from planner.services import pharmacy as pharmacy_service

TRAIN_LENGTHS = (90, 180, 365)
OUTPUT_PATH = settings.BASE_DIR / "data" / "train_length_ablation.json"


def _dates_between(start: date, end: date):
    day = start
    out = []
    while day <= end:
        out.append(day)
        day += timedelta(days=1)
    return out


def _series_map(full):
    return {day: float(qty) for day, qty in full}


def _window_before(series_map, test_start: date, train_days: int):
    """Last `train_days` calendar days strictly before test_start."""
    end = test_start - timedelta(days=1)
    start = test_start - timedelta(days=train_days)
    rows = []
    day = start
    while day <= end:
        rows.append((day, float(series_map.get(day, 0.0))))
        day += timedelta(days=1)
    return rows


def _test_actuals(series_map, test_start: date, test_end: date):
    rows = []
    for day in _dates_between(test_start, test_end):
        if day not in series_map:
            raise ValueError(f"Missing test actual for {day}")
        rows.append((day, float(series_map[day])))
    return rows


def _predict(winner: str, train, test_dates, events):
    """Run the frozen winner only. No parameter changes. No silent fallbacks."""
    if winner == "Ridge regression":
        if len(train) < 54:
            raise ValueError(
                f"Insufficient history for Ridge (have {len(train)} days; need about 54+)."
            )
        return _ridge(train, test_dates, train, events)
    if winner == "SARIMA + holiday calendar":
        if len(train) < 60:
            raise ValueError(
                f"Insufficient history for SARIMA + holiday (have {len(train)} days)."
            )
        return predict_statespace_window(train, test_dates, events, with_calendar=True)
    raise ValueError(f"Unsupported winner for ablation: {winner}")


def _volume_summary(product_rows):
    scored = [row for row in product_rows if row.get("error") is None]
    failed = [row for row in product_rows if row.get("error") is not None]
    if not scored:
        return {
            "products_scored": 0,
            "products_failed": len(failed),
            "volume_weighted_wape": None,
            "mean_mae": None,
            "mean_rmse": None,
            "sold": None,
            "forecast_total": None,
            "absolute_error_sum": None,
            "failures": failed,
            "products": product_rows,
        }
    sold = sum(row["sold"] for row in scored)
    abs_sum = sum(row["absolute_error_sum"] for row in scored)
    return {
        "products_scored": len(scored),
        "products_failed": len(failed),
        "volume_weighted_wape": round(100.0 * abs_sum / sold, 2) if sold > 0 else None,
        "mean_mae": round(sum(row["mae"] for row in scored) / len(scored), 4),
        "mean_rmse": round(sum(row["rmse"] for row in scored) / len(scored), 4),
        "sold": round(sold, 2),
        "forecast_total": round(sum(row["forecast_total"] for row in scored), 2),
        "absolute_error_sum": round(abs_sum, 4),
        "failures": [{"name": row["name"], "error": row["error"]} for row in failed],
        "products": product_rows,
    }


def _run_shop(name, winner, test_start, test_end, products, events_by_key):
    """products: list of {name, sku, series_map, event_key}."""
    test_dates = _dates_between(test_start, test_end)
    if len(test_dates) != HOLDOUT_DAYS:
        raise ValueError(f"{name}: expected {HOLDOUT_DAYS} test days, got {len(test_dates)}")

    preflight = []
    for spec in products:
        before = sum(1 for day in spec["series_map"] if day < test_start)
        test_present = sum(1 for day in test_dates if day in spec["series_map"])
        preflight.append(
            {
                "name": spec["name"],
                "observations_before_test": before,
                "test_days_present": test_present,
                "enough_for_90": before >= 90,
                "enough_for_180": before >= 180,
                "enough_for_365": before >= 365,
            }
        )
        if test_present != HOLDOUT_DAYS:
            raise ValueError(f"{name}/{spec['name']}: incomplete test window in source/DB")
        if before < 365:
            raise ValueError(f"{name}/{spec['name']}: need ≥365 days before test (have {before})")

    by_train = {}
    for train_days in TRAIN_LENGTHS:
        rows = []
        for spec in products:
            train = _window_before(spec["series_map"], test_start, train_days)
            actual_pairs = _test_actuals(spec["series_map"], test_start, test_end)
            actual = [qty for _, qty in actual_pairs]
            events = events_by_key.get(spec.get("event_key") or spec["name"], [])
            try:
                if len(train) != train_days:
                    raise ValueError(f"Train window length {len(train)} != {train_days}")
                # Leakage guard: train must not include test dates.
                if any(day >= test_start for day, _ in train):
                    raise ValueError("Train window leaked into the test period")
                forecast = _predict(winner, train, test_dates, events)
                if len(forecast) != len(actual):
                    raise ValueError("Forecast length mismatch")
                scored = score_window(actual, forecast)
                rows.append(
                    {
                        "name": spec["name"],
                        "sku": spec.get("sku"),
                        "error": None,
                        "mae": round(scored["mae"], 4),
                        "rmse": round(scored["rmse"], 4),
                        "wape": None if scored["wape"] is None else round(scored["wape"], 2),
                        "sold": round(scored["sold"], 2),
                        "forecast_total": round(scored["forecast_total"], 2),
                        "absolute_error_sum": round(scored["absolute_error_sum"], 4),
                    }
                )
            except Exception as exc:
                rows.append(
                    {
                        "name": spec["name"],
                        "sku": spec.get("sku"),
                        "error": str(exc),
                        "mae": None,
                        "rmse": None,
                        "wape": None,
                        "sold": None,
                        "forecast_total": None,
                        "absolute_error_sum": None,
                    }
                )
        by_train[str(train_days)] = _volume_summary(rows)

    baseline = by_train["365"].get("volume_weighted_wape")
    deltas = {}
    for train_days in TRAIN_LENGTHS:
        wape = by_train[str(train_days)].get("volume_weighted_wape")
        if baseline is None or wape is None:
            deltas[str(train_days)] = None
        else:
            deltas[str(train_days)] = round(wape - baseline, 2)

    return {
        "winner": winner,
        "test_start": test_start.isoformat(),
        "test_end": test_end.isoformat(),
        "holdout_days": HOLDOUT_DAYS,
        "preflight": preflight,
        "by_train_days": by_train,
        "wape_delta_vs_365": deltas,
    }


def _load_dairy_products():
    payload = json.loads(dairy_service.RESULT_PATH.read_text())
    winner = payload.get("chart_model") or evaluation_winner(payload)
    test_start = date.fromisoformat(payload["test_start"])
    test_end = date.fromisoformat(payload["test_end"])
    end = dairy_service._common_evaluation_end()
    products = []
    for spec in dairy_service.CATALOG:
        full = [(day, qty) for day, qty in dairy_service._read_product(spec["code"]) if day <= end]
        products.append(
            {
                "name": spec["name"],
                "sku": spec["sku"],
                "series_map": _series_map(full),
            }
        )
    return "dairy", winner, test_start, test_end, products, {}


def _load_bakery_products():
    payload = json.loads(bakery_service.RESULT_PATH.read_text())
    winner = payload.get("chart_model") or evaluation_winner(payload)
    test_start = date.fromisoformat(payload["test_start"])
    test_end = date.fromisoformat(payload["test_end"])
    raw = bakery_service._load_all()
    products = []
    for spec in bakery_service.CATALOG:
        products.append(
            {
                "name": spec["name"],
                "sku": spec["sku"],
                "series_map": _series_map(raw[spec["article"]]),
            }
        )
    return "bakery", winner, test_start, test_end, products, {}


def _load_pharmacy_products():
    payload = json.loads(pharmacy_service.RESULT_PATH.read_text())
    winner = payload.get("chart_model") or evaluation_winner(payload)
    test_start = date.fromisoformat(payload["test_start"])
    test_end = date.fromisoformat(payload["test_end"])
    raw = pharmacy_service._load_all()
    products = []
    for spec in pharmacy_service.CATALOG:
        products.append(
            {
                "name": spec["name"],
                "sku": spec["sku"],
                "series_map": _series_map(raw[spec["code"]]),
            }
        )
    return "pharmacy", winner, test_start, test_end, products, {}


def _load_walmart_products_from_db(company):
    """Use loaded DB sales (read-only). Raw M5 files are not required."""
    from planner.models import Product, Sale
    from planner.services.forecast import events_for_product

    payload = json.loads(Path(WALMART_RESULT_PATH).read_text())
    winner = payload.get("chart_model") or evaluation_winner(payload)
    test_start = date.fromisoformat(payload["test_start"])
    test_end = date.fromisoformat(payload["test_end"])
    events = list(company.events.filter(catalogue="walmart"))
    products = []
    events_by_key = {}
    for product in company.products.filter(catalogue="walmart").order_by("name"):
        rows = list(
            Sale.objects.filter(product=product).order_by("date").values_list("date", "quantity")
        )
        products.append(
            {
                "name": product.name,
                "sku": product.sku,
                "series_map": {day: float(qty) for day, qty in rows},
                "event_key": product.sku,
            }
        )
        events_by_key[product.sku] = events_for_product(product, events)
    if len(products) != len(payload.get("products", [])):
        raise ValueError(
            f"Walmart DB product count {len(products)} != evaluation JSON "
            f"{len(payload.get('products', []))}"
        )
    return "walmart", winner, test_start, test_end, products, events_by_key


def run_ablation(company, output_path: Path | None = None):
    output_path = Path(output_path or OUTPUT_PATH)
    shops = []
    shops.append(_load_dairy_products())
    shops.append(_load_bakery_products())
    shops.append(_load_pharmacy_products())
    shops.append(_load_walmart_products_from_db(company))

    datasets = {}
    for name, winner, test_start, test_end, products, events_by_key in shops:
        print(f"Ablation {name}: winner={winner} test={test_start}→{test_end}", flush=True)
        datasets[name] = _run_shop(name, winner, test_start, test_end, products, events_by_key)

    payload = {
        "created_on": timezone.localdate().isoformat(),
        "purpose": (
            "Offline research experiment: fixed 28-day test window, train lengths "
            "90/180/365, frozen evaluation winners. Not used by Forecast/Calculation."
        ),
        "train_lengths": list(TRAIN_LENGTHS),
        "holdout_days": HOLDOUT_DAYS,
        "isolation_notes": [
            "Does not modify *_product_results.json.",
            "Does not modify ForecastRun / ForecastPoint / recommendations.",
            "Does not change model hyperparameters.",
            "Walmart series read from DB sales (raw M5 CSV not required for this run).",
        ],
        "datasets": datasets,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2))
    return payload, output_path
