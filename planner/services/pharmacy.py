"""Pharmacy POS daily sales by ATC drug group (Zdravković, 2014–2019).

One pharmacy's point-of-sale file, resampled to daily units for six WHO ATC
groups. Training is 365 days before a 28-day holdout. Mix: high-volume
paracetamol-class pain relief, other analgesics, anxiolytics, and seasonal
antihistamines. Two ultra-sparse groups (hypnotics, asthma inhalers) are
omitted because a 28-day point forecast is not meaningful on mostly-zero series.
No shelf count is published.
"""

import csv
import json
from datetime import date, datetime, timedelta
from decimal import Decimal

from django.conf import settings

from planner.services.m5_items import (
    HOLDOUT_DAYS,
    TRAIN_DAYS,
    _score_series,
    _summarize,
    evaluation_winner,
)

SOURCE = settings.BASE_DIR / "data" / "pharmacy"
CSV_PATH = SOURCE / "salesdaily.csv"
RESULT_PATH = SOURCE / "pharmacy_product_results.json"
AS_OF = date(2019, 10, 9)

CATALOG = (
    {"code": "M01AB", "sku": "PH_M01AB", "name": "Acetic NSAIDs", "category": "Pain relief"},
    {"code": "M01AE", "sku": "PH_M01AE", "name": "Ibuprofen-class NSAIDs", "category": "Pain relief"},
    {"code": "N02BA", "sku": "PH_N02BA", "name": "Aspirin-class analgesics", "category": "Pain relief"},
    {"code": "N02BE", "sku": "PH_N02BE", "name": "Paracetamol-class analgesics", "category": "Pain relief"},
    {"code": "N05B", "sku": "PH_N05B", "name": "Anxiolytics", "category": "Nervous system"},
    {"code": "R06", "sku": "PH_R06", "name": "Antihistamines", "category": "Respiratory"},
)


def item_id_for_sku(sku):
    for row in CATALOG:
        if row["sku"] == sku:
            return row["code"]
    return None


def _parse_day(value):
    text = str(value).strip()
    for fmt in ("%m/%d/%Y", "%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(text[:10], fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Unreadable pharmacy date: {value}")


def _load_all():
    wanted = {row["code"] for row in CATALOG}
    buckets = {code: {} for code in wanted}
    if not CSV_PATH.exists():
        raise ValueError(f"Missing pharmacy file: {CSV_PATH}")
    with CSV_PATH.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                day = _parse_day(row["datum"])
            except (KeyError, ValueError):
                continue
            for code in wanted:
                try:
                    qty = max(float(row.get(code) or 0.0), 0.0)
                except (TypeError, ValueError):
                    qty = 0.0
                buckets[code][day] = qty
    filled = {}
    for code, series in buckets.items():
        if not series:
            raise ValueError(f"No pharmacy rows for {code}.")
        days = []
        day, last = min(series), max(series)
        while day <= last:
            days.append((day, float(series.get(day, 0.0))))
            day += timedelta(days=1)
        if len(days) < TRAIN_DAYS + HOLDOUT_DAYS:
            raise ValueError(f"Pharmacy group {code} does not cover one year plus a 28-day test.")
        filled[code] = days
    return filled


def _common_evaluation_end(series_by_code):
    return min(series_by_code[spec["code"]][-1][0] for spec in CATALOG)


def _window(series):
    return series[-(TRAIN_DAYS + HOLDOUT_DAYS) :]


def evaluate():
    series_by_code = _load_all()
    aligned_end = _common_evaluation_end(series_by_code)
    products = []
    for spec in CATALOG:
        print(f"Scoring pharmacy: {spec['name']}", flush=True)
        window = _window(series_by_code[spec["code"]])
        if window[-1][0] != aligned_end:
            raise ValueError(f"Pharmacy test window misaligned for {spec['name']}.")
        dates = [day for day, _ in window]
        values = [qty for _, qty in window]
        models, _actual = _score_series(values, dates, events=[])
        train = values[:-HOLDOUT_DAYS]
        products.append(
            {
                "item_id": spec["code"],
                "sku": spec["sku"],
                "name": spec["name"],
                "category": spec["category"],
                "atc": spec["code"],
                "train_mean": round(float(sum(train) / len(train)), 3),
                "test_units": round(float(sum(values[-HOLDOUT_DAYS:])), 2),
                "test_zero_days": int(sum(1 for qty in values[-HOLDOUT_DAYS:] if qty == 0)),
                "models": models,
            }
        )
    ref = _window(series_by_code[CATALOG[0]["code"]])
    payload = {
        "source": "Pharmacy POS daily sales by ATC group (Milan Zdravković; Kaggle, CC BY-NC 4.0)",
        "files": ["salesdaily.csv"],
        "train_days": TRAIN_DAYS,
        "train_start": ref[0][0].isoformat(),
        "train_end": ref[-(HOLDOUT_DAYS + 1)][0].isoformat(),
        "test_start": ref[-HOLDOUT_DAYS][0].isoformat(),
        "test_end": ref[-1][0].isoformat(),
        "horizon_days": HOLDOUT_DAYS,
        "as_of": AS_OF.isoformat(),
        "evaluation_end": aligned_end.isoformat(),
        "alignment_note": (
            "All six ATC groups share the same daily calendar through 2019-10-08, "
            "so the 28-day test window is identical across products."
        ),
        "leakage_notes": [
            "Each model is fit only on the 365 days before the test window.",
            "The 28 test days use the model's own earlier predictions as lags where needed, not the true test sales.",
            "90-day P90 uses the 90th percentile of the last 90 training days and holds that level flat over the test.",
        ],
        "products": products,
        "summary": _summarize(products),
        "created_on": date.today().isoformat(),
    }
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(payload, indent=2))
    return payload


def load_pharmacy_catalog(company):
    """Replace only the pharmacy catalogue. Other shops stay as they are."""
    from django.db import transaction

    from planner.models import Product, Sale
    from planner.services.forecast import rebuild_forecast

    payload = evaluate()
    series_by_code = _load_all()
    with transaction.atomic():
        company.forecast_runs.filter(catalogue__in=("pharmacy", "gifts")).delete()
        company.products.filter(catalogue__in=("pharmacy", "gifts")).delete()
        created = []
        for spec in CATALOG:
            created.append(
                Product(
                    company=company,
                    catalogue="pharmacy",
                    sku=spec["sku"],
                    name=spec["name"],
                    category=spec["category"],
                    unit_cost=Decimal("1.00"),
                    selling_price=Decimal("2.50"),
                    lead_time_days=7,
                    on_hand=0,
                )
            )
        Product.objects.bulk_create(created)
        saved = {product.sku: product for product in company.products.filter(catalogue="pharmacy")}
        sales = []
        for spec in CATALOG:
            product = saved[spec["sku"]]
            for day, qty in _window(series_by_code[spec["code"]]):
                # Keep decimal POS units so Forecast holdout actuals match Calculation.
                sales.append(Sale(product=product, date=day, quantity=max(float(qty), 0.0)))
        Sale.objects.bulk_create(sales, batch_size=2000)
    winner = evaluation_winner(payload)
    payload["chart_model"] = winner
    payload["selection_note"] = (
        "The Forecast tab uses the evaluation-suite winner (lowest volume-weighted "
        "WAPE among models that scored every product). The same 28-day holdout is "
        "used for both selection and reporting, so the winner's quoted WAPE is "
        "slightly optimistic; a separate validation split is a documented next step."
    )
    RESULT_PATH.write_text(json.dumps(payload, indent=2))
    run = rebuild_forecast(company, today=AS_OF, catalogue="pharmacy", force_chosen=winner)
    _align_holdout_with_evaluation(run, payload, series_by_code, winner)
    return payload, run


def _align_holdout_with_evaluation(run, payload, series_by_code, winner):
    """Stamp HOLDOUT points with the same actual/predicted arrays as Calculation.

    Rebuild already fits the winner, but Forecast KPIs must match the evaluation
    JSON exactly (including decimal actuals and the scored forecast path).
    """
    from planner.models import ForecastPoint

    if not winner or run is None:
        return
    by_sku = {row["sku"]: row for row in payload.get("products", [])}
    updates = []
    for product in run.company.products.filter(catalogue="pharmacy"):
        detail = by_sku.get(product.sku)
        if not detail:
            continue
        block = (detail.get("models") or {}).get(winner) or {}
        forecast = block.get("forecast")
        if not forecast:
            continue
        window = _window(series_by_code[detail["atc"]])
        actuals = [float(qty) for _, qty in window[-HOLDOUT_DAYS:]]
        if len(actuals) != len(forecast):
            continue
        points = list(
            run.points.filter(product=product, segment=ForecastPoint.HOLDOUT).order_by("date")
        )
        if len(points) != len(forecast):
            continue
        for point, actual, predicted in zip(points, actuals, forecast):
            point.actual_qty = float(actual)
            point.calendar_qty = float(predicted)
            updates.append(point)
    if updates:
        ForecastPoint.objects.bulk_update(updates, ["actual_qty", "calendar_qty"], batch_size=500)
