"""French bakery daily unit sales (Kaggle / Matthieu Gimbert).

Real transaction log for a boulangerie, 2021-01-02 through 2022-09-30.
Aggregated to daily units for eight high-volume articles. Training uses one
year before a 28-day holdout. No shelf count is published.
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

SOURCE = settings.BASE_DIR / "data" / "bakery"
CSV_PATH = SOURCE / "Bakery sales.csv"
RESULT_PATH = SOURCE / "bakery_product_results.json"
AS_OF = date(2022, 10, 1)

# Real article names from the file; display names are the same products in English.
CATALOG = (
    {"article": "TRADITIONAL BAGUETTE", "sku": "BK_TRAD", "name": "Traditional baguette", "category": "Bakery"},
    {"article": "CROISSANT", "sku": "BK_CROIS", "name": "Croissant", "category": "Bakery"},
    {"article": "PAIN AU CHOCOLAT", "sku": "BK_CHOCO", "name": "Pain au chocolat", "category": "Bakery"},
    {"article": "BANETTE", "sku": "BK_BANETTE", "name": "Banette", "category": "Bakery"},
    {"article": "BAGUETTE", "sku": "BK_BAGUETTE", "name": "Baguette", "category": "Bakery"},
    {"article": "CEREAL BAGUETTE", "sku": "BK_CEREAL", "name": "Cereal baguette", "category": "Bakery"},
    {"article": "SPECIAL BREAD", "sku": "BK_SPECIAL", "name": "Special bread", "category": "Bakery"},
    {"article": "BOULE 400G", "sku": "BK_BOULE", "name": "Boule 400g", "category": "Bakery"},
)


def item_id_for_sku(sku):
    for row in CATALOG:
        if row["sku"] == sku:
            return row["article"]
    return None


def _fill_daily(series):
    if not series:
        raise ValueError("No bakery sales for this article.")
    filled = []
    day = min(series)
    last = max(series)
    while day <= last:
        filled.append((day, float(series.get(day, 0.0))))
        day += timedelta(days=1)
    return filled


def _load_all():
    wanted = {row["article"] for row in CATALOG}
    buckets = {article: {} for article in wanted}
    if not CSV_PATH.exists():
        raise ValueError(f"Missing bakery file: {CSV_PATH}")
    with CSV_PATH.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            article = (row.get("article") or "").strip()
            if article not in wanted:
                continue
            try:
                day = datetime.strptime(row["date"][:10], "%Y-%m-%d").date()
                qty = float(row["Quantity"])
            except (TypeError, ValueError, KeyError):
                continue
            if qty <= 0:
                continue
            buckets[article][day] = buckets[article].get(day, 0.0) + qty
    return {article: _fill_daily(series) for article, series in buckets.items()}


def _common_evaluation_end(series_by_article):
    return min(series_by_article[spec["article"]][-1][0] for spec in CATALOG)


def _window(series):
    if len(series) < TRAIN_DAYS + HOLDOUT_DAYS:
        raise ValueError("A bakery article does not cover one year plus a 28-day test.")
    return series[-(TRAIN_DAYS + HOLDOUT_DAYS) :]


def evaluate():
    series_by_article = _load_all()
    aligned_end = _common_evaluation_end(series_by_article)
    products = []
    for spec in CATALOG:
        print(f"Scoring bakery: {spec['name']}", flush=True)
        window = _window(series_by_article[spec["article"]])
        if window[-1][0] != aligned_end:
            raise ValueError(f"Bakery test window misaligned for {spec['name']}.")
        dates = [day for day, _ in window]
        values = [qty for _, qty in window]
        models, _actual = _score_series(values, dates, events=[])
        train = values[:-HOLDOUT_DAYS]
        products.append(
            {
                "item_id": spec["article"],
                "sku": spec["sku"],
                "name": spec["name"],
                "category": spec["category"],
                "article": spec["article"],
                "train_mean": round(float(sum(train) / len(train)), 3),
                "test_units": round(float(sum(values[-HOLDOUT_DAYS:])), 2),
                "test_zero_days": int(sum(1 for qty in values[-HOLDOUT_DAYS:] if qty == 0)),
                "models": models,
            }
        )
    ref = _window(series_by_article[CATALOG[0]["article"]])
    payload = {
        "source": "French bakery daily sales (Matthieu Gimbert / Kaggle)",
        "files": ["Bakery sales.csv"],
        "train_days": TRAIN_DAYS,
        "train_start": ref[0][0].isoformat(),
        "train_end": ref[-(HOLDOUT_DAYS + 1)][0].isoformat(),
        "test_start": ref[-HOLDOUT_DAYS][0].isoformat(),
        "test_end": ref[-1][0].isoformat(),
        "horizon_days": HOLDOUT_DAYS,
        "as_of": AS_OF.isoformat(),
        "evaluation_end": aligned_end.isoformat(),
        "alignment_note": (
            "All eight articles share the same series end (2022-09-30); "
            "each uses the last 393 days, so the 28-day test window matches across products."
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


def load_bakery_catalog(company):
    """Replace only the bakery catalogue. Other shops stay as they are."""
    from django.db import transaction

    from planner.models import Product, Sale
    from planner.services.forecast import rebuild_forecast

    payload = evaluate()
    series_by_article = _load_all()
    with transaction.atomic():
        company.forecast_runs.filter(catalogue="bakery").delete()
        company.products.filter(catalogue="bakery").delete()
        created = []
        for spec in CATALOG:
            created.append(
                Product(
                    company=company,
                    catalogue="bakery",
                    sku=spec["sku"],
                    name=spec["name"],
                    category=spec["category"],
                    unit_cost=Decimal("1.00"),
                    selling_price=Decimal("1.20"),
                    lead_time_days=1,
                    on_hand=0,
                )
            )
        Product.objects.bulk_create(created)
        saved = {product.sku: product for product in company.products.filter(catalogue="bakery")}
        sales = []
        for spec in CATALOG:
            product = saved[spec["sku"]]
            for day, qty in _window(series_by_article[spec["article"]]):
                sales.append(Sale(product=product, date=day, quantity=max(int(round(qty)), 0)))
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
    run = rebuild_forecast(company, today=AS_OF, catalogue="bakery", force_chosen=winner)
    return payload, run
