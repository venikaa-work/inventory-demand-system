"""MEVGAL dairy daily unit sales (Zenodo 7853252).

Real company sales for seven anonymised yogurt-line products, 2020–2022.
Training uses one year before a 28-day holdout. Names on screen are stand-ins;
the source only publishes product 1…7.
"""

import json
from datetime import date, timedelta

from django.conf import settings

from planner.services.m5_items import (
    HOLDOUT_DAYS,
    TRAIN_DAYS,
    _score_series,
    _summarize,
    evaluation_winner,
)

SOURCE = settings.BASE_DIR / "data" / "dairy"
RESULT_PATH = SOURCE / "dairy_product_results.json"
# Day after the aligned evaluation end (product 5 / common window ends 2022-10-05).
AS_OF = date(2022, 10, 6)

CATALOG = (
    {"code": 1, "sku": "DY_PLAIN", "name": "Plain yogurt", "category": "Dairy"},
    {"code": 2, "sku": "DY_BERRY", "name": "Berry yogurt", "category": "Dairy"},
    {"code": 3, "sku": "DY_GREEK", "name": "Greek yogurt", "category": "Dairy"},
    {"code": 4, "sku": "DY_PEACH", "name": "Peach yogurt", "category": "Dairy"},
    {"code": 5, "sku": "DY_VANILLA", "name": "Vanilla yogurt", "category": "Dairy"},
    {"code": 6, "sku": "DY_POUCH", "name": "Kids yogurt pouch", "category": "Dairy"},
    {"code": 7, "sku": "DY_DRINK", "name": "Drinkable yogurt", "category": "Dairy"},
)

_MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}


def item_id_for_sku(sku):
    for row in CATALOG:
        if row["sku"] == sku:
            return f"PRODUCT_{row['code']}"
    return None


def _month_number(value):
    if isinstance(value, int):
        return value
    text = str(value or "").strip().lower()
    if text.isdigit():
        return int(text)
    return _MONTHS[text]


def _read_product(code):
    import openpyxl

    series = {}
    for year in (2020, 2021, 2022):
        path = SOURCE / f"product {code}" / f"product {code} {year}.xlsx"
        if not path.exists():
            raise ValueError(f"Missing dairy file: {path}")
        rows = list(openpyxl.load_workbook(path, read_only=True, data_only=True).active.iter_rows(values_only=True))
        for row in rows[1:]:
            if not row or row[3] is None or row[0] is None or row[2] is None:
                continue
            try:
                day = date(int(row[2]), _month_number(row[1]), int(row[0]))
                series[day] = max(float(row[3]), 0.0)
            except (TypeError, ValueError, KeyError):
                continue
    if not series:
        raise ValueError(f"No sales rows for dairy product {code}.")
    # Fill missing calendar days with zero so the model window stays daily.
    filled = []
    day = min(series)
    last = max(series)
    while day <= last:
        filled.append((day, series.get(day, 0.0)))
        day += timedelta(days=1)
    return filled


def _common_evaluation_end():
    """Last calendar day usable for every product (shortest series in the catalogue)."""
    return min(_read_product(spec["code"])[-1][0] for spec in CATALOG)


def _through(series, end_day):
    return [(day, qty) for day, qty in series if day <= end_day]


def _window(series, *, end_day=None):
    if end_day is not None:
        series = _through(series, end_day)
    if len(series) < TRAIN_DAYS + HOLDOUT_DAYS:
        raise ValueError("A dairy product does not cover one year plus a 28-day test.")
    return series[-(TRAIN_DAYS + HOLDOUT_DAYS) :]


def _evaluation_window(full):
    """Same 28-day test calendar for all seven products (shop-level WAPE is comparable)."""
    return _window(full, end_day=_common_evaluation_end())


def evaluate():
    products = []
    for spec in CATALOG:
        print(f"Scoring dairy product {spec['code']}: {spec['name']}", flush=True)
        full = _read_product(spec["code"])
        window = _evaluation_window(full)
        dates = [day for day, _ in window]
        values = [qty for _, qty in window]
        models, _actual = _score_series(values, dates, events=[])
        train = values[:-HOLDOUT_DAYS]
        products.append(
            {
                "item_id": f"PRODUCT_{spec['code']}",
                "sku": spec["sku"],
                "name": spec["name"],
                "category": spec["category"],
                "code": spec["code"],
                "train_mean": round(float(sum(train) / len(train)), 3),
                "test_units": round(float(sum(values[-HOLDOUT_DAYS:])), 2),
                "test_zero_days": int(sum(1 for qty in values[-HOLDOUT_DAYS:] if qty == 0)),
                "models": models,
            }
        )
    aligned_end = _common_evaluation_end()
    ref = _evaluation_window(_read_product(1))
    payload = {
        "source": "MEVGAL Dairy Supply Chain Sales Dataset (Zenodo 7853252)",
        "files": ["Product_Sales_Dataset.zip"],
        "train_days": TRAIN_DAYS,
        "train_start": ref[0][0].isoformat(),
        "train_end": ref[-(HOLDOUT_DAYS + 1)][0].isoformat(),
        "test_start": ref[-HOLDOUT_DAYS][0].isoformat(),
        "test_end": ref[-1][0].isoformat(),
        "horizon_days": HOLDOUT_DAYS,
        "as_of": AS_OF.isoformat(),
        "name_note": "Display names are stand-ins. The source publishes anonymised product 1–7 only.",
        "evaluation_end": aligned_end.isoformat(),
        "alignment_note": (
            "Product 5 (Vanilla yogurt) stops on 2022-10-05 in the source file. "
            "All seven products are evaluated on the same last 393 days ending that date "
            "so shop-level WAPE sums the same calendar test window."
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


def load_dairy_catalog(company):
    """Replace only the dairy catalogue. Clothing and Walmart stay as they are."""
    from decimal import Decimal

    from django.db import transaction

    from planner.models import Product, Sale
    from planner.services.forecast import rebuild_forecast

    payload = evaluate()
    by_sku = {row["sku"]: row for row in payload["products"]}
    with transaction.atomic():
        company.forecast_runs.filter(catalogue="dairy").delete()
        company.products.filter(catalogue="dairy").delete()
        created = []
        series_by_sku = {}
        for spec in CATALOG:
            full = _evaluation_window(_read_product(spec["code"]))
            # No true shelf count in this file. Keep 0 so the UI stays sales-only.
            created.append(
                Product(
                    company=company,
                    catalogue="dairy",
                    sku=spec["sku"],
                    name=spec["name"],
                    category=spec["category"],
                    unit_cost=Decimal("1.00"),
                    selling_price=Decimal("1.00"),
                    lead_time_days=7,
                    on_hand=0,
                )
            )
            series_by_sku[spec["sku"]] = full
            by_sku[spec["sku"]]["receipts"] = len(full)
        Product.objects.bulk_create(created)
        saved = {product.sku: product for product in company.products.filter(catalogue="dairy")}
        sales = []
        for sku, series in series_by_sku.items():
            product = saved[sku]
            for day, qty in series:
                # Keep whole units for the Sale model; scoring uses the raw floats.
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
    run = rebuild_forecast(company, today=AS_OF, catalogue="dairy", force_chosen=winner)
    return payload, run
