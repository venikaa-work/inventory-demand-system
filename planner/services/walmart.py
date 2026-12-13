"""Load Walmart store totals from the public M5 files and forecast from 25 April 2016."""

from datetime import date, timedelta

import pandas as pd
from django.conf import settings
from django.db import transaction

from planner.models import CalendarEvent, Product, Sale
from planner.services.forecast import rebuild_forecast

SOURCE = settings.BASE_DIR / "data" / "m5"
AS_OF = date(2016, 4, 25)
MAJOR = {
    "Christmas",
    "Thanksgiving",
    "NewYear",
    "Easter",
    "IndependenceDay",
    "SuperBowl",
    "LaborDay",
    "MemorialDay",
}
STATE_NAMES = {"CA": "California", "TX": "Texas", "WI": "Wisconsin"}


def load_walmart(company):
    sales_path = SOURCE / "sales_train_validation.csv"
    calendar_path = SOURCE / "calendar.csv"
    if not sales_path.exists() or not calendar_path.exists():
        raise ValueError("The Walmart files are not in data/m5.")

    calendar = pd.read_csv(calendar_path, parse_dates=["date"])
    day_cols = [f"d_{index}" for index in range(1, 1914)]
    totals = None
    for chunk in pd.read_csv(sales_path, chunksize=4000):
        grouped = chunk.groupby("store_id")[day_cols].sum()
        totals = grouped if totals is None else totals.add(grouped, fill_value=0)

    by_day = calendar.set_index("d")
    dates = [by_day.loc[column, "date"].date() for column in day_cols]
    recent_start = AS_OF - timedelta(days=14)

    with transaction.atomic():
        company.forecast_runs.filter(catalogue="walmart").delete()
        company.products.filter(catalogue="walmart").delete()
        company.events.filter(catalogue="walmart").delete()
        _create_events(company, calendar)
        products = []
        for store_id, row in totals.iterrows():
            state = store_id.split("_")[0]
            recent = int(row.loc[[column for column, day in zip(day_cols, dates) if recent_start <= day < AS_OF]].sum())
            products.append(
                Product(
                    company=company,
                    catalogue="walmart",
                    sku=store_id,
                    name=f"{STATE_NAMES[state]} store {store_id.split('_')[1]}",
                    category=STATE_NAMES[state],
                    unit_cost="1.00",
                    selling_price="1.00",
                    lead_time_days=7,
                    on_hand=recent,
                )
            )
        Product.objects.bulk_create(products)
        saved = {product.sku: product for product in company.products.filter(catalogue="walmart")}
        sales = []
        for store_id, row in totals.iterrows():
            product = saved[store_id]
            for column, day in zip(day_cols, dates):
                sales.append(Sale(product=product, date=day, quantity=int(row[column])))
        Sale.objects.bulk_create(sales, batch_size=2000)
    return rebuild_forecast(company, today=AS_OF, catalogue="walmart")


def _create_events(company, calendar):
    rows = []
    for record in calendar.itertuples(index=False):
        day = record.date.date()
        for name in (record.event_name_1, record.event_name_2):
            if not isinstance(name, str) or not name.strip():
                continue
            rows.append(
                CalendarEvent(
                    company=company,
                    catalogue="walmart",
                    name=name,
                    start_date=day,
                    end_date=day,
                    event_type="major" if name in MAJOR else "holiday",
                )
            )
        for state in ("CA", "TX", "WI"):
            if int(getattr(record, f"snap_{state}") or 0) != 1:
                continue
            rows.append(
                CalendarEvent(
                    company=company,
                    catalogue="walmart",
                    name=f"SNAP {state}",
                    start_date=day,
                    end_date=day,
                    event_type="payday",
                    notes=state,
                )
            )
    CalendarEvent.objects.bulk_create(rows, batch_size=2000)
