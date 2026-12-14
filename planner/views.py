import json
import math
from collections import defaultdict
from datetime import timedelta

from django.db.models import Max, Min, Sum

from django.contrib import messages
from django.contrib.auth import login
from django.contrib.auth.decorators import login_required
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone

from planner.forms import EventForm, SignUpForm, StockForm, UploadForm
from planner.models import ForecastPoint, Product, Recommendation, Sale
from planner.services.demo import load_demo
from planner.services.forecast import rebuild_forecast, refresh_recommendation
from planner.services import bakery as bakery_service
from planner.services import dairy as dairy_service
from planner.services import pharmacy as pharmacy_service
from planner.services.m5_items import RESULT_PATH as WALMART_RESULT_PATH
from planner.services.m5_items import item_id_for_sku as walmart_item_id_for_sku
from planner.services.train_length_ablation import OUTPUT_PATH as TRAIN_LENGTH_ABLATION_PATH
from planner.services.upload import import_sales

SALES_ONLY = frozenset({"walmart", "dairy", "bakery", "pharmacy"})


def _shop_meta(catalogue):
    if catalogue == "walmart":
        return {
            "currency": "$",
            "date_fmt": "j M Y",
            "product_url_name": "walmart_product",
            "board_url_name": "walmart",
            "sales_only": True,
        }
    if catalogue == "dairy":
        return {
            "currency": "€",
            "date_fmt": "j M Y",
            "product_url_name": "dairy_product",
            "board_url_name": "dairy",
            "sales_only": True,
        }
    if catalogue == "bakery":
        return {
            "currency": "€",
            "date_fmt": "j M Y",
            "product_url_name": "bakery_product",
            "board_url_name": "bakery",
            "sales_only": True,
        }
    if catalogue == "pharmacy":
        return {
            "currency": "€",
            "date_fmt": "j M Y",
            "product_url_name": "pharmacy_product",
            "board_url_name": "pharmacy",
            "sales_only": True,
        }
    return {
        "currency": "₹",
        "date_fmt": "j M",
        "product_url_name": "product",
        "board_url_name": "dashboard",
        "sales_only": False,
    }


def _score_panels(product, result_path, item_id_fn):
    empty = {
        "ca2_summary": [],
        "ca2_models": [],
        "eval_chart_model": None,
        "selection_note": "",
        "eval_test_period": "",
        "alignment_note": "",
        "wape_chart": {"labels": [], "values": []},
        "chart_model_choices": [],
    }
    if product is None or not result_path.exists():
        return empty
    payload = json.loads(result_path.read_text())
    item_id = item_id_fn(product.sku)
    detail = next((row for row in payload.get("products", []) if row["item_id"] == item_id), None)
    if detail is None:
        return empty
    summary = []
    for row in payload.get("summary", []):
        summary.append({**row, **_totals(row.get("forecast_total"), row.get("sold"))})
    models = []
    for row in summary:
        block = detail["models"].get(row["name"]) or {}
        models.append({"name": row["name"], **block, **_totals(block.get("forecast_total"), block.get("sold"))})
    chart_rows = [
        row
        for row in summary
        if row.get("fair_volume_weighted_wape") is not None or row.get("volume_weighted_wape") is not None
    ]
    chart_rows.sort(
        key=lambda row: row.get("fair_volume_weighted_wape")
        if row.get("fair_volume_weighted_wape") is not None
        else row.get("volume_weighted_wape")
    )
    return {
        "ca2_summary": summary,
        "ca2_models": models,
        "eval_chart_model": payload.get("chart_model"),
        "selection_note": payload.get("selection_note")
        or (
            "The Forecast tab uses the evaluation-suite winner (lowest volume-weighted WAPE "
            "among models that scored every product)."
        ),
        "eval_test_period": (
            f"{payload['test_start']} to {payload['test_end']}"
            if payload.get("test_start") and payload.get("test_end")
            else ""
        ),
        "alignment_note": payload.get("alignment_note") or "",
        "wape_chart": {
            "labels": [row["name"] for row in chart_rows],
            "values": [
                row.get("fair_volume_weighted_wape")
                if row.get("fair_volume_weighted_wape") is not None
                else row.get("volume_weighted_wape")
                for row in chart_rows
            ],
        },
        "chart_model_choices": [
            row["name"]
            for row in summary
            if row.get("volume_weighted_wape") is not None
            and not row.get("products_failed")
            and row.get("name") != "90-day P90"
        ],
    }


def _train_length_rows(catalogue):
    """Read-only ablation table for Calculation. Does not change winners or Forecast."""
    empty = {"train_length_rows": [], "train_length_winner": "", "train_length_note": ""}
    if catalogue not in SALES_ONLY or not TRAIN_LENGTH_ABLATION_PATH.exists():
        return empty
    payload = json.loads(TRAIN_LENGTH_ABLATION_PATH.read_text())
    block = (payload.get("datasets") or {}).get(catalogue)
    if not block:
        return empty
    baseline = (block.get("by_train_days") or {}).get("365") or {}
    baseline_wape = baseline.get("volume_weighted_wape")
    rows = []
    for days in ("90", "180", "365"):
        row = (block.get("by_train_days") or {}).get(days) or {}
        wape = row.get("volume_weighted_wape")
        delta = None
        if baseline_wape is not None and wape is not None:
            delta = round(wape - baseline_wape, 2)
        rows.append(
            {
                "train_days": int(days),
                "mae": row.get("mean_mae"),
                "rmse": row.get("mean_rmse"),
                "wape": wape,
                "delta_vs_365": delta,
                "failed": row.get("products_failed") or 0,
                "is_default": days == "365",
            }
        )
    return {
        "train_length_rows": rows,
        "train_length_winner": block.get("winner") or "",
        "train_length_note": (
            "Same 28-day test window; only training length changes. "
            "Default evaluation stays 365 days."
        ),
    }


def _catalogue_panels(product, catalogue):
    panels = {}
    if catalogue == "walmart":
        panels = _score_panels(product, WALMART_RESULT_PATH, walmart_item_id_for_sku)
    elif catalogue == "dairy":
        panels = _score_panels(product, dairy_service.RESULT_PATH, dairy_service.item_id_for_sku)
    elif catalogue == "bakery":
        panels = _score_panels(product, bakery_service.RESULT_PATH, bakery_service.item_id_for_sku)
    elif catalogue == "pharmacy":
        panels = _score_panels(product, pharmacy_service.RESULT_PATH, pharmacy_service.item_id_for_sku)
    if panels:
        panels.update(_train_length_rows(catalogue))
    return panels


def signup(request):
    if request.user.is_authenticated:
        return redirect("dashboard")
    form = SignUpForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        user = form.save()
        login(request, user)
        messages.success(request, "Account created. Open Clothing or Datasets to get started.")
        return redirect("dashboard")
    return render(request, "planner/signup.html", {"form": form})


def _mean_error(rows, predicted_index):
    if not rows:
        return None, None, None
    absolute = [abs(row[0] - row[predicted_index]) for row in rows]
    mae = sum(absolute) / len(rows)
    rmse = math.sqrt(sum(value ** 2 for value in absolute) / len(rows))
    usable = [row for row in rows if row[0] >= 1]
    mape = None
    if usable:
        mape = 100 * sum(abs(row[0] - row[predicted_index]) / row[0] for row in usable) / len(usable)
    return mae, rmse, mape


def _whole_units(value):
    """Display / order quantities as whole units (models may still score on floats)."""
    if value is None:
        return None
    return int(round(float(value)))


def _plan_for(product, run, today):
    horizon = today + timedelta(days=30)
    expected = 0
    holdout_sold = None
    holdout_forecast = None
    holdout_residuals = []
    holdout_abs_error = None
    holdout_wape = None
    if run:
        expected = _whole_units(
            sum(
                run.points.filter(
                    product=product,
                    segment=ForecastPoint.FUTURE,
                    date__gte=today,
                    date__lt=horizon,
                ).values_list("calendar_qty", flat=True)
            )
        ) or 0
        hold_points = list(
            run.points.filter(product=product, segment=ForecastPoint.HOLDOUT).order_by("date")
        )
        if hold_points:
            raw_sold = sum(float(point.actual_qty or 0) for point in hold_points)
            raw_forecast = sum(float(point.calendar_qty or 0) for point in hold_points)
            # UI shows whole units for ordering; WAPE still uses raw holdout floats.
            holdout_sold = _whole_units(raw_sold)
            holdout_forecast = _whole_units(raw_forecast)
            holdout_residuals = []
            abs_error = 0.0
            for point in hold_points:
                actual = float(point.actual_qty or 0)
                predicted = float(point.calendar_qty or 0)
                residual = actual - predicted
                abs_error += abs(residual)
                holdout_residuals.append(
                    {
                        "label": point.date.strftime("%d %b"),
                        "actual": _whole_units(actual),
                        "predicted": _whole_units(predicted),
                        "residual": _whole_units(residual),
                    }
                )
            holdout_abs_error = _whole_units(abs_error)
            holdout_wape = (
                round(100.0 * abs_error / raw_sold, 2) if raw_sold else None
            )
    holdout_diff = None
    holdout_diff_label = None
    if holdout_sold is not None and holdout_forecast is not None:
        holdout_diff = holdout_forecast - holdout_sold
        if holdout_diff > 0:
            holdout_diff_label = f"+{holdout_diff:,}"
        elif holdout_diff < 0:
            holdout_diff_label = f"−{abs(holdout_diff):,}"
        else:
            holdout_diff_label = "0"
    last_30 = _whole_units(
        sum(
            product.sales.filter(date__gte=today - timedelta(days=30), date__lt=today).values_list(
                "quantity", flat=True
            )
        )
    ) or 0
    change = round(100 * (expected - last_30) / last_30) if last_30 else None
    recommendation = run.recommendations.filter(product=product).first() if run else None
    if recommendation and recommendation.projected_stockout:
        days_left = (recommendation.projected_stockout - today).days
    elif expected:
        days_left = int(product.on_hand / (expected / 30))
    else:
        days_left = None
    price = product.selling_price or (product.unit_cost * 2)
    order_qty = recommendation.order_qty if recommendation else 0
    story = _order_story(product, run, today, order_qty)
    planned = product.on_hand + order_qty
    scale = max(planned, expected, 1)
    incoming = (
        order_qty
        if recommendation and recommendation.status == Recommendation.ACCEPTED
        else 0
    )
    return {
        "product": product,
        "expected": expected,
        "last_30": last_30,
        "holdout_sold": holdout_sold,
        "holdout_forecast": holdout_forecast,
        "holdout_diff": holdout_diff,
        "holdout_diff_label": holdout_diff_label,
        "holdout_residuals": holdout_residuals,
        "holdout_abs_error": holdout_abs_error,
        "holdout_wape": holdout_wape,
        "change": change,
        "days_left": days_left,
        "recommendation": recommendation,
        "price": price,
        "potential": expected * price,
        "leftover": planned - expected,
        "incoming": incoming,
        "stockout": recommendation.projected_stockout if recommendation else None,
        "planned": planned,
        "bar_stock": round(100 * product.on_hand / scale, 1),
        "bar_order": round(100 * order_qty / scale, 1),
        "bar_demand": min(100, round(100 * expected / scale, 1)),
        **story,
    }


def _order_story(product, run, today, order_qty):
    empty = {
        "arrival": None,
        "gap_missed": 0,
        "later_missed": 0,
        "covers_until": None,
        "next_order_by": None,
        "order_in_time": None,
    }
    if not run or not order_qty:
        return empty
    horizon = today + timedelta(days=30)
    points = run.points.filter(
        product=product,
        segment=ForecastPoint.FUTURE,
        date__gte=today,
        date__lt=horizon,
    ).order_by("date")
    lead = max(int(product.lead_time_days), 1)
    arrival = today + timedelta(days=lead)
    stock = float(product.on_hand)
    gap_missed = 0.0
    later_missed = 0.0
    covers_until = None
    added = False
    for point in points:
        if not added and point.date >= arrival:
            stock += order_qty
            added = True
        qty = float(point.calendar_qty)
        if stock >= qty:
            stock -= qty
            continue
        missed = qty - max(stock, 0.0)
        stock = 0.0
        if point.date < arrival:
            gap_missed += missed
        else:
            later_missed += missed
            if covers_until is None:
                covers_until = point.date
    stockout = None
    recommendation = run.recommendations.filter(product=product).first()
    if recommendation:
        stockout = recommendation.projected_stockout
    return {
        "arrival": arrival,
        "gap_missed": round(gap_missed),
        "later_missed": round(later_missed),
        "covers_until": covers_until,
        "next_order_by": covers_until - timedelta(days=lead) if covers_until else None,
        "order_in_time": stockout - timedelta(days=lead) if stockout else None,
    }


def _sorted_plans(products, run, today):
    rows = [_plan_for(product, run, today) for product in products]
    rows.sort(
        key=lambda row: (
            not (row["recommendation"] and row["recommendation"].urgent and row["recommendation"].order_qty),
            row["days_left"] if row["days_left"] is not None else 9999,
        )
    )
    return rows


def _story_chart(product, run, today, sales_only=False):
    chart = {
        "labels": [],
        "actual": [],
        "forecast": [],
        "mode": "story",
        "todayIndex": None,
        "markerLabel": "Today",
    }
    if not run:
        return chart

    # Sales-only catalogues: chart the known test window (predicted vs actual),
    # not the empty month after the file ends.
    if sales_only:
        hold_points = list(
            run.points.filter(product=product, segment=ForecastPoint.HOLDOUT).order_by("date")
        )
        if hold_points:
            hold_start = hold_points[0].date
            hold_end = hold_points[-1].date
            history_start = hold_start - timedelta(days=90)
            forecasts = {point.date: float(point.calendar_qty) for point in hold_points}
            hold_actuals = {
                point.date: float(point.actual_qty or 0) for point in hold_points
            }
            history_actuals = {
                sale.date: float(sale.quantity)
                for sale in product.sales.filter(date__gte=history_start, date__lt=hold_start)
            }
            index = 0
            day = history_start
            while day <= hold_end:
                chart["labels"].append(day.strftime("%d %b"))
                if day == hold_start:
                    chart["todayIndex"] = index
                if day < hold_start:
                    actual = history_actuals.get(day)
                    chart["actual"].append(None if actual is None else _whole_units(actual))
                    chart["forecast"].append(
                        _whole_units(actual)
                        if actual is not None and day == hold_start - timedelta(days=1)
                        else None
                    )
                else:
                    actual = hold_actuals.get(day)
                    chart["actual"].append(None if actual is None else _whole_units(actual))
                    chart["forecast"].append(
                        _whole_units(forecasts[day]) if day in forecasts else None
                    )
                day += timedelta(days=1)
                index += 1
            chart["actualLabel"] = "Actual sold"
            chart["forecastLabel"] = "Predicted"
            chart["markerLabel"] = "Test starts"
            chart["holdoutStart"] = hold_start.isoformat()
            chart["holdoutEnd"] = hold_end.isoformat()
            chart["shadeTestWindow"] = True
            chart["shadeLabel"] = "Test window (28 days)"
            return chart

    history_start = today - timedelta(days=90)
    end = today + timedelta(days=29)
    actuals = {
        sale.date: sale.quantity
        for sale in product.sales.filter(date__gte=history_start, date__lte=end)
    }
    forecasts = {
        point.date: point.calendar_qty
        for point in run.points.filter(
            product=product, segment=ForecastPoint.FUTURE, date__gte=today, date__lte=end
        )
    }
    index = 0
    day = history_start
    while day <= end:
        chart["labels"].append(day.strftime("%d %b"))
        if day == today:
            chart["todayIndex"] = index
        if day < today:
            chart["actual"].append(actuals.get(day))
            chart["forecast"].append(actuals.get(day) if day == today - timedelta(days=1) else None)
        else:
            chart["actual"].append(actuals.get(day))
            chart["forecast"].append(round(forecasts[day]) if day in forecasts else None)
            if day in actuals:
                chart["actualLabel"] = "Bottles sold"
                chart["forecastLabel"] = "Predicted"
        day += timedelta(days=1)
        index += 1
    return chart


def _fresh_nara(company):
    """Rebuild the clothing forecast when the computer's date has moved on."""
    today = timezone.localdate()
    run = company.forecast_runs.filter(catalogue="nara").first()
    if run is None or run.as_of != today:
        load_demo(company, today=today)


@login_required
def dashboard(request):
    _fresh_nara(request.user.company)
    return _render_forecast(request, "nara")


def _render_forecast(request, catalogue):
    company = request.user.company
    run = company.forecast_runs.filter(catalogue=catalogue).first()
    today = run.as_of if run and run.as_of else timezone.localdate()
    horizon = today + timedelta(days=30)
    chart = {
        "labels": [],
        "actual": [],
        "plain": [],
        "calendar": [],
        "plainLabel": "Weekday average",
        "calendarLabel": (run.chosen_model if run and run.chosen_model else "Chosen model"),
    }
    context = {
        "run": run,
        "today": today,
        "chart": chart,
        "upcoming": [],
        "items": [],
        "major": None,
        "first_sale": None,
        "last_sale": None,
        "next_plain": 0,
        "next_calendar": 0,
        "plain_mae": None,
        "calendar_mae": None,
        "plain_rmse": None,
        "calendar_rmse": None,
        "plain_mape": None,
        "calendar_mape": None,
        "month_end": horizon - timedelta(days=1),
        "shop": catalogue,
        **_shop_meta(catalogue),
    }
    if not run:
        return render(request, "planner/dashboard.html", context)

    future = defaultdict(lambda: [0.0, 0.0])
    by_item = defaultdict(float)
    for point in run.points.filter(segment=ForecastPoint.FUTURE, date__lt=horizon):
        future[point.date][0] += point.plain_qty
        future[point.date][1] += point.calendar_qty
        by_item[point.product_id] += point.calendar_qty

    holdout = defaultdict(lambda: [0.0, 0.0, 0.0])
    for point in run.points.filter(segment=ForecastPoint.HOLDOUT):
        row = holdout[point.date]
        row[0] += point.actual_qty or 0
        row[1] += point.plain_qty
        row[2] += point.calendar_qty
    hold_rows = list(holdout.values())
    plain_mae, plain_rmse, plain_mape = _mean_error(hold_rows, 1)
    calendar_mae, calendar_rmse, calendar_mape = _mean_error(hold_rows, 2)

    history_start = today - timedelta(days=90)
    actuals = defaultdict(float)
    for sold_on, quantity in Sale.objects.filter(
        product__company=company,
        product__catalogue=catalogue,
        date__gte=history_start,
        date__lt=today,
    ).values_list("date", "quantity"):
        actuals[sold_on] += quantity

    day = history_start
    while day < horizon:
        chart["labels"].append(day.strftime("%d %b"))
        chart["actual"].append(round(actuals[day]) if day < today and day in actuals else None)
        if day in future:
            chart["plain"].append(round(future[day][0]))
            chart["calendar"].append(round(future[day][1]))
        else:
            chart["plain"].append(None)
            chart["calendar"].append(None)
        day += timedelta(days=1)

    items = []
    catalogue_products = company.products.filter(catalogue=catalogue)
    for product in catalogue_products:
        items.append({"product": product, "units": round(by_item[product.id])})
    items.sort(key=lambda item: item["units"], reverse=True)
    first_sale = Sale.objects.filter(product__company=company, product__catalogue=catalogue).order_by("date").values_list("date", flat=True).first()
    last_sale = Sale.objects.filter(product__company=company, product__catalogue=catalogue).order_by("-date").values_list("date", flat=True).first()

    context.update(
        {
            "upcoming": list(
                company.events.filter(
                    catalogue=catalogue, end_date__gte=today, start_date__lt=horizon
                )
                .exclude(event_type="payday")
                .order_by("start_date")[:6]
            ),
            "items": items,
            "major": company.events.filter(
                catalogue=catalogue,
                event_type="major",
                end_date__gte=today,
                start_date__lt=horizon,
            ).order_by("start_date").first(),
            "first_sale": first_sale,
            "last_sale": last_sale,
            "next_plain": round(sum(row[0] for row in future.values())),
            "next_calendar": round(sum(row[1] for row in future.values())),
            "plain_mae": plain_mae,
            "calendar_mae": calendar_mae,
            "plain_rmse": plain_rmse,
            "calendar_rmse": calendar_rmse,
            "plain_mape": plain_mape,
            "calendar_mape": calendar_mape,
        }
    )
    rows = _sorted_plans(catalogue_products, run, today) if run else []
    if catalogue in SALES_ONLY:
        rows.sort(key=lambda row: row["product"].name)
    context["rows"] = rows
    context["expanded"] = rows[0] if rows else None
    context["others"] = rows[1:] if rows else []
    context["tab"] = "forecast"
    if rows:
        context["chart"] = _story_chart(
            rows[0]["product"], run, today, sales_only=catalogue in SALES_ONLY
        )
        context.update(_catalogue_panels(rows[0]["product"], catalogue))
        if catalogue in SALES_ONLY:
            context["inventory"] = _inventory_assumptions(rows[0])
    return render(request, "planner/dashboard.html", context)


@login_required
def walmart_dashboard(request):
    return _render_forecast(request, "walmart")


@login_required
def walmart_product(request, pk):
    return _render_product_or_board(request, pk, "walmart")


@login_required
def dairy_dashboard(request):
    return _render_forecast(request, "dairy")


@login_required
def dairy_product(request, pk):
    return _render_product_or_board(request, pk, "dairy")


@login_required
def bakery_dashboard(request):
    return _render_forecast(request, "bakery")


@login_required
def bakery_product(request, pk):
    return _render_product_or_board(request, pk, "bakery")


@login_required
def pharmacy_dashboard(request):
    return _render_forecast(request, "pharmacy")


@login_required
def pharmacy_product(request, pk):
    return _render_product_or_board(request, pk, "pharmacy")


def _render_product_or_board(request, pk, catalogue):
    """Old product ids 404 after a catalogue reload; send people back to the shop list."""
    company = request.user.company
    if not Product.objects.filter(pk=pk, company=company, catalogue=catalogue).exists():
        messages.info(request, "That product was refreshed. Open it again from the list.")
        return redirect(_shop_meta(catalogue)["board_url_name"])
    return _render_product(request, pk, catalogue)


@login_required
def product_detail(request, pk):
    company = request.user.company
    _fresh_nara(company)
    if not Product.objects.filter(pk=pk, company=company, catalogue="nara").exists():
        return redirect("dashboard")
    return _render_product(request, pk, "nara")


def _render_product(request, pk, catalogue):
    company = request.user.company
    product = get_object_or_404(Product, pk=pk, company=company, catalogue=catalogue)
    run = company.forecast_runs.filter(catalogue=catalogue).first()
    today = run.as_of if run and run.as_of else timezone.localdate()
    plan = _plan_for(product, run, today) if run else None
    chart = _story_chart(product, run, today, sales_only=catalogue in SALES_ONLY)
    others = []
    if run:
        others = [
            row
            for row in _sorted_plans(company.products.filter(catalogue=catalogue), run, today)
            if row["product"].pk != product.pk
        ]
        if catalogue in SALES_ONLY:
            others.sort(key=lambda row: row["product"].name)
    meta = _shop_meta(catalogue)
    extra = _catalogue_panels(product, catalogue)
    inventory = _inventory_assumptions(plan) if catalogue in SALES_ONLY else None
    return render(
        request,
        "planner/product.html",
        {
            "product": product,
            "run": run,
            "plan": plan,
            "expanded": plan,
            "others": others,
            "tab": request.GET.get("tab", "forecast"),
            "chart": chart,
            "shop": catalogue,
            **meta,
            "inventory": inventory,
            "stock_form": StockForm(
                initial={"on_hand": product.on_hand, "lead_time_days": product.lead_time_days}
            ),
            **extra,
        },
    )


@login_required
def update_stock(request, pk):
    product = get_object_or_404(Product, pk=pk, company=request.user.company)
    if product.catalogue in SALES_ONLY:
        messages.error(request, "This dataset has sales only. There is no shelf count to edit.")
        return redirect(_shop_meta(product.catalogue)["product_url_name"], pk=product.pk)
    form = StockForm(request.POST)
    if form.is_valid():
        product.on_hand = form.cleaned_data["on_hand"]
        product.lead_time_days = form.cleaned_data["lead_time_days"]
        product.save(update_fields=["on_hand", "lead_time_days"])
        run = request.user.company.forecast_runs.filter(catalogue=product.catalogue).first()
        if run:
            refresh_recommendation(product, run)
        messages.success(request, "Stock and lead time updated. The order suggestion uses the new numbers.")
    return redirect(_shop_meta(product.catalogue)["product_url_name"], pk=product.pk)


@login_required
def accept_recommendation(request, pk):
    recommendation = get_object_or_404(
        Recommendation, pk=pk, run__company=request.user.company
    )
    recommendation.status = Recommendation.ACCEPTED
    recommendation.save(update_fields=["status"])
    messages.success(request, f"Marked the {recommendation.product.name} order as accepted.")
    return redirect(
        _shop_meta(recommendation.product.catalogue)["product_url_name"],
        pk=recommendation.product_id,
    )


@login_required
def roadmap(request):
    return render(request, "planner/roadmap.html")


@login_required
def calendar_page(request):
    company = request.user.company
    form = EventForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        event = form.save(commit=False)
        event.company = company
        event.save()
        messages.success(request, "Event added. Rebuild the forecast so the new date is included.")
        return redirect("calendar")
    today = timezone.localdate()
    events = company.events.filter(catalogue="nara", end_date__gte=today).exclude(
        event_type="payday"
    ).order_by("start_date")
    paydays = company.events.filter(
        catalogue="nara", event_type="payday", end_date__gte=today
    ).count()
    return render(
        request,
        "planner/calendar.html",
        {"form": form, "events": events, "payday_count": paydays},
    )


@login_required
def data_page(request):
    return redirect("datasets")


@login_required
def datasets_page(request):
    from pathlib import Path

    from django.conf import settings

    folder = Path(settings.BASE_DIR) / "planner" / "static" / "planner" / "datasets"

    def pack(key, shop, title, blurb, products, train, test, filename, contains):
        path = folder / filename
        size = "—"
        available = path.exists()
        if available:
            mb = path.stat().st_size / (1024 * 1024)
            size = f"{mb:.2f} MB" if mb >= 0.1 else f"{path.stat().st_size / 1024:.0f} KB"
        return {
            "key": key,
            "shop": shop,
            "title": title,
            "blurb": blurb,
            "products": products,
            "train": train,
            "test": test,
            "size": size,
            "contains": contains,
            "filename": filename,
            "static_path": f"planner/datasets/{filename}",
            "available": available,
            "version": int(path.stat().st_mtime) if available else 0,
        }

    datasets = [
        pack(
            "nara",
            "Clothing",
            "Nara clothing",
            "Synthetic / demo clothing daily sales used on the Clothing catalogue page.",
            "10 products",
            "About 22 months of daily sales",
            "Hidden 28-day holdout",
            "nara_forecasting.zip",
            "Includes daily sales CSV + README.",
        ),
        pack(
            "walmart",
            "Walmart",
            "M5 California CA_2",
            "Nine real product series from the public M5 competition store, plus evaluation scores.",
            "9 products",
            "365 days · 29 Mar 2015 → 27 Mar 2016",
            "28 days · 28 Mar → 24 Apr 2016",
            "walmart_m5.zip",
            "Includes daily sales CSV, score JSON, and README.",
        ),
        pack(
            "dairy",
            "Dairy",
            "MEVGAL yogurt line",
            "Full Zenodo pack: all seven products, three years of Excel each, nested inside one zip.",
            "7 products × 2020–2022",
            "365 days · 8 Sep 2021 → 7 Sep 2022",
            "28 days · 8 Sep → 5 Oct 2022",
            "dairy_mevgal.zip",
            "Includes Product_Sales_Dataset.zip (all product folders), scores, app window CSV, README.",
        ),
        pack(
            "bakery",
            "Bakery",
            "French bakery tickets",
            "Real boulangerie ticket log plus the eight-product window Inventra scores on.",
            "8 products (from full ticket file)",
            "365 days · 3 Sep 2021 → 2 Sep 2022",
            "28 days · 3 → 30 Sep 2022",
            "bakery_french.zip",
            "Includes full Bakery sales.csv, scores, app window CSV, README.",
        ),
        pack(
            "pharmacy",
            "Pharmacy",
            "ATC drug-group POS sales",
            "Six WHO ATC groups from one pharmacy till (2014–2019): high-volume paracetamol, other analgesics, anxiolytics, seasonal antihistamines.",
            "6 drug groups",
            "365 days · 11 Sep 2018 → 10 Sep 2019",
            "28 days · 11 Sep → 8 Oct 2019",
            "pharmacy_atc.zip",
            "Includes salesdaily.csv, scores, README.",
        ),
    ]
    return render(request, "planner/datasets.html", {"datasets": datasets})


@login_required
def upload_sales(request):
    form = UploadForm(request.POST, request.FILES)
    if form.is_valid():
        try:
            result = import_sales(request.user.company, form.cleaned_data["sales_file"])
        except ValueError as exc:
            messages.error(request, str(exc))
            return redirect("datasets")
        messages.success(
            request,
            f"Imported {result['sales']} sales rows and {result['products']} new products. Rebuild the forecast.",
        )
    else:
        messages.error(request, "Choose a CSV or Excel file.")
    return redirect("datasets")


@login_required
def load_demo_view(request):
    if request.method != "POST":
        return redirect("datasets")
    company = request.user.company
    company.name = "Nara Studio"
    company.city = "Mumbai"
    company.save(update_fields=["name", "city"])
    load_demo(company)
    messages.success(request, "Nara Studio is loaded from Shopify sales, with a forecast ready.")
    return redirect("dashboard")


@login_required
def run_forecast_view(request):
    if request.method != "POST":
        return redirect("dairy")
    try:
        rebuild_forecast(request.user.company)
    except ValueError as exc:
        messages.error(request, str(exc))
        return redirect("datasets")
    messages.success(request, "Forecast rebuilt from the latest sales and calendar.")
    return redirect("dashboard")


@login_required
def switch_chart_model(request, catalogue):
    """Rebuild one catalogue's Forecast chart with a chosen model (does not rewrite eval JSON)."""
    from django.urls import reverse

    from planner.services.walmart import AS_OF as WALMART_AS_OF

    if request.method != "POST" or catalogue not in SALES_ONLY:
        return redirect("dairy")

    chosen = (request.POST.get("model") or "").strip()
    product_pk = request.POST.get("product")
    tab = request.POST.get("tab") or "forecast"
    meta = _shop_meta(catalogue)

    def _back():
        if product_pk:
            url = reverse(meta["product_url_name"], kwargs={"pk": int(product_pk)})
            if tab == "calculation":
                url = f"{url}?tab=calculation"
            return redirect(url)
        return redirect(meta["board_url_name"])

    if not chosen:
        messages.error(request, "Choose a model first.")
        return _back()

    as_of = {
        "walmart": WALMART_AS_OF,
        "dairy": dairy_service.AS_OF,
        "bakery": bakery_service.AS_OF,
        "pharmacy": pharmacy_service.AS_OF,
    }[catalogue]

    try:
        run = rebuild_forecast(
            request.user.company, today=as_of, catalogue=catalogue, force_chosen=chosen
        )
    except ValueError as exc:
        messages.error(request, str(exc))
        return _back()

    if catalogue == "pharmacy":
        payload = json.loads(pharmacy_service.RESULT_PATH.read_text())
        series_by_code = pharmacy_service._load_all()
        pharmacy_service._align_holdout_with_evaluation(run, payload, series_by_code, chosen)

    messages.success(request, f"Forecast chart now uses {chosen} for this catalogue.")
    return _back()


def _versus(forecast, sold):
    totals = _totals(forecast, sold)
    if totals["forecast_units"] is None or totals["sold_units"] is None:
        return "—"
    return f"{totals['forecast_units']:,} vs {totals['sold_units']:,} ({totals['diff_label']})"


def _totals(forecast, sold):
    """Split forecast / actual / difference for Calculation tables (units)."""
    if forecast is None or sold is None:
        return {
            "forecast_units": None,
            "sold_units": None,
            "diff_units": None,
            "diff_label": "—",
            "versus": "—",
        }
    guessed = int(round(float(forecast)))
    actual = int(round(float(sold)))
    gap = guessed - actual
    if gap > 0:
        signed = f"+{gap:,}"
    elif gap < 0:
        signed = f"−{abs(gap):,}"
    else:
        signed = "0"
    return {
        "forecast_units": guessed,
        "sold_units": actual,
        "diff_units": gap,
        "diff_label": signed,
        "versus": f"{guessed:,} vs {actual:,} ({signed})",
    }


def _inventory_assumptions(plan):
    """Sales-only shops have no true shelf count. Expose a labelled planning sketch."""
    if plan is None:
        return {
            "assumed_on_hand": 0,
            "lead_time_days": 7,
            "lead_demand": 0,
            "safety_pct": 20,
            "safety_stock": 0,
            "reorder_point": 0,
            "reorder_qty": 0,
        }
    lead = max(int(plan["product"].lead_time_days or 7), 1)
    expected = float(plan["expected"] or 0)
    lead_demand = int(round(expected * lead / 30.0))
    safety_pct = 20
    safety = int(round(lead_demand * safety_pct / 100.0))
    # Assumed cover: about half a month of expected sales, not a real shelf reading.
    assumed = int(round(expected * 0.5))
    rop = lead_demand + safety
    return {
        "assumed_on_hand": assumed,
        "lead_time_days": lead,
        "lead_demand": lead_demand,
        "safety_pct": safety_pct,
        "safety_stock": safety,
        "reorder_point": rop,
        "reorder_qty": max(0, rop - assumed),
    }


@login_required
def m5_items(request):
    return redirect("walmart")
