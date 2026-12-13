from datetime import date, timedelta

from django.contrib.auth.models import User
from django.test import TestCase

from planner.models import Company
from planner.services.demo import load_demo
from planner.services.m5_items import score_window
from planner.services.model_suite import _p90_90day, _training_xy, feature_row


class DemoForecastTests(TestCase):
    def test_hidden_month_picks_the_closest_model(self):
        user = User.objects.create_user(username="viva", password="test-pass-123")
        company = Company.objects.create(owner=user, name="Test Stores", city="Pune")
        run = load_demo(company)
        self.assertEqual(len(run.model_scores), 6)
        closest = min(run.model_scores, key=lambda row: row["mae"])
        self.assertEqual(run.chosen_model, closest["name"])
        scores = {row["name"]: row["mae"] for row in run.model_scores}
        self.assertLess(scores[run.chosen_model], scores["Weekday average"])
        self.assertGreaterEqual(run.recommendations.filter(urgent=True).count(), 1)


class ProductLevelMetricTests(TestCase):
    def test_wape_is_undefined_when_the_test_window_sold_nothing(self):
        scored = score_window([0, 0, 0], [1, 0, 2])
        self.assertIsNone(scored["wape"])
        self.assertEqual(scored["mae"], 1)
        self.assertEqual(scored["zero_actual_days"], 3)

    def test_wape_keeps_zero_sale_days_in_the_numerator(self):
        scored = score_window([0, 4], [2, 4])
        self.assertEqual(scored["sold"], 4)
        self.assertEqual(scored["wape"], 50)

    def test_training_lag_does_not_see_the_same_day(self):
        start = date(2016, 1, 1)
        series = [(start + timedelta(days=index), float(index)) for index in range(20)]
        features, target = _training_xy(series, [])
        self.assertEqual(features[0][0], 13.0)
        self.assertEqual(target[0], 14.0)
        day = date(2016, 4, 2)
        history = {date(2016, 4, 1): 3.0}
        self.assertEqual(feature_row(day, history, [])[0], 3.0)
        self.assertNotIn(day, history)

    def test_p90_uses_the_high_end_of_the_recent_window(self):
        start = date(2016, 1, 1)
        series = [(start + timedelta(days=index), 1.0 if index < 80 else 10.0) for index in range(90)]
        forecast = _p90_90day(series, [start + timedelta(days=90), start + timedelta(days=91)])
        self.assertEqual(forecast, [10.0, 10.0])
