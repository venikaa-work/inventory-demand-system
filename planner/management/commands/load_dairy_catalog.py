from django.contrib.auth import get_user_model
from django.core.management.base import BaseCommand

from planner.services.dairy import RESULT_PATH, load_dairy_catalog


class Command(BaseCommand):
    help = "Load the MEVGAL dairy products page. Leaves clothing and Walmart alone."

    def handle(self, *args, **options):
        user = get_user_model().objects.get(username="planner")
        payload, run = load_dairy_catalog(user.company)
        best = min(
            (row for row in payload["summary"] if row.get("volume_weighted_wape") is not None),
            key=lambda row: row["volume_weighted_wape"],
            default=None,
        )
        self.stdout.write(
            self.style.SUCCESS(
                f"Dairy page ready. Chart model: {run.chosen_model}. As of {run.as_of}. "
                f"Scores: {RESULT_PATH}."
            )
        )
        if best:
            self.stdout.write(
                f"Best volume WAPE: {best['name']} at {best['volume_weighted_wape']}% "
                f"({int(best['forecast_total'])} vs {int(best['sold'])} sold)."
            )
