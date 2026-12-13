from django.contrib.auth import get_user_model
from django.core.management.base import BaseCommand

from planner.services.bakery import load_bakery_catalog
from planner.services.dairy import load_dairy_catalog
from planner.services.m5_items import rescore_walmart_from_db
from planner.services.pharmacy import load_pharmacy_catalog


class Command(BaseCommand):
    help = "Rescore Walmart/Dairy/Bakery/Pharmacy, align Forecast charts to evaluation winners."

    def add_arguments(self, parser):
        parser.add_argument(
            "--shop",
            choices=("walmart", "dairy", "bakery", "pharmacy", "all"),
            default="all",
        )

    def handle(self, *args, **options):
        company = get_user_model().objects.get(username="planner").company
        shop = options["shop"]
        if shop in ("walmart", "all"):
            payload, run = rescore_walmart_from_db(company)
            self.stdout.write(
                self.style.SUCCESS(
                    f"Walmart chart={run.chosen_model} (eval winner={payload.get('chart_model')})"
                )
            )
        if shop in ("dairy", "all"):
            payload, run = load_dairy_catalog(company)
            self.stdout.write(
                self.style.SUCCESS(
                    f"Dairy chart={run.chosen_model} (eval winner={payload.get('chart_model')})"
                )
            )
        if shop in ("bakery", "all"):
            payload, run = load_bakery_catalog(company)
            self.stdout.write(
                self.style.SUCCESS(
                    f"Bakery chart={run.chosen_model} (eval winner={payload.get('chart_model')})"
                )
            )
        if shop in ("pharmacy", "all"):
            payload, run = load_pharmacy_catalog(company)
            self.stdout.write(
                self.style.SUCCESS(
                    f"Pharmacy chart={run.chosen_model} (eval winner={payload.get('chart_model')})"
                )
            )
