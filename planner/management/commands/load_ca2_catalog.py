from django.contrib.auth import get_user_model
from django.core.management.base import BaseCommand

from planner.services.m5_items import load_ca2_catalog


class Command(BaseCommand):
    help = "Show the nine CA_2 products on the Walmart page. Leaves the clothing shop alone."

    def handle(self, *args, **options):
        user = get_user_model().objects.get(username="planner")
        run = load_ca2_catalog(user.company)
        self.stdout.write(self.style.SUCCESS(f"Walmart page ready. Chart model: {run.chosen_model}. As of {run.as_of}."))
