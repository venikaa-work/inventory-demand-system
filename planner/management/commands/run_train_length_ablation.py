from django.contrib.auth import get_user_model
from django.core.management.base import BaseCommand

from planner.services.train_length_ablation import OUTPUT_PATH, run_ablation


class Command(BaseCommand):
    help = (
        "Offline 90/180/365 train-length ablation with fixed 28-day tests. "
        "Writes data/train_length_ablation.json only."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--username",
            default="planner",
            help="User whose company owns the Walmart catalogue (default: planner).",
        )

    def handle(self, *args, **options):
        User = get_user_model()
        user = User.objects.filter(username=options["username"]).select_related("company").first()
        if user is None or not hasattr(user, "company"):
            raise SystemExit(f"No company found for username={options['username']!r}.")
        payload, path = run_ablation(user.company)
        self.stdout.write(self.style.SUCCESS(f"Wrote {path}"))
        for name, block in payload["datasets"].items():
            self.stdout.write(f"\n{name} winner={block['winner']}")
            for train_days, row in block["by_train_days"].items():
                self.stdout.write(
                    f"  train={train_days:>3}: WAPE={row['volume_weighted_wape']} "
                    f"MAE={row['mean_mae']} RMSE={row['mean_rmse']} "
                    f"failed={row['products_failed']}"
                )
            self.stdout.write(f"  delta vs 365: {block['wape_delta_vs_365']}")
        # Remind that live artefacts are untouched.
        self.stdout.write(self.style.NOTICE(f"Evaluation JSON / ForecastRun unchanged. Output: {OUTPUT_PATH}"))
