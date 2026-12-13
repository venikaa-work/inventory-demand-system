from django.core.management.base import BaseCommand

from planner.services.m5_items import MODEL_NAMES, RESULT_PATH, evaluate


class Command(BaseCommand):
    help = "Score individual CA_2 products. Leaves the clothing shop and the store-total Walmart run in place."

    def handle(self, *args, **options):
        payload = evaluate()
        self.stdout.write(
            f"{payload['store_id']}: {payload['items_in_store']} products, "
            f"test {payload['test_start']} to {payload['test_end']}"
        )
        self.stdout.write(f"Bands in the store: {payload['band_counts']}")
        self.stdout.write("Item pattern role train_mean zero_fraction")
        for product in payload["products"]:
            self.stdout.write(
                f"{product['item_id']:16} {product['pattern']:13} {product['role']:6} "
                f"{product['train_mean']:.3f} {product['train_zero_fraction']:.3f}"
            )
        header = f"{'Item':16} {'Pattern':13} " + " ".join(f"{name[:12]:>12}" for name in MODEL_NAMES)
        self.stdout.write(header)
        for product in payload["products"]:
            cells = []
            for name in MODEL_NAMES:
                block = product["models"][name]
                cells.append("fail" if block.get("error") else f"{block['mae']:.3f}")
            self.stdout.write(f"{product['item_id']:16} {product['pattern']:13} " + " ".join(f"{cell:>12}" for cell in cells))
        for row in payload["summary"]:
            self.stdout.write(
                f"{row['name']}: mean MAE {row['mean_mae']}  mean RMSE {row['mean_rmse']}  "
                f"mean WAPE {row['mean_wape']}  volume-weighted WAPE {row['volume_weighted_wape']}  "
                f"scored {row['products_scored']} failed {row['products_failed']}"
            )
        self.stdout.write(self.style.SUCCESS(f"Wrote {RESULT_PATH}"))
