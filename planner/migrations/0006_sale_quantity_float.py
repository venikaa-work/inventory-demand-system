from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ("planner", "0005_forecastrun_comparison"),
    ]

    operations = [
        migrations.AlterField(
            model_name="sale",
            name="quantity",
            field=models.FloatField(),
        ),
    ]
