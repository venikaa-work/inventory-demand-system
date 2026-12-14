# Inventra — Real-data forecasting procedure (Walmart, Dairy, Bakery, Pharmacy)

Updated after external review. This note documents the evaluation protocol, model suite, train-vs-test checks, chart alignment, known limitations, and inventory-assumption module.

**App:** Inventra (Django)  
**Shops:** `/walmart/`, `/dairy/`, `/bakery/`, `/pharmacy/` (local demo server)  
Clothing (Nara) is a separate synthetic catalogue and is not scored in this bake-off.

---

## 0. Fixes applied after review

| Red flag | Resolution |
|---|---|
| Forecast tab ≠ Calculation winner | Forecast chart uses the **evaluation-suite winner** (`force_chosen`). Walmart → SARIMA + holiday calendar; Dairy → Ridge; Bakery → Ridge; Pharmacy → Ridge. |
| Mixed Dairy test calendars | **Common `evaluation_end`** (2022-10-05); all products re-scored on 2022-09-08 → 2022-10-05. |
| No train vs test | Calculation tables now show **Train WAPE** (one-step / fitted on the 365-day train window) next to **Test WAPE**. |
| Selection on the test set | Documented honestly: same 28-day holdout is used for selection and reporting → mild optimism. Separate validation split listed as next step. |
| Failed models / unequal sold totals | Tables show **Scored / Failed** product counts and names. **Fair WAPE** uses only the product intersection scored by every partially successful model. |
| Inventory promise vs sales-only data | Forecast sidebar adds a labelled **Inventory planning (assumptions)** block (ROP / safety stock). Explicitly not real shelf stock. |
| Missing simple baseline | Added **Seasonal naive** (\( \hat{y}_t = y_{t-7} \)). |
| Model comparison viz | Calculation tab includes a **WAPE bar chart** across algorithms. |
| P90 wording | Described as a percentile demand-buffer benchmark, not a failed ML model. |

---

## 1. Common evaluation protocol

### 1.1 Series
Daily unit sales per product. Missing calendar days filled with 0.

### 1.2 Split (chronological)
| Block | Length | Role |
|---|---|---|
| Training | 365 days | Fit only |
| Test holdout | next 28 days | Unseen while fitting; used to score |

No random shuffle. Future days never enter training.

### 1.2.1 Calendar alignment (Dairy & Bakery)

Shop-level volume WAPE only compares products on the **same calendar test days**.

| Shop | Alignment | Test window (all products) |
|---|---|---|
| **Bakery** | All eight articles end on **2022-09-30**; each uses its last 393 days → already aligned. | 2022-09-03 → 2022-09-30 |
| **Dairy** | **Product 5 (Vanilla)** stops on **2022-10-05** in the source file; six others run through 2022-12-31. Per-product “last 393 days” mixed two different test calendars. | **Fixed:** `evaluation_end = min(last date per product)` → all seven use 393 days ending **2022-10-05** → test **2022-09-08 → 2022-10-05** |
| **Walmart** | M5 CA_2 items share the same daily grid in the evaluation JSON. | 2016-03-28 → 2016-04-24 |
| **Pharmacy** | All six ATC groups share one POS calendar through 2019-10-08. | 2019-09-11 → 2019-10-08 |

**Viva line:** “We verified product end dates. Bakery was aligned. Dairy needed a common evaluation end because product 5 stopped early; we re-scored on that shared window so shop WAPE is comparable.”

### 1.3 Leakage controls
- Fit on train only.
- During the 28-day recursive horizon, lag features use the **model’s own earlier predictions**, not true test sales.
- Calendar flags for future dates (Walmart) come from the public calendar file, not from peeking at sales.

### 1.4 Metrics
- **MAE / RMSE** on the 28 test days (units/day).
- **Test WAPE** = \(100 \times \sum|e| / \sum actual\).
- **Train WAPE** = same formula on the training window using one-step predictions (Ridge/XGBoost/Seasonal naive) or fitted values (Holt/SARIMA/ARIMA).
- **Volume-weighted WAPE** = shop-level \( \sum|e| / \sum sold \) over products that model scored.
- **Fair WAPE** = same, but only on the product intersection shared by every model that scored ≥1 product (so sold totals stay comparable).

### 1.5 Models (Calculation suite)

| Model | Role |
|---|---|
| Weekday average | Mean by weekday (baseline) |
| **Seasonal naive** | \( \hat{y}_t = y_{t-7} \) (weekly copy baseline) |
| Holt-Winters | Additive ETS, period 7 |
| Ridge regression | Lags + weekday + calendar flags, `alpha=3` |
| XGBoost | Same features, shallow trees |
| SARIMA + holiday calendar | SARIMA\((1,0,1)\times(1,0,1,7)\) + exog (Walmart calendar) |
| SARIMA, weekly only | Same without exog |
| ARIMA | ARIMA\((1,0,1)\) |
| 90-day P90 | 90th percentile of last 90 train days, held flat (buffer benchmark) |

Models are **not stacked**.

### 1.6 Chart vs Calculation
- **Calculation** = full bake-off on the 28-day holdout (all models).
- **Forecast chart** = forward ~30 days from the **evaluation winner** (lowest volume-weighted WAPE among models with `products_failed = 0`).
- Smooth weekly forecast shapes are expected for Ridge/Holt/weekday-style expected-demand models; smoothness alone does **not** prove good generalization — use train vs test WAPE for that.

### 1.7 Selection-bias note (acknowledged)
The same 28-day window is used to (1) pick the winner and (2) report its WAPE. That makes the winner’s quoted test number **slightly optimistic**. Stronger design (next step): train / validation / final test, or rolling-origin validation.

---

## 2. Current chart alignment

| Shop | Evaluation winner (= Forecast chart) | Test volume WAPE |
|---|---|---:|
| Walmart | **SARIMA + holiday calendar** | 56.93% |
| Dairy | **Ridge regression** | 14.72% |
| Bakery | **Ridge regression** | 19.83% |
| Pharmacy | **Ridge regression** | 39.74% |

---

## 3. Train vs test (overfitting check)

Mean train WAPE vs volume-weighted test WAPE (after refresh):

### Walmart (intermittent / sparse items → high absolute WAPE)
| Model | Train WAPE | Test WAPE | Reading |
|---|---:|---:|---|
| Ridge | 76.49 | 58.20 | Train not lower than test; no classic overfit pattern |
| XGBoost | 56.37 | 62.11 | Mild train < test gap |
| Holt-Winters | 76.81 | 58.96 | Similar to Ridge |
| SARIMA + holiday | 76.34 | **56.93** | Winner |
| Seasonal naive | 93.04 | 93.26 | Weak baseline here |

### Dairy (aligned window 2022-09-08 → 2022-10-05)
| Model | Train WAPE | Test WAPE | Reading |
|---|---:|---:|---|
| Ridge | 23.47 | **14.72** | Winner on aligned holdout |
| Holt-Winters | 23.45 | 17.67 | Close; train ≈ test → stable statistical model |
| XGBoost | **15.12** | 17.66 | Train below test → mild overfitting diagnostic (not proof) |
| Seasonal naive | 30.48 | 20.02 | Weekly-copy baseline |
| SARIMA + holiday | — | — | Failed all 7 (no calendar exog in train window) |
| SARIMA weekly | 34.32 | 19.74 | Runs; Ridge still wins |

### Bakery
| Model | Train WAPE | Test WAPE | Reading |
|---|---:|---:|---|
| Ridge | 29.09 | **19.83** | Winner; multi-step test can beat one-step train WAPE |
| Holt-Winters | 29.24 | 24.12 | Solid |
| XGBoost | **19.15** | 30.51 | Clearer **overfit signal** (fits train, worse on test) |
| Seasonal naive | 40.30 | 50.35 | Beaten by Ridge/Holt |
| Weekday average | — | 77.90 | Weak on this shop |

### Pharmacy (2019-09-11 → 2019-10-08)
| Model | Train WAPE | Test WAPE | Reading |
|---|---:|---:|---|
| Ridge | 41.46 | **39.74** | Winner; train ≈ test |
| Holt-Winters | 41.43 | 44.34 | Close |
| ARIMA | 42.65 | 44.33 | Close |
| XGBoost | **28.09** | 45.85 | Train≪test → overfitting diagnostic |
| SARIMA + holiday | — | — | Failed all 6 (no calendar exog) |

**How to say this in viva:**  
“We compare one-step train WAPE with 28-day recursive test WAPE. After aligning Dairy to a common calendar window, Ridge wins; Holt is still competitive with train≈test. XGBoost shows train≪test on Dairy and Bakery, so we treat that as an overfitting diagnostic, not the chart model.”

---

## 4. Shop details

### 4.1 Walmart (M5 CA_2)
- 9 products; train 2015-03-29 → 2016-03-27; test 2016-03-28 → 2016-04-24; `as_of` 2016-04-25.
- Holiday/SNAP calendar available → SARIMA + calendar runs.
- Best test volume WAPE: **56.93%** (SARIMA + holiday).
- Error is high because several items are intermittent/sparse (few units in 28 days).

### 4.2 Dairy (MEVGAL Zenodo)
- 7 anonymised yogurt-line products (display names are stand-ins).
- **Aligned evaluation:** train 2021-09-08 → 2022-09-07; test 2022-09-08 → 2022-10-05 (`evaluation_end` driven by product 5’s last sale); `as_of` **2022-10-06** (day after the aligned test end).
- Best: **Ridge regression 14.72%** volume-weighted test WAPE (all 7 products scored).
- SARIMA + holiday fails all 7 (calendar regressors have no variation in the training window — not “SARIMA is unsuitable”).
- Earlier December test window mixed calendars; fixed before reporting shop-level WAPE.

### 4.3 Bakery (French bakery tickets)
- 8 high-volume articles aggregated to daily units.
- Train 2021-09-03 → 2022-09-02; test 2022-09-03 → 2022-09-30; `as_of` 2022-10-01.
- Best: **Ridge 19.83%**.
- Traditional baguette alone: Ridge test WAPE ≈ 11.5%.
- Seasonal naive (~50% WAPE) shows sophisticated models do beat a weekly-copy baseline here.

### 4.4 Pharmacy (ATC POS, Zdravković)
- 6 WHO ATC groups from one pharmacy till (2014–2019 daily).
- Train 2018-09-11 → 2019-09-10; test 2019-09-11 → 2019-10-08; `as_of` 2019-10-09.
- Mix: high-volume paracetamol-class (~30 units/day) vs smaller NSAID/aspirin lines vs **seasonal antihistamines**.
- Hypnotics and asthma inhalers were **not** included: they are mostly zero in a 28-day window (same intermittency problem as Walmart).
- Best: **Ridge 39.74%**. Daily pharmacy noise is higher than factory yogurt or bakery tickets, but far more forecastable than a Christmas gift peak.
- SARIMA + holiday fails (no calendar file).

---

## 5. 90-day P90

P90 takes the 90th percentile of the last 90 training days and holds that level flat.  
It is a **percentile-based demand buffer benchmark** for conservative planning, **not** an expected-sales point forecast.  
It is expected to overestimate when scored with WAPE against actual sold units (Walmart ~117%, Dairy ~76%, Bakery ~228%).

---

## 6. Inventory planning (assumptions)

Walmart / Dairy / Bakery / Pharmacy files are **sales-only** (no true shelf inventory).

The Forecast sidebar shows a clearly labelled sketch:

- Assumed on hand ≈ 50% of next-30 expected units (configurable assumption, not dataset stock).
- Lead-time demand = expected_30 × lead_days / 30.
- Safety stock = 20% of lead-time demand.
- ROP = lead-time demand + safety stock.
- Suggested order = max(0, ROP − assumed on hand).

This connects demand forecasts to inventory language without fabricating “real” shelf counts.

Clothing (Nara) remains the shop with genuine on-hand / reorder UI.

---

## 7. What the Forecast graph shows (sales-only shops)

- Past ~90 training days: **actual sold**.
- Vertical marker **Test starts**, then a **shaded 28-day test window**.
- In that window: **actual** (solid blue) and **predicted** (dark dashed) from the **evaluation winner**.
- Compact error summary under the chart: actual units, predicted units, absolute error, product WAPE.
- Optional residual bars: **Actual − Predicted** for each of the 28 test days (does not replace the main chart).
- Plan sidebar still shows a labelled **forward 30-day** planning sketch after the file ends (no actuals there).

Winners (via `evaluation_winner()`, not hard-coded): Walmart → SARIMA + holiday; Dairy / Bakery / Pharmacy → Ridge.

Smooth / repeating weekly structure on the predicted line is normal for expected-demand models; spike-chasing is not the selection objective (volume-weighted WAPE is).

---

## 8. Dataset scale honesty

- Walmart: 9 products  
- Dairy: 7 products  
- Bakery: 8 products  
- Pharmacy: 6 ATC groups  

**30 real series** + 10 synthetic clothing SKUs.  

Appropriate for a minor-project prototype. Do not claim production-scale validation across thousands of SKUs.

---

## 8.1 Dataset comparison · demand patterns (365-day train window)

Averages across products in each catalogue (train segment of the evaluation window).  
**Weekday range %** = \(100 \times (\max \mathrm{DOW\ mean} - \min \mathrm{DOW\ mean}) / \mathrm{overall\ mean}\).

| Shop | Products | Mean daily demand | Mean SD | Mean CV | Zero-sale days % | Weekday range % |
|---|---:|---:|---:|---:|---:|---:|
| Walmart | 9 | 2.89 | — | — | high / mixed intermittent (raw M5 matrix not in workspace for full recompute; test windows show many zero days) | — |
| Dairy | 7 | 1911.23 | 909.86 | 0.49 | 0.8% | 73.0% |
| Bakery | 8 | 44.32 | 31.22 | 0.68 | 5.3% | 105.1% |
| Pharmacy | 6 | 9.06 | 5.00 | 0.59 | 4.1% | 29.7% |

**Reading:** Dairy is dense and high-volume. Bakery has strong weekly seasonality (weekday range >100%). Pharmacy sits between bakery and grocery at ~9 units/day with moderate CV and few zeros — spikes are still hard to hit with a level-focused winner. Walmart remains the intermittent extreme.

### Pharmacy product-level (train)

| ATC group | Mean daily | SD | CV | Zero % | Weekday range % |
|---|---:|---:|---:|---:|---:|
| Acetic NSAIDs | 5.29 | 2.83 | 0.53 | 2.2 | 29.1 |
| Ibuprofen-class | 3.86 | 2.31 | 0.60 | 2.2 | 40.3 |
| Aspirin-class | 3.06 | 1.96 | 0.64 | 5.5 | 21.4 |
| Paracetamol-class | 30.16 | 16.10 | 0.53 | 1.9 | 28.9 |
| Anxiolytics | 8.60 | 4.24 | 0.49 | 1.9 | 41.9 |
| Antihistamines | 3.36 | 2.60 | 0.77 | 10.7 | 16.5 |

---

## 8.2 Training-length sensitivity (90 / 180 / 365)

Offline experiment in `data/train_length_ablation.json`, also shown on the **Calculation** tab as “Training length check”.

- Fixed 28-day test window per shop; frozen evaluation winner only.
- Does **not** change the default chart model or Forecast holdout (still 365-day evaluation).
- Result: longer history lowers volume WAPE on all four shops; Bakery is most sensitive to short windows.

| Shop | WAPE @90 | WAPE @180 | WAPE @365 | Δ90 vs 365 |
|---|---:|---:|---:|---:|
| Dairy / Ridge | 20.36 | 17.22 | 14.72 | +5.64 pp |
| Bakery / Ridge | 57.56 | 35.06 | 19.83 | +37.73 pp |
| Pharmacy / Ridge | 47.24 | 45.11 | 39.74 | +7.50 pp |
| Walmart / SARIMA+holiday | 61.45 | 59.31 | 56.93 | +4.52 pp |

Re-run (optional): `manage.py run_train_length_ablation` — writes only the ablation JSON.

---

## 8.3 Bias check (winner forecasts vs test sold) — no config change

Reported only; **models were not retuned** to remove bias.

| Shop | Winner | Σ forecast − Σ sold | % of sold | Direction |
|---|---|---:|---:|---|
| Pharmacy | Ridge | −361.1 | **−20.9%** | Systematic **underprediction**, dominated by Paracetamol-class (−34.1%); other ATC groups within about ±8% |
| Bakery | Ridge | +949.8 | **+11.4%** | Systematic **overprediction** on most articles; Special bread under (−11%) |

**Pharmacy audit (procedure):** chronological 365+28 split; common test calendar 2019-09-11 → 2019-10-08 for all six ATC groups; missing calendar days filled with 0 before the window; all models scored on the same products/period except SARIMA + holiday (fails all six — no calendar exog). Winner via `evaluation_winner()` = Ridge (vol. WAPE 39.74%, `products_failed=0`), matching Forecast `chart_model` / `force_chosen`.

**Pharmacy Forecast ↔ Calculation consistency:** `Sale.quantity` is a float field. Pharmacy loads decimal POS units (no `int(round)`). After rebuild, HOLDOUT `actual_qty` / `calendar_qty` are stamped from the same evaluation arrays as Calculation, so Forecast KPIs/residuals match the scored JSON.

---

## 9. Artefacts / commands

| Shop | Scores JSON | Refresh |
|---|---|---|
| Walmart | `data/m5/item_eval/ca2_product_results.json` | `manage.py refresh_real_scores --shop walmart` |
| Dairy | `data/dairy/dairy_product_results.json` | `manage.py refresh_real_scores --shop dairy` |
| Bakery | `data/bakery/bakery_product_results.json` | `manage.py refresh_real_scores --shop bakery` |
| Pharmacy | `data/pharmacy/pharmacy_product_results.json` | `manage.py refresh_real_scores --shop pharmacy` |

Core code: `planner/services/model_suite.py`, `m5_items.py`, `dairy.py`, `bakery.py`, `pharmacy.py`, `forecast.py` (`force_chosen`).

---

## 10. Viva answers (short)

1. **Four real datasets?** Show that winners change by domain (grocery sparse, dairy dense, bakery weekly, pharmacy ATC).  
2. **Eight+ models?** Baselines + classical + ML + buffer; scored separately.  
3. **Chronological split?** Time series; random split leaks future.  
4. **MAE / RMSE / WAPE?** Absolute, squared-emphasizing, and scale-free volume error.  
5. **Why XGBoost isn’t always best?** Can overfit (train≪test on Dairy/Bakery).  
6. **ARIMA vs SARIMA?** SARIMA adds seasonal weekly component (+ optional calendar exog).  
7. **Why Walmart worse?** Intermittent/sparse daily demand.  
8. **Leakage?** Train-only fit; recursive own-preds on test; no shuffled future.  
9. **Overfitting?** Compare train vs test WAPE (now on Calculation).  
10. **Inventory?** Demand forecast + labelled assumption-based ROP; clothing has real stock UI.

---

## 11. Answers to the three final audit checks

### Check 1 — Model selection bias
**Yes — still selecting on the same 28-day test set.**  
`evaluation_winner()` picks the lowest volume-weighted WAPE on that holdout, and `rebuild_forecast(..., force_chosen=winner)` uses that model on the Forecast tab. The winner’s quoted test WAPE is therefore **slightly optimistic**. We acknowledge this in the UI selection note and list a separate validation / rolling-origin split as the proper next step. We have **not** claimed a fully independent final test.

### Check 2 — Seasonal naive leakage
**Implemented recursively without reading future actuals.**  
In `model_suite._seasonal_naive`:

1. History is seeded only from the **training** series passed in.  
2. For each forecast day `t`, the prediction is `history[t-7]` (or 0 if missing).  
3. That prediction is written into `history[t]` before the next step.  

So once inside the 28-day horizon, day 8 uses the model’s own day-1 forecast as the lag, not the true test sale. No accidental access to future actual sales.

### Check 4 — Nine approaches, eight forecasters
Present as **eight forecasting methods** (baselines, statistical, ML) plus **90-day P90** as a percentile demand-buffer benchmark, not a ninth ML model.

### Check 3 — Train vs test metric definitions
**Same WAPE formula; different prediction procedures (intentionally).**  

Shared metric (`score_window`):  
\[
\mathrm{WAPE} = 100 \times \sum |forecast - actual| \;/\; \sum actual
\]  
MAE / RMSE use the same absolute / squared errors.

| Block | How predictions are built |
|---|---|
| **Train WAPE** | In-sample: Ridge/XGBoost one-step with **true** lags on training days; Holt/SARIMA/ARIMA use **fitted values**; Seasonal naive uses `y_{t-7}` inside train. |
| **Test WAPE** | Out-of-sample: 28-day **recursive** forecast from the train origin (own preds as lags). |

So train vs test is a fair **overfitting screen**, but train is not a multi-step walk-forward validation. A held-out validation period would be stronger evidence of generalization — documented as a next step.

---

## 12. Final sanity checks (Dec 2026)

| Check | Result |
|---|---|
| JSON / DB / Forecast tab Dairy winner | **Ridge regression**; test vol. WAPE **14.72%**; `test_start`/`test_end` **2022-09-08 → 2022-10-05**; DB `ForecastRun.chosen_model` matches |
| Duplicate Dairy rows same product+date | **None** in raw Excel (one row per calendar day per product); loader uses last row if duplicates ever appeared |
| Bakery `qty <= 0` excluded | **1,295** negative ticket lines dropped (~0.5% of rows); zeros not present in CSV; treats file as net positive sales only (returns not netted into daily totals) |
| Older Dairy **22.21% Holt** figure | From **misaligned** per-product windows (Dec test for 6 SKUs vs Sep–Oct for product 5); do not cite in slides |

---

## 13. Next-step improvements (if time)

1. True train / validation / test (or rolling-origin) to remove selection bias.  
2. Prediction intervals from historical forecast errors.  
3. User-editable assumed on-hand / safety % on the sales-only shops.  

---

*Refreshed from re-scored JSON + aligned Forecast runs. Report intentionally omits live login credentials.*
