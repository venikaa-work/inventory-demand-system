# Calendra — Real-data forecasting procedure (Walmart, Dairy, Bakery)

Updated after external review. This note documents the evaluation protocol, model suite, train-vs-test checks, chart alignment, known limitations, and inventory-assumption module.

**App:** Calendra (Django)  
**Shops:** `/walmart/`, `/dairy/`, `/bakery/` (local demo server)  
Clothing (Nara) is a separate catalogue and is not covered here.

---

## 0. Fixes applied after review

| Red flag | Resolution |
|---|---|
| Forecast tab ≠ Calculation winner | Forecast chart now uses the **evaluation-suite winner** (`force_chosen`). Walmart → SARIMA + holiday calendar; Dairy → Holt-Winters; Bakery → Ridge. |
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
| Dairy | **Holt-Winters** | 22.21% |
| Bakery | **Ridge regression** | 19.83% |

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

### Dairy
| Model | Train WAPE | Test WAPE | Reading |
|---|---:|---:|---|
| Holt-Winters | 23.53 | **22.21** | Train ≈ test → reasonable generalization (**winner**) |
| Ridge | 22.98 | 23.88 | Close |
| XGBoost | **15.03** | 23.74 | Train much lower → **possible mild overfitting** |
| Seasonal naive | 30.10 | 27.32 | Simple weekly copy; beaten by Holt/Ridge |
| SARIMA + holiday | — | — | Failed all 7 (no calendar variation) |
| SARIMA weekly | 23.70 | 22.75 | Failed 1 product (Berry yogurt, LU error) — use Fair WAPE |

### Bakery
| Model | Train WAPE | Test WAPE | Reading |
|---|---:|---:|---|
| Ridge | 29.09 | **19.83** | Winner; multi-step test can beat one-step train WAPE |
| Holt-Winters | 29.24 | 24.12 | Solid |
| XGBoost | **19.15** | 30.51 | Clearer **overfit signal** (fits train, worse on test) |
| Seasonal naive | 40.30 | 50.35 | Beaten by Ridge/Holt |
| Weekday average | — | 77.90 | Weak on this shop |

**How to say this in viva:**  
“We compare one-step train WAPE with 28-day recursive test WAPE. Holt on Dairy generalizes cleanly. XGBoost shows a train≪test gap on Dairy and Bakery, so we do not treat it as the production chart model there.”

---

## 4. Shop details

### 4.1 Walmart (M5 CA_2)
- 9 products; train 2015-03-29 → 2016-03-27; test 2016-03-28 → 2016-04-24; `as_of` 2016-04-25.
- Holiday/SNAP calendar available → SARIMA + calendar runs.
- Best test volume WAPE: **56.93%** (SARIMA + holiday).
- Error is high because several items are intermittent/sparse (few units in 28 days).

### 4.2 Dairy (MEVGAL Zenodo)
- 7 anonymised yogurt-line products (display names are stand-ins).
- Train 2021-12-04 → 2022-12-03; test 2022-12-04 → 2022-12-31; `as_of` 2023-01-01.
- Best: **Holt-Winters 22.21%** (Fair WAPE 21.27% on the common product set).
- SARIMA + holiday fails all 7 (documented).
- SARIMA weekly fails Berry yogurt (LU decomposition) → sold total differs; Fair WAPE is the comparable column.

### 4.3 Bakery (French bakery tickets)
- 8 high-volume articles aggregated to daily units.
- Train 2021-09-03 → 2022-09-02; test 2022-09-03 → 2022-09-30; `as_of` 2022-10-01.
- Best: **Ridge 19.83%**.
- Traditional baguette alone: Ridge test WAPE ≈ 11.5%.
- Seasonal naive (~50% WAPE) shows sophisticated models do beat a weekly-copy baseline here.

---

## 5. 90-day P90

P90 takes the 90th percentile of the last 90 training days and holds that level flat.  
It is a **percentile-based demand buffer benchmark** for conservative planning, **not** an expected-sales point forecast.  
It is expected to overestimate when scored with WAPE against actual sold units (Walmart ~117%, Dairy ~76%, Bakery ~228%).

---

## 6. Inventory planning (assumptions)

Walmart / Dairy / Bakery files are **sales-only** (no true shelf inventory).

The Forecast sidebar shows a clearly labelled sketch:

- Assumed on hand ≈ 50% of next-30 expected units (configurable assumption, not dataset stock).
- Lead-time demand = expected_30 × lead_days / 30.
- Safety stock = 20% of lead-time demand.
- ROP = lead-time demand + safety stock.
- Suggested order = max(0, ROP − assumed on hand).

This connects demand forecasts to inventory language without fabricating “real” shelf counts.

Clothing (Nara) remains the shop with genuine on-hand / reorder UI.

---

## 7. What the Forecast graph shows

- Past ~90 days: actual sold (noisy).
- From `as_of`: forward forecast from the **evaluation winner**.
- Dairy now uses **Holt-Winters** on the chart (not Ridge).
- Walmart uses **SARIMA + holiday calendar**.
- Bakery uses **Ridge**.

Smooth / repeating weekly structure on the forecast segment is normal for expected-demand models.

---

## 8. Dataset scale honesty

- Walmart: 9 products  
- Dairy: 7 products  
- Bakery: 8 products  

Appropriate for a minor-project prototype. Do not claim production-scale validation across thousands of SKUs.

---

## 9. Artefacts / commands

| Shop | Scores JSON | Refresh |
|---|---|---|
| Walmart | `data/m5/item_eval/ca2_product_results.json` | `manage.py refresh_real_scores --shop walmart` |
| Dairy | `data/dairy/dairy_product_results.json` | `manage.py refresh_real_scores --shop dairy` |
| Bakery | `data/bakery/bakery_product_results.json` | `manage.py refresh_real_scores --shop bakery` |

Core code: `planner/services/model_suite.py`, `m5_items.py`, `dairy.py`, `bakery.py`, `forecast.py` (`force_chosen`).

---

## 10. Viva answers (short)

1. **Three datasets?** Show that winners change by domain.  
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

## 12. Next-step improvements (if time)

1. True train / validation / test (or rolling-origin) to remove selection bias.  
2. Prediction intervals from historical forecast errors.  
3. User-editable assumed on-hand / safety % on the sales-only shops.  

---

*Refreshed from re-scored JSON + aligned Forecast runs. Report intentionally omits live login credentials.*
