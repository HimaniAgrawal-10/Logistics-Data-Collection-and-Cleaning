# Predictive Modeling for Multi-Hub Demand Forecasting in Logistics

An end-to-end machine learning pipeline for forecasting daily shipment demand across regional logistics distribution centers (**Mumbai West `HUB-BOM-02`**, **Delhi NCR North `HUB-DEL-03`**, and **Indore Central `HUB-IDR-01`**) over a three-year operational horizon (2024–2026).

---

## Project Overview & Business Impact

In third-party logistics (3PL) and express freight networks, daily dispatch volume fluctuates sharply due to weekday B2B rhythms, month-end billing cutoffs, e-commerce mega-sale events, and monsoon weather disruptions. This project implements a leakage-free predictive modeling workflow evaluated out-of-sample on the high-volatility **Q4 2026 festive holdout window (October 1 – December 31, 2026; 276 hub-days)**.

### Key Results (Q4 2026 Holdout Benchmark)

| Model Architecture | Test MAE (Shipments) | Test RMSE | Test MAPE | Test R² | Mean Bias |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Seasonal Naive Baseline (Lag-7) | 621.32 | 966.93 | 13.02% | 0.7326 | -20.58 |
| Decision Tree (`max_depth=8`) | 440.92 | 648.37 | 9.83% | 0.8797 | -177.00 |
| Random Forest (`200 trees`) | 360.25 | 519.37 | 7.88% | 0.9228 | -142.01 |
| Ridge Regression (`L2, alpha=10.0`) | 330.77 | 444.36 | 6.89% | 0.9435 | -104.30 |
| **Gradient Boosting (Tuned)** | **297.82** | **414.88** | **6.32%** | **0.9508** | **-153.96** |

* **52.1% MAE Reduction:** Tuned Gradient Boosting cuts absolute forecast error by more than half compared to the Seasonal Naive baseline.
* **Primary Demand Drivers:** Same-weekday historical lags (`lag_7_shipments`: 67.87%, `lag_14_shipments`: 15.01%, `lag_28_shipments`: 4.32%), prior-day volume (`lag_1_shipments`: 3.69%), and promotional event indicators (`is_promo_event`: 3.37%) explain over 94% of split-gain importance.

---

## Repository Structure

```text
├── demand_forecasting_pipeline.py                # End-to-end data simulation, cleaning, feature engineering & modeling script
├── raw_logistics_demand_2024_2026.csv            # Raw 3-hub dataset (3,306 records with realistic ERP anomalies)
├── clean_logistics_demand.csv                    # Cleaned & imputed dataset (3,288 unique hub-days)
├── test_predictions_q4_2026.csv                  # Q4 2026 holdout actuals & multi-model predictions
├── feature_importances.csv                       # Ranked Gradient Boosting feature split-gain scores
├── Week3_Logistics_Demand_Forecasting_Report.docx # Comprehensive technical report with embedded charts
├── requirements.txt                              # Python dependencies
├── .gitignore                                    # Standard Python ignore rules
└── README.md                                     # Project documentation
```

---

## Methodology Highlights

1. **Domain-Aware Data Pre-Processing:**
   * **Deduplication:** Removed 18 exact duplicate ERP batch rows on composite key `(hub_id, date)`.
   * **Hub-Stratified Outlier Masking:** Flagged 11 corrupted sensor logs (4 negative counts and 7 extreme spikes) using physical lower bounds and hub-specific Tukey fences (`Q3 + 3.0 × IQR`).
   * **Weekday-Preserving Imputation:** Imputed missing shipment counts using a strictly shifted 4-week rolling same-day-of-week median per hub to prevent Sunday troughs from blending into Monday peaks.
2. **Leakage-Free Feature Engineering (34 Features):**
   * Strictly shifted autoregressive lags (`t-1` to `t-28`) and shifted rolling/EWM statistics (`s.shift(1)`).
   * Trigonometric cyclical encodings (`sin`/`cos` for day-of-week and month), month-end B2B flags, Q4 festive peak indicators, and lagged congestion telemetry (`lag_lead_time_1d`, `lag_weight_1d`).
3. **Chronological Validation:**
   * **Train:** Jan 29, 2024 – Jun 30, 2026 (2,652 rows)
   * **Validation:** Jul 1, 2026 – Sep 30, 2026 (276 rows)
   * **Holdout Test:** Oct 1, 2026 – Dec 31, 2026 (276 rows)

---

## Quickstart

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/logistics-demand-forecasting.git
cd logistics-demand-forecasting

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the end-to-end pipeline
python demand_forecasting_pipeline.py
```
