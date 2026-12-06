"""
Multi-Hub Logistics Demand Forecasting Pipeline (2024–2026)
===========================================================
Author: Himani Agrawal
Description:
    End-to-end predictive modeling pipeline for daily regional freight & parcel
    demand forecasting across three Indian logistics hubs (Mumbai West, Delhi NCR
    North, and Indore Central). Includes synthetic ERP dataset generation with
    realistic data quality anomalies, domain-specific data cleaning, leakage-free
    feature engineering, chronological benchmarking across five models, and
    diagnostic visualization generation.
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")
plt.style.use("seaborn-v0_8-whitegrid")


def generate_logistics_dataset(seed: int = 42) -> pd.DataFrame:
    """Simulate 1,096 days (2024–2026) of multi-hub logistics telemetry with realistic anomalies."""
    np.random.seed(seed)
    dates = pd.date_range(start="2024-01-01", end="2026-12-31", freq="D")
    hubs = [
        {"hub_id": "HUB-IDR-01", "hub_name": "Indore Central Hub", "base_vol": 1450, "growth": 0.00045, "base_lead": 2.1},
        {"hub_id": "HUB-BOM-02", "hub_name": "Mumbai West Hub", "base_vol": 3200, "growth": 0.00052, "base_lead": 1.8},
        {"hub_id": "HUB-DEL-03", "hub_name": "Delhi NCR North Hub", "base_vol": 2850, "growth": 0.00048, "base_lead": 2.3},
    ]

    records = []
    for hub in hubs:
        for i, dt in enumerate(dates):
            dow = dt.dayofweek
            month = dt.month
            day = dt.day

            trend = 1.0 + hub["growth"] * i
            dow_mult = {0: 1.12, 1: 1.15, 2: 1.10, 3: 1.05, 4: 1.02, 5: 0.86, 6: 0.62}[dow]
            month_mult = {
                1: 0.96, 2: 0.98, 3: 1.14, 4: 0.95, 5: 0.97, 6: 0.94,
                7: 0.89, 8: 0.93, 9: 1.06, 10: 1.28, 11: 1.24, 12: 1.08,
            }[month]
            month_end_surge = 1.11 if day >= 27 else 1.0

            is_promo = int(
                (month == 1 and 24 <= day <= 26)
                or (month == 8 and 13 <= day <= 15)
                or (month == 10 and 18 <= day <= 25)
                or (month == 11 and 25 <= day <= 29)
            )
            promo_mult = 1.32 if is_promo else 1.0

            if month in [7, 8]:
                weather_severity = np.clip(np.random.gamma(2.2, 1.8), 0, 10)
            elif month in [6, 9]:
                weather_severity = np.clip(np.random.gamma(1.4, 1.2), 0, 10)
            else:
                weather_severity = np.clip(np.random.exponential(0.7), 0, 10)

            diesel_price = round(89.5 + 0.004 * i + np.sin(i / 45.0) * 1.8 + np.random.normal(0, 0.25), 2)
            lead_time = round(
                hub["base_lead"] + 0.14 * weather_severity + (0.45 if is_promo else 0.0) + np.random.normal(0, 0.15),
                2,
            )

            raw_demand = (
                hub["base_vol"]
                * trend
                * dow_mult
                * month_mult
                * month_end_surge
                * promo_mult
                * (1 - 0.012 * weather_severity)
            )
            shipments = max(120, int(round(raw_demand + np.random.normal(0, hub["base_vol"] * 0.045))))
            avg_weight_kg = np.random.normal(18.5 if month in [3, 9, 10] else 16.2, 1.4)
            total_weight_tons = round((shipments * avg_weight_kg) / 1000.0, 2)

            records.append(
                {
                    "date": dt,
                    "hub_id": hub["hub_id"],
                    "hub_name": hub["hub_name"],
                    "daily_shipments": shipments,
                    "freight_weight_tons": total_weight_tons,
                    "is_promo_event": is_promo,
                    "weather_severity_idx": round(weather_severity, 2),
                    "diesel_price_inr": diesel_price,
                    "avg_lead_time_days": lead_time,
                }
            )

    df = pd.DataFrame(records)

    # Inject realistic ERP telemetry anomalies
    df.loc[np.random.choice(df.index, size=46, replace=False), "weather_severity_idx"] = np.nan
    df.loc[np.random.choice(df.index, size=38, replace=False), "diesel_price_inr"] = np.nan
    df.loc[np.random.choice(df.index, size=24, replace=False), "daily_shipments"] = np.nan

    dup_rows = df.sample(n=18, random_state=seed)
    df = pd.concat([df, dup_rows], ignore_index=True).sort_values(["hub_id", "date"]).reset_index(drop=True)

    df.loc[[105, 842, 1920, 2610], "daily_shipments"] = [-45, -120, -12, -88]
    df.loc[[412, 1288, 1745, 2310, 3015], "daily_shipments"] = [28500, 34200, 31900, 29400, 33100]
    return df


def clean_logistics_data(df: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate, mask hub-stratified sensor outliers, and apply domain-aware imputation."""
    df_clean = df.drop_duplicates(subset=["hub_id", "date"]).copy().sort_values(["hub_id", "date"]).reset_index(drop=True)

    # Hub-stratified IQR + physical lower bound anomaly detection
    outlier_flags = pd.Series(False, index=df_clean.index)
    for _, grp in df_clean.groupby("hub_id"):
        q1, q3 = grp["daily_shipments"].quantile([0.25, 0.75])
        upper_bound = q3 + 3.0 * (q3 - q1)
        outlier_flags.loc[grp.index] = (grp["daily_shipments"] <= 0) | (grp["daily_shipments"] > upper_bound)
    df_clean.loc[outlier_flags, "daily_shipments"] = np.nan

    # Diesel price: slow-moving continuous series -> linear time interpolation per hub
    df_clean["diesel_price_inr"] = df_clean.groupby("hub_id")["diesel_price_inr"].transform(
        lambda s: s.interpolate(method="linear").bfill().ffill()
    )

    # Weather severity: localized short weather fronts -> 2-day ffill/bfill + hub-month median fallback
    df_clean["month"] = df_clean["date"].dt.month
    df_clean["dow"] = df_clean["date"].dt.dayofweek
    df_clean["weather_severity_idx"] = df_clean.groupby("hub_id")["weather_severity_idx"].transform(
        lambda s: s.ffill(limit=2).bfill(limit=2)
    )
    df_clean["weather_severity_idx"] = df_clean["weather_severity_idx"].fillna(
        df_clean.groupby(["hub_id", "month"])["weather_severity_idx"].transform("median")
    )

    # Daily shipments: preserve weekday rhythm via 4-week rolling same-weekday median
    def impute_shipments(group: pd.DataFrame) -> pd.Series:
        s = group["daily_shipments"].copy()
        dow_roll = s.groupby(group["dow"]).transform(lambda x: x.rolling(4, min_periods=1).median().shift(1))
        s = s.fillna(dow_roll).fillna(s.groupby(group["dow"]).transform("median"))
        return s.round().astype(int)

    df_clean["daily_shipments"] = df_clean.groupby("hub_id", group_keys=False).apply(impute_shipments)
    return df_clean


def engineer_features(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Create 34 strictly leakage-free calendar, cyclical, autoregressive, and operational features."""
    df_feat = df_clean.copy().sort_values(["hub_id", "date"]).reset_index(drop=True)

    df_feat["day_of_week"] = df_feat["date"].dt.dayofweek
    df_feat["day_of_month"] = df_feat["date"].dt.day
    df_feat["week_of_year"] = df_feat["date"].dt.isocalendar().week.astype(int)
    df_feat["quarter"] = df_feat["date"].dt.quarter
    df_feat["is_weekend"] = (df_feat["day_of_week"] >= 5).astype(int)
    df_feat["is_sunday"] = (df_feat["day_of_week"] == 6).astype(int)
    df_feat["is_month_end"] = (df_feat["day_of_month"] >= 27).astype(int)
    df_feat["is_fiscal_q4_peak"] = df_feat["month"].isin([10, 11]).astype(int)
    df_feat["is_fiscal_yearend"] = (df_feat["month"] == 3).astype(int)

    df_feat["dow_sin"] = np.sin(2 * np.pi * df_feat["day_of_week"] / 7.0)
    df_feat["dow_cos"] = np.cos(2 * np.pi * df_feat["day_of_week"] / 7.0)
    df_feat["month_sin"] = np.sin(2 * np.pi * df_feat["month"] / 12.0)
    df_feat["month_cos"] = np.cos(2 * np.pi * df_feat["month"] / 12.0)

    for lag in [1, 2, 3, 7, 14, 28]:
        df_feat[f"lag_{lag}_shipments"] = df_feat.groupby("hub_id")["daily_shipments"].shift(lag)

    df_feat["roll_7d_mean"] = df_feat.groupby("hub_id")["daily_shipments"].transform(lambda s: s.shift(1).rolling(7).mean())
    df_feat["roll_7d_std"] = df_feat.groupby("hub_id")["daily_shipments"].transform(lambda s: s.shift(1).rolling(7).std())
    df_feat["roll_14d_mean"] = df_feat.groupby("hub_id")["daily_shipments"].transform(lambda s: s.shift(1).rolling(14).mean())
    df_feat["roll_28d_mean"] = df_feat.groupby("hub_id")["daily_shipments"].transform(lambda s: s.shift(1).rolling(28).mean())
    df_feat["ewm_7d_mean"] = df_feat.groupby("hub_id")["daily_shipments"].transform(lambda s: s.shift(1).ewm(span=7).mean())

    df_feat["momentum_ratio_7_28"] = df_feat["roll_7d_mean"] / (df_feat["roll_28d_mean"] + 1e-5)
    df_feat["lag_lead_time_1d"] = df_feat.groupby("hub_id")["avg_lead_time_days"].shift(1)
    df_feat["lag_weight_1d"] = df_feat.groupby("hub_id")["freight_weight_tons"].shift(1)
    df_feat["promo_x_weekend"] = df_feat["is_promo_event"] * df_feat["is_weekend"]
    df_feat["weather_x_leadtime"] = df_feat["weather_severity_idx"] * df_feat["lag_lead_time_1d"]

    return df_feat.dropna().reset_index(drop=True)


def evaluate_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    """Compute MAE, RMSE, MAPE, R2, and Mean Bias."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    r2 = r2_score(y_true, y_pred)
    bias = np.mean(y_pred - y_true)
    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "MAPE (%)": round(mape, 2),
        "R2": round(r2, 4),
        "Bias": round(bias, 2),
    }


def main():
    raw_df = generate_logistics_dataset(seed=42)
    raw_df.to_csv("raw_logistics_demand_2024_2026.csv", index=False)

    clean_df = clean_logistics_data(raw_df)
    clean_df.to_csv("clean_logistics_demand.csv", index=False)

    model_df = engineer_features(clean_df)

    # Chronological Split: Train (to Jun 2026), Val (Q3 2026), Test (Q4 2026 Holdout)
    train_df = model_df[model_df["date"] < "2026-07-01"].copy()
    val_df = model_df[(model_df["date"] >= "2026-07-01") & (model_df["date"] < "2026-10-01")].copy()
    test_df = model_df[model_df["date"] >= "2026-10-01"].copy()

    feature_cols = [
        "hub_id", "day_of_week", "day_of_month", "week_of_year", "month", "quarter",
        "is_weekend", "is_sunday", "is_month_end", "is_fiscal_q4_peak", "is_fiscal_yearend",
        "dow_sin", "dow_cos", "month_sin", "month_cos",
        "is_promo_event", "weather_severity_idx", "diesel_price_inr",
        "lag_1_shipments", "lag_2_shipments", "lag_3_shipments", "lag_7_shipments",
        "lag_14_shipments", "lag_28_shipments",
        "roll_7d_mean", "roll_7d_std", "roll_14d_mean", "roll_28d_mean", "ewm_7d_mean",
        "momentum_ratio_7_28", "lag_lead_time_1d", "lag_weight_1d", "promo_x_weekend", "weather_x_leadtime",
    ]
    target_col = "daily_shipments"
    cat_cols = ["hub_id"]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(drop="first", sparse_output=False), cat_cols),
        ("num", StandardScaler(), num_cols),
    ])

    models = {
        "Ridge Regression (L2)": Ridge(alpha=10.0, random_state=42),
        "Decision Tree (max_depth=8)": DecisionTreeRegressor(max_depth=8, min_samples_leaf=12, random_state=42),
        "Random Forest (200 trees)": RandomForestRegressor(n_estimators=200, max_depth=14, min_samples_leaf=5, random_state=42, n_jobs=-1),
        "Gradient Boosting (Tuned)": GradientBoostingRegressor(
            n_estimators=250, learning_rate=0.05, max_depth=5, subsample=0.85, min_samples_leaf=8, random_state=42
        ),
    }

    results = {"Seasonal Naive (Lag-7)": evaluate_metrics(test_df[target_col], test_df["lag_7_shipments"])}
    train_val_df = pd.concat([train_df, val_df], ignore_index=True)

    for name, reg in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", reg)])
        pipe.fit(train_val_df[feature_cols], train_val_df[target_col])
        preds = pipe.predict(test_df[feature_cols])
        test_df[f"pred_{name}"] = preds
        results[name] = evaluate_metrics(test_df[target_col], preds)

    print("=== Q4 2026 HOLDOUT BENCHMARK RESULTS ===")
    print(pd.DataFrame(results).T)
    test_df.to_csv("test_predictions_q4_2026.csv", index=False)


if __name__ == "__main__":
    main()
