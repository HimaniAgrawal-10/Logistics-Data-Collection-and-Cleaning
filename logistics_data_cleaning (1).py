"""
Week 1: Data Collection and Cleaning Strategies in Logistics
Dataset: NYC TLC Yellow Taxi Trip Records (January 2025)

Install:
    pip install pandas pyarrow requests

Run the reproducible demonstration:
    python logistics_data_cleaning.py --demo

Run on the public January 2025 NYC TLC dataset:
    python logistics_data_cleaning.py --download

Or clean a CSV file already downloaded:
    python logistics_data_cleaning.py --input path/to/file.csv

Outputs are written to the output/ folder.
"""

from pathlib import Path
import argparse
import requests
import pandas as pd

DATA_URL = (
    "https://d37ci6vzurychx.cloudfront.net/trip-data/"
    "yellow_tripdata_2025-01.parquet"
)
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)


def make_demo_data():
    """Create a small, clearly labelled teaching sample with common data issues."""
    rows = [
        ["T001", "2025-01-02 08:10:00", "2025-01-02 08:35:00", 5.2, 18.50, "Credit Card"],
        ["T002", "2025-01-02 09:00:00", "2025-01-02 09:22:00", 3.1, 14.00, "cash"],
        ["T003", "2025-01-02 10:15:00", "2025-01-02 10:50:00", None, 27.00, "Credit Card"],
        ["T004", None, "2025-01-02 11:30:00", 4.0, 16.00, "Cash"],
        ["T005", "2025-01-02 12:00:00", "2025-01-02 12:18:00", 2.4, 12.50, "credit card"],
        ["T005", "2025-01-02 12:00:00", "2025-01-02 12:18:00", 2.4, 12.50, "credit card"],
        ["T006", "2025-01-02 13:10:00", "2025-01-02 13:40:00", -2.0, 20.00, "Cash"],
        ["T007", "2025-01-02 14:05:00", "2025-01-02 14:30:00", 6.8, None, "Credit Card"],
        ["T008", "2025-01-02 15:00:00", "2025-01-02 15:20:00", 1.7, 10.00, "CARD"],
        ["T009", "2025-01-02 16:15:00", "2025-01-02 16:55:00", 8.3, 32.00, "Cash"],
    ]
    columns = [
        "trip_id", "pickup_datetime", "dropoff_datetime",
        "trip_distance", "fare_amount", "payment_type"
    ]
    return pd.DataFrame(rows, columns=columns)


def download_public_data():
    """Download the official NYC TLC January 2025 Yellow Taxi Parquet file."""
    target = OUTPUT_DIR / "yellow_tripdata_2025-01.parquet"
    if not target.exists():
        print("Downloading public NYC TLC dataset. The file may be large...")
        response = requests.get(DATA_URL, stream=True, timeout=120)
        response.raise_for_status()
        with open(target, "wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)
    return pd.read_parquet(target)


def preview_data(df):
    print("\\n--- DATA PREVIEW ---")
    print(df.head())
    print("\\nShape:", df.shape)
    print("\\nColumn types:\\n", df.dtypes)
    print("\\nMissing values:\\n", df.isna().sum())


def clean_logistics_data(df):
    """Apply conservative, documented cleaning rules to taxi-trip-like data."""
    cleaned = df.copy()
    initial_rows = len(cleaned)

    # Standardize column labels and text fields.
    cleaned.columns = (
        cleaned.columns.str.strip().str.lower().str.replace(" ", "_")
    )

    # Parse dates consistently; unparseable values become missing (NaT).
    for col in ["pickup_datetime", "dropoff_datetime"]:
        if col in cleaned.columns:
            cleaned[col] = pd.to_datetime(cleaned[col], errors="coerce")

    # Convert numeric fields safely; invalid text becomes NaN.
    for col in ["trip_distance", "fare_amount"]:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Remove exact duplicate rows.
    duplicate_count = int(cleaned.duplicated().sum())
    cleaned = cleaned.drop_duplicates()

    # Normalize payment labels when the field exists.
    if "payment_type" in cleaned.columns:
        cleaned["payment_type"] = (
            cleaned["payment_type"].astype("string").str.strip().str.lower()
            .replace({
                "credit card": "card",
                "credit": "card",
                "card": "card",
                "cash": "cash",
            })
        )

    # Derive missingness and validity indicators before applying row rules.
    missing_pickup = (
        int(cleaned["pickup_datetime"].isna().sum())
        if "pickup_datetime" in cleaned.columns else 0
    )
    missing_distance = (
        int(cleaned["trip_distance"].isna().sum())
        if "trip_distance" in cleaned.columns else 0
    )
    invalid_distance = (
        int((cleaned["trip_distance"] <= 0).sum())
        if "trip_distance" in cleaned.columns else 0
    )

    # Critical fields are required for trip-level time/distance analysis.
    required = [
        c for c in ["pickup_datetime", "dropoff_datetime", "trip_distance"]
        if c in cleaned.columns
    ]
    if required:
        cleaned = cleaned.dropna(subset=required)

    # A non-positive distance is not meaningful for a completed trip.
    if "trip_distance" in cleaned.columns:
        cleaned = cleaned[cleaned["trip_distance"] > 0]

    # Keep non-negative fares; missing fare is retained because fare analysis
    # can be performed separately and dropping it would discard trip records.
    if "fare_amount" in cleaned.columns:
        cleaned = cleaned[
            cleaned["fare_amount"].isna() | (cleaned["fare_amount"] >= 0)
        ]

    # Add useful quality checks.
    if {"pickup_datetime", "dropoff_datetime"}.issubset(cleaned.columns):
        cleaned["trip_duration_minutes"] = (
            cleaned["dropoff_datetime"] - cleaned["pickup_datetime"]
        ).dt.total_seconds() / 60
        cleaned.loc[
            cleaned["trip_duration_minutes"] < 0, "trip_duration_minutes"
        ] = pd.NA

    summary = {
        "input_rows": initial_rows,
        "exact_duplicates_removed": duplicate_count,
        "missing_pickup_after_deduplication": missing_pickup,
        "missing_distance_after_deduplication": missing_distance,
        "non_positive_distance_rows_detected": invalid_distance,
        "output_rows": len(cleaned),
        "rows_removed_total": initial_rows - len(cleaned),
    }
    return cleaned, summary


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true",
                       help="Run on the included small illustrative sample.")
    group.add_argument("--download", action="store_true",
                       help="Download and process the public NYC TLC dataset.")
    group.add_argument("--input", type=str,
                       help="Path to a local CSV or Parquet dataset.")
    args = parser.parse_args()

    if args.demo:
        df = make_demo_data()
        print("Running the illustrative teaching sample (not the full TLC dataset).")
    elif args.download:
        df = download_public_data()
        # Map official TLC column names to the common names used by this script.
        df = df.rename(columns={
            "tpep_pickup_datetime": "pickup_datetime",
            "tpep_dropoff_datetime": "dropoff_datetime",
            "trip_distance": "trip_distance",
            "fare_amount": "fare_amount",
            "payment_type": "payment_type",
        })
    else:
        file_path = Path(args.input)
        if file_path.suffix.lower() == ".parquet":
            df = pd.read_parquet(file_path)
        else:
            df = pd.read_csv(file_path)

    preview_data(df)
    cleaned, summary = clean_logistics_data(df)

    cleaned.to_csv(OUTPUT_DIR / "cleaned_logistics_data.csv", index=False)
    with open(OUTPUT_DIR / "cleaning_summary.txt", "w", encoding="utf-8") as f:
        for key, value in summary.items():
            f.write(f"{key}: {value}\\n")

    print("\\n--- CLEANING SUMMARY ---")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print("\\nSaved cleaned data to output/cleaned_logistics_data.csv")


if __name__ == "__main__":
    main()
