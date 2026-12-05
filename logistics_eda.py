"""
Week 2: Exploratory Data Analysis and Visualization of Logistics Data
Dataset: NYC TLC Yellow Taxi Trip Records (January 2025)

Run:
    pip install pandas numpy matplotlib seaborn pyarrow python-docx
    python logistics_eda.py

The script downloads the public January 2025 TLC parquet file, cleans a
manageable sample, performs EDA, saves charts/tables, and creates a
data-driven Word report. The report's numerical findings are calculated
from the downloaded data at runtime; no results are fabricated.
"""
from pathlib import Path
from urllib.request import urlretrieve
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from docx import Document
from docx.shared import Inches, Pt

warnings.filterwarnings("ignore", category=FutureWarning)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
CHART_DIR = OUTPUT_DIR / "charts"
OUTPUT_DIR.mkdir(exist_ok=True)
CHART_DIR.mkdir(exist_ok=True)

DATA_URL = (
    "https://d37ci6vzurychx.cloudfront.net/trip-data/"
    "yellow_tripdata_2025-01.parquet"
)
DATA_FILE = BASE_DIR / "yellow_tripdata_2025-01.parquet"
MAX_ROWS = 200_000  # Change to None to analyze the entire monthly file.

def load_data():
    if not DATA_FILE.exists():
        print("Downloading official NYC TLC January 2025 dataset...")
        urlretrieve(DATA_URL, DATA_FILE)
    print("Reading dataset...")
    df = pd.read_parquet(DATA_FILE)
    if MAX_ROWS is not None and len(df) > MAX_ROWS:
        df = df.sample(n=MAX_ROWS, random_state=42)
    return df

def clean_data(df):
    required = [
        "tpep_pickup_datetime", "tpep_dropoff_datetime",
        "passenger_count", "trip_distance", "fare_amount", "total_amount"
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    data = df.copy()
    for col in ["tpep_pickup_datetime", "tpep_dropoff_datetime"]:
        data[col] = pd.to_datetime(data[col], errors="coerce")

    numeric_cols = ["passenger_count", "trip_distance", "fare_amount", "total_amount"]
    for col in numeric_cols:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna(subset=required)
    data["trip_duration_min"] = (
        data["tpep_dropoff_datetime"] - data["tpep_pickup_datetime"]
    ).dt.total_seconds() / 60

    # Remove records that cannot represent plausible completed passenger trips.
    data = data[
        (data["trip_distance"] > 0) &
        (data["trip_distance"] <= 100) &
        (data["fare_amount"] > 0) &
        (data["total_amount"] > 0) &
        (data["trip_duration_min"] > 0) &
        (data["trip_duration_min"] <= 240) &
        (data["passenger_count"] >= 0) &
        (data["passenger_count"] <= 8)
    ].copy()

    data["pickup_hour"] = data["tpep_pickup_datetime"].dt.hour
    data["pickup_day"] = data["tpep_pickup_datetime"].dt.day_name()
    data["fare_per_mile"] = data["fare_amount"] / data["trip_distance"]
    return data

def make_charts(df):
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(8, 5))
    sns.histplot(df["trip_distance"], bins=40, kde=True)
    plt.xlim(0, min(30, df["trip_distance"].quantile(0.99)))
    plt.title("Distribution of Trip Distance")
    plt.xlabel("Trip distance (miles)")
    plt.ylabel("Number of trips")
    plt.tight_layout()
    plt.savefig(CHART_DIR / "trip_distance_histogram.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.histplot(df["trip_duration_min"], bins=40, kde=True)
    plt.xlim(0, min(120, df["trip_duration_min"].quantile(0.99)))
    plt.title("Distribution of Trip Duration")
    plt.xlabel("Trip duration (minutes)")
    plt.ylabel("Number of trips")
    plt.tight_layout()
    plt.savefig(CHART_DIR / "trip_duration_histogram.png", dpi=160)
    plt.close()

    plot_df = df.sample(min(len(df), 8000), random_state=42)
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=plot_df, x="trip_distance", y="fare_amount",
                    alpha=0.35, s=18)
    plt.xlim(0, min(30, df["trip_distance"].quantile(0.99)))
    plt.ylim(0, min(200, df["fare_amount"].quantile(0.99)))
    plt.title("Trip Distance vs. Fare Amount")
    plt.xlabel("Trip distance (miles)")
    plt.ylabel("Fare amount (USD)")
    plt.tight_layout()
    plt.savefig(CHART_DIR / "distance_vs_fare_scatter.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.boxplot(x=df["fare_amount"].clip(upper=df["fare_amount"].quantile(0.98)))
    plt.title("Fare Amount Distribution (values capped at 98th percentile for display)")
    plt.xlabel("Fare amount (USD)")
    plt.tight_layout()
    plt.savefig(CHART_DIR / "fare_amount_boxplot.png", dpi=160)
    plt.close()

    corr_cols = ["passenger_count", "trip_distance", "trip_duration_min",
                 "fare_amount", "total_amount"]
    plt.figure(figsize=(8, 6))
    sns.heatmap(df[corr_cols].corr(), annot=True, cmap="coolwarm",
                fmt=".2f", vmin=-1, vmax=1)
    plt.title("Correlation Between Selected Trip Variables")
    plt.tight_layout()
    plt.savefig(CHART_DIR / "correlation_heatmap.png", dpi=160)
    plt.close()

    hourly = df.groupby("pickup_hour").size().reindex(range(24), fill_value=0)
    plt.figure(figsize=(8, 5))
    sns.lineplot(x=hourly.index, y=hourly.values, marker="o")
    plt.xticks(range(24))
    plt.title("Trip Volume by Pickup Hour")
    plt.xlabel("Pickup hour (24-hour clock)")
    plt.ylabel("Number of trips in analyzed sample")
    plt.tight_layout()
    plt.savefig(CHART_DIR / "hourly_trip_volume.png", dpi=160)
    plt.close()

def add_picture(doc, filename, caption):
    path = CHART_DIR / filename
    if path.exists():
        doc.add_picture(str(path), width=Inches(6.0))
        p = doc.add_paragraph(caption)
        p.alignment = 1

def build_report(df, raw_count):
    doc = Document()
    styles = doc.styles
    styles["Normal"].font.name = "Calibri"
    styles["Normal"].font.size = Pt(10.5)

    title = doc.add_heading("Exploratory Data Analysis and Visualization of Logistics Data", 0)
    title.alignment = 1
    p = doc.add_paragraph("Week 2 Internship Assignment")
    p.alignment = 1
    p = doc.add_paragraph("Dataset: NYC Yellow Taxi Trip Records — January 2025")
    p.alignment = 1
    doc.add_paragraph("Prepared by: Himani Agrawal")
    doc.add_page_break()

    doc.add_heading("1. Introduction", level=1)
    doc.add_paragraph(
        "Exploratory Data Analysis (EDA) helps convert raw operational data into "
        "useful information. This project studies taxi trip records as a practical "
        "transportation and urban-mobility dataset. The analysis explores trip "
        "distance, duration, fare amounts, pickup-hour demand and relationships "
        "between numerical variables."
    )

    doc.add_heading("2. Objectives", level=1)
    for item in [
        "Inspect the structure, data types and quality of a public transportation dataset.",
        "Clean missing, invalid and implausible trip records.",
        "Summarize key trip variables using Pandas descriptive statistics.",
        "Use charts to identify distributions, relationships and demand patterns.",
        "Translate the observed patterns into operational insights and recommendations."
    ]:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("3. Dataset and Source", level=1)
    doc.add_paragraph(
        "The project uses the NYC Taxi & Limousine Commission (TLC) Yellow Taxi "
        "Trip Records for January 2025. The public file is distributed in Parquet "
        "format. Relevant fields include pickup and drop-off timestamps, passenger "
        "count, trip distance, fare amount and total amount."
    )
    doc.add_paragraph(
        "Official source: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page"
    )
    doc.add_paragraph(
        f"The downloaded file contained {raw_count:,} records before sampling. "
        f"This run analyzed {len(df):,} records after the configured sample and "
        "cleaning steps. MAX_ROWS in the Python script controls the sample size."
    )

    doc.add_heading("4. Tools and Methodology", level=1)
    doc.add_paragraph(
        "Python was used with Pandas and NumPy for data handling, Matplotlib and "
        "Seaborn for visualization, and python-docx for report generation. "
        "The script downloads the official Parquet file, parses timestamps, "
        "converts numeric columns, removes incomplete records, derives trip "
        "duration and pickup hour, and filters clearly invalid values."
    )
    doc.add_paragraph(
        "Cleaning rules remove non-positive distances, fares, totals and durations, "
        "trips longer than 100 miles, durations above 240 minutes, and passenger "
        "counts outside the selected range. These are analytical filters, not "
        "official TLC rules; they are stated to make the analysis reproducible."
    )

    doc.add_heading("5. Dataset Overview and Descriptive Statistics", level=1)
    doc.add_paragraph(f"Rows after cleaning: {len(df):,}")
    doc.add_paragraph("Selected-variable descriptive statistics:")
    summary = df[["passenger_count", "trip_distance", "trip_duration_min",
                  "fare_amount", "total_amount"]].describe().round(2)
    table = doc.add_table(rows=1, cols=len(summary.columns)+1)
    table.style = "Light Shading Accent 1"
    hdr = table.rows[0].cells
    hdr[0].text = "Statistic"
    for j, col in enumerate(summary.columns, 1):
        hdr[j].text = col
    for idx, row in summary.iterrows():
        cells = table.add_row().cells
        cells[0].text = str(idx)
        for j, value in enumerate(row, 1):
            cells[j].text = f"{value:,.2f}"

    doc.add_heading("6. Visualizations and Interpretation", level=1)
    doc.add_paragraph(
        "The following figures are generated from the cleaned dataset during "
        "execution of the accompanying Python script. Interpretations are based "
        "on the computed sample; the sample size and filters should be considered "
        "when comparing results."
    )
    add_picture(doc, "trip_distance_histogram.png",
                "Figure 1. Trip-distance histogram. This shows the frequency and spread of trip lengths. A concentration at shorter distances may indicate frequent local journeys.")
    add_picture(doc, "trip_duration_histogram.png",
                "Figure 2. Trip-duration histogram. This shows how long trips take and whether unusually long durations remain after cleaning.")
    add_picture(doc, "distance_vs_fare_scatter.png",
                "Figure 3. Distance versus fare. A positive relationship is expected because longer trips generally incur higher base fares; dispersion may reflect traffic, route and pricing effects.")
    add_picture(doc, "fare_amount_boxplot.png",
                "Figure 4. Fare box plot. The box plot highlights the median, spread and potential extreme fare observations.")
    add_picture(doc, "correlation_heatmap.png",
                "Figure 5. Correlation heatmap. Correlation measures linear association, not causation. Stronger positive association between distance and fare would be consistent with distance-based pricing.")
    add_picture(doc, "hourly_trip_volume.png",
                "Figure 6. Pickup-hour trip volume. Peaks indicate higher observed demand periods in the analyzed records and can inform staffing and vehicle availability planning.")

    doc.add_heading("7. Key Findings", level=1)
    median_dist = df["trip_distance"].median()
    median_dur = df["trip_duration_min"].median()
    median_fare = df["fare_amount"].median()
    corr = df["trip_distance"].corr(df["fare_amount"])
    peak_hour = int(df.groupby("pickup_hour").size().idxmax())
    doc.add_paragraph(
        f"In this analyzed sample, median trip distance was {median_dist:.2f} miles, "
        f"median trip duration was {median_dur:.1f} minutes, and median fare amount "
        f"was ${median_fare:.2f}. The Pearson correlation between trip distance "
        f"and fare amount was {corr:.2f}. The busiest pickup hour in the sample "
        f"was {peak_hour:02d}:00 based on record counts."
    )
    doc.add_paragraph(
        "These statistics describe the selected January 2025 records and the "
        "cleaning/sample settings used in this run. They should not be treated as "
        "a full-year result or as a complete measure of all NYC transportation."
    )

    doc.add_heading("8. Logistics Insights and Recommendations", level=1)
    recommendations = [
        "Demand planning: Use the hourly trip-volume chart to identify high-demand periods and plan driver availability accordingly.",
        "Service monitoring: Track trip duration alongside distance; unusually long journeys for similar distances may warrant investigation of congestion or routing conditions.",
        "Fare and revenue analysis: Monitor distance-fare relationships and investigate unusual fare observations before using them for operational decisions.",
        "Data quality: Maintain automated checks for missing timestamps, non-positive distances, invalid fares and implausible durations.",
        "Continuous improvement: Repeat the same analysis across multiple months and compare weekday/weekend and seasonal patterns before making long-term decisions."
    ]
    for item in recommendations:
        doc.add_paragraph(item, style="List Bullet")

    doc.add_heading("9. Limitations", level=1)
    doc.add_paragraph(
        "This is a taxi-trip dataset and therefore represents one segment of urban "
        "transportation rather than freight, warehousing or the entire logistics "
        "industry. The script analyzes a reproducible random sample by default "
        "for practical memory use. Correlation does not prove causation, and "
        "cleaning filters may affect the distributions. Results can change if "
        "MAX_ROWS or filtering rules are changed."
    )

    doc.add_heading("10. Conclusion", level=1)
    doc.add_paragraph(
        "This project demonstrates a complete introductory EDA workflow: obtaining "
        "a public dataset, checking and cleaning records, deriving useful variables, "
        "summarizing data and creating visualizations. The resulting analysis "
        "illustrates how trip distance, duration, fare and pickup-hour demand can "
        "support transportation planning and performance monitoring. Further "
        "work could compare multiple months, add pickup/drop-off zone analysis, "
        "and study weekday versus weekend demand."
    )

    doc.add_heading("11. References", level=1)
    doc.add_paragraph("NYC Taxi & Limousine Commission — Trip Record Data: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page")
    doc.add_paragraph("Pandas documentation: https://pandas.pydata.org/docs/")
    doc.add_paragraph("Matplotlib documentation: https://matplotlib.org/stable/")
    doc.add_paragraph("Seaborn documentation: https://seaborn.pydata.org/")

    report_path = OUTPUT_DIR / "Week2_Logistics_EDA_Report.docx"
    doc.save(report_path)
    return report_path

def main():
    raw = load_data()
    raw_count = len(raw)
    cleaned = clean_data(raw)
    if cleaned.empty:
        raise RuntimeError("No rows remain after cleaning. Review the source file and filters.")
    cleaned.to_csv(OUTPUT_DIR / "cleaned_logistics_data_sample.csv", index=False)
    cleaned.describe(include="all").to_csv(OUTPUT_DIR / "descriptive_statistics.csv")
    make_charts(cleaned)
    report_path = build_report(cleaned, raw_count)
    print(f"\nAnalysis complete. Cleaned records: {len(cleaned):,}")
    print(f"Word report created: {report_path}")
    print(f"Charts and CSV outputs saved in: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
