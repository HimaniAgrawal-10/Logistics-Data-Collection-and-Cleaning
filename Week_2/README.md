# Week 2: Exploratory Data Analysis and Visualization of Logistics Data

## Project overview
This project performs exploratory data analysis on the publicly available NYC Yellow Taxi Trip Records for January 2025. It uses Python, Pandas, NumPy, Matplotlib and Seaborn to inspect trip patterns, clean data, calculate descriptive statistics and create visualizations.

## Dataset
- Publisher: NYC Taxi & Limousine Commission (TLC)
- Official information page: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
- January 2025 Parquet file: https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet

The Python script downloads the file automatically on first run. The dataset is large, so the script analyzes a reproducible random sample of up to 200,000 records by default. Change `MAX_ROWS = 200_000` to `MAX_ROWS = None` in the script to analyze the full file (requires more memory and processing time).

## Files
- `logistics_eda.py` — downloads, cleans, analyzes and visualizes the data, then creates a data-driven Word report.
- `Week2_Logistics_EDA_Report.docx` — report template/initial report. Run the script to generate the completed report with actual statistics and charts at `outputs/Week2_Logistics_EDA_Report.docx`.

## Setup
Install Python 3.10 or later, then run:

```bash
pip install pandas numpy matplotlib seaborn pyarrow python-docx
```

## Run
Place `logistics_eda.py` in this folder and run:

```bash
python logistics_eda.py
```

The script creates an `outputs` folder containing:
- the completed Word report with figures and statistics;
- PNG charts;
- cleaned sample data in CSV format;
- descriptive statistics in CSV format.

## Visualizations
1. Trip-distance histogram
2. Trip-duration histogram
3. Trip distance versus fare scatter plot
4. Fare amount box plot
5. Correlation heatmap
6. Trip volume by pickup hour

## Important notes
The report's numerical results are calculated from the downloaded dataset when the script runs. They are not hard-coded or fabricated. The cleaning thresholds are analytical choices documented in the script and report. Correlation does not imply causation. This taxi dataset represents urban passenger transportation, not every logistics activity.

## Author
Himani Agrawal
