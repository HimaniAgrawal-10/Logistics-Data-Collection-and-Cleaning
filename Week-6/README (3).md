# Integrated Data Science Pipeline for Logistics Efficiency (Week 6 Capstone)

**Author:** Himani Agrawal  
**Domain:** Supply Chain Analytics, Predictive Modeling & Operations Research  

## Project Overview
This repository presents an end-to-end Python data science capstone designed to diagnose operational bottlenecks, predict shipment transit durations, and optimize monthly carrier allocations across five primary Indian freight corridors originating from Indore (`Indore-Mumbai`, `Indore-Delhi`, `Indore-Bengaluru`, `Indore-Hyderabad`, and `Indore-Pune`).

## Repository Structure
```text
├── data/
│   ├── raw_logistics_shipments.csv        # Raw shipment log (1,215 records with injected anomalies)
│   └── cleaned_logistics_shipments.csv    # Validated dataset (1,200 clean records + engineered KPIs)
├── src/
│   └── capstone_pipeline.py               # Modular ETL, EDA, ML, and Linear Programming pipeline
├── visualizations/
│   ├── 01_cost_by_route_carrier.png       # Corridor & carrier freight rate comparison
│   ├── 02_dwell_vs_transit_sla.png        # Warehouse dwell impact on SLA breaches
│   ├── 03_predictive_model_performance.png # Random Forest accuracy & feature importance
│   └── 04_optimization_results.png        # Baseline vs. LP-optimized spend & route allocation
├── reports/
│   └── Week6_Capstone_Logistics_Efficiency_Report.docx  # Executive technical submission report
└── requirements.txt
```

## Key Findings & Results
1. **Data Quality & Bottleneck Identification:** Cleaning 1,215 raw logs removed 15 duplicate records, corrected 8 negative dwell-time sensor errors, and imputed missing payload/dwell entries. Exploratory analysis revealed a **37.17% SLA delay rate**, driven heavily by an average warehouse dwell time of **5.34 hours**.
2. **Predictive Transit Modeling:** A tuned Random Forest Regressor achieved an **$R^2$ of 0.8926** ($MAE = 1.94$ hours, $RMSE = 2.53$ hours) on unseen test shipments, confirming corridor distance and warehouse dwell time as the top two drivers of delivery latency.
3. **Prescriptive Carrier Optimization:** Formulating a Linear Program (SciPy `HiGHS` solver) reduced monthly freight expenditure from **₹148.66 Lakhs** to **₹147.63 Lakhs** (**₹1,02,952/month** or **₹12.35 Lakhs/year** in direct cost savings) while lowering network-wide average transit time from **22.39 hours** to **21.97 hours**.

## How to Run
```bash
pip install -r requirements.txt
python src/capstone_pipeline.py
```
