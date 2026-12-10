# Week 5: Stochastic Simulation & Scenario Analysis for Logistics Operations

**Author:** Himani Agrawal  
**Simulated Facility:** Bhiwandi Regional Fulfillment Hub (`HUB-BOM-02`)  
**Tech Stack:** Python 3.11, NumPy (`PCG64` RNG), Pandas, Matplotlib, python-docx  

---

## Overview

This repository contains a coupled **Discrete-Event and Monte Carlo stochastic simulation** modeling end-to-end fulfillment operations across **150 independent replications × 90 operating days** (`13,500` simulated hub-days per scenario; `81,000` total simulated days).

The simulation evaluates how stochastic demand spikes, supplier lead-time variability, warehouse shift queueing bottlenecks, and highway fleet disruptions interact across three coupled subsystems:
1. **Multi-SKU `(s, Q)` Inventory & Replenishment:** Consumer Electronics (`SKU-101`, `950/day`), FMCG Staples (`SKU-102`, `2,400/day`), and Seasonal Apparel (`SKU-103`, `1,150/day`) with day-of-week seasonality, right-skewed Gamma daily order arrivals, and Lognormal supplier lead times.
2. **Warehouse Pick-Pack-Sort Queueing (`M/G/c`):** 16–20 shift-scheduled packing lines with nonlinear queueing dwell times and overnight staging backlog carry-over.
3. **Line-Haul & Last-Mile Fleet Dispatch:** 28–36 dedicated trucks subject to Binomial daily breakdown shocks and Lognormal highway transit durations evaluated against a strict **24-hour OTIF SLA**.

---

## Scenario Comparison Summary (`N = 150` Replications × `90` Days)

| Scenario | 90-Day Total Cost | Unit Cost | Stock Fill % | 24h OTIF SLA % | Mean Cycle (P95) | Avg Backlog |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **S0: Baseline Operations (Current SOP)** | ₹355.13L ± 0.74L | ₹87.33 | 99.82% | 95.34% ± 2.01% | 15.56h (22.0h) | 38 units |
| **S1: +25% Festive Surge (Unadjusted)** | ₹560.36L ± 64.79L | ₹110.11 | 99.79% | 40.67% ± 5.76% | 78.21h (127.9h) | 12,467 units |
| **S2: Surge + Safety Stock Only (`z=2.33`)** | ₹578.10L ± 72.75L | ₹113.38 | 99.95% | 39.36% ± 5.80% | 82.57h (135.6h) | 13,443 units |
| **S3: Surge + Flex Capacity (`+4L, +7T`)** | ₹446.66L ± 1.10L | ₹87.74 | 99.95% | 90.01% ± 3.00% | 17.59h (27.6h) | 123 units |
| **S4: Monsoon Highway & Port Disruption** | ₹369.69L ± 5.44L | ₹86.57 | 99.70% | 50.22% ± 4.22% | 27.83h (44.7h) | 701 units |
| **S5: Recommended Hybrid Policy** | **₹453.59L ± 0.78L** | **₹89.15** | **99.92%** | **94.52% ± 2.42%** | **16.06h (23.0h)** | **52 units** |

---

## Repository Structure

```text
├── logistics_simulation_engine.py                          # Main Monte Carlo & Discrete-Event simulation script
├── simulation_scenario_summary.csv                         # Statistical KPI summary across 150 replications
├── Week5_Logistics_Simulation_Scenario_Analysis_Report.docx  # Full technical report with walkthroughs & charts
├── requirements.txt                                        # Python package dependencies
├── README.md                                               # Project overview and usage instructions
└── figures/
    ├── fig1_sim_architecture.png                           # 4-stage coupled simulation architecture diagram
    ├── fig2_backlog_and_otif.png                           # 90-day backlog trajectories & OTIF SLA bar chart
    ├── fig3_cost_breakdown.png                             # Stacked 90-day cost structure & unit cost chart
    └── fig4_monte_carlo_distributions.png                  # 150-replication Monte Carlo cost & cycle time boxplots
```

---

## Quickstart

```bash
pip install -r requirements.txt
python logistics_simulation_engine.py
```
