# Multi-Echelon Supply Chain Network Optimization Using Python (MILP)

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-1E3A8A.svg)](https://www.python.org/)
[![Solver: SciPy HiGHS](https://img.shields.io/badge/Solver-SciPy%20HiGHS%20MILP-0D9488.svg)](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html)
[![Status: Optimal](https://img.shields.io/badge/MIP%20Gap-0.00%25%20Global%20Optimal-16A34A.svg)](#key-results)

## Overview
This repository implements a **Mixed-Integer Linear Programming (MILP)** model in Python to jointly optimize **facility location** (binary Regional Distribution Center activation) and **two-stage continuous freight allocation** across a three-echelon Indian FMCG and e-commerce supply chain network.

### Modeled Network Topology
* **Echelon 1 — Manufacturing Plants (3 Nodes, 43,000 pallet-units/week total capacity):**
  * `P1`: Pune Plant (Maharashtra) — 14,000 units/wk @ ₹42.00/unit
  * `P2`: Sanand Plant (Gujarat) — 16,000 units/wk @ ₹39.50/unit
  * `P3`: Pantnagar Plant (Uttarakhand) — 13,000 units/wk @ ₹41.00/unit
* **Echelon 2 — Candidate Regional Distribution Centers (4 Nodes):**
  * `DC1`: Bhiwandi Mega-Hub (Mumbai) — 16,500 units/wk | ₹1,45,000/wk lease | ₹6.50/unit handling
  * `DC2`: Indore Central RDC (Madhya Pradesh) — 13,500 units/wk | ₹98,000/wk lease | ₹5.20/unit handling
  * `DC3`: Gurugram North RDC (Delhi NCR) — 15,500 units/wk | ₹1,38,000/wk lease | ₹6.80/unit handling
  * `DC4`: Nagpur Zero-Mile Hub (Maharashtra) — 12,500 units/wk | ₹92,000/wk lease | ₹5.00/unit handling
* **Echelon 3 — Customer Demand Zones (6 Corridors, 36,500 pallet-units/week baseline demand):**
  * `Z1` Mumbai Metro (7,800 u, SLA ≤ 16h), `Z2` Delhi NCR (8,200 u, SLA ≤ 16h), `Z3` Indore Belt (4,600 u, SLA ≤ 12h), `Z4` Bengaluru Corridor (6,400 u, SLA ≤ 20h), `Z5` Kolkata Corridor (5,100 u, SLA ≤ 22h), `Z6` Jaipur Cluster (4,400 u, SLA ≤ 16h).

---

## Mathematical Formulation
The optimization problem contains **40 decision variables** (`36` continuous freight flows + `4` binary RDC indicators) and **18 linear constraints**:

$$\min \sum_{i,j} (C_i^{\text{prod}} + C_{i,j}^{\text{prim}}) x_{i,j} + \sum_{j,k} (C_j^{\text{hand}} + C_{j,k}^{\text{sec}} + \lambda t_{j,k}) y_{j,k} + \sum_j F_j z_j$$

Subject to:
1. **Plant Supply Capacity:** $\sum_j x_{i,j} \le \text{Cap}_i^{\text{plant}}$
2. **RDC Flow Conservation:** $\sum_i x_{i,j} - \sum_k y_{j,k} = 0$
3. **RDC Throughput & Big-M Activation:** $\sum_k y_{j,k} - \text{Cap}_j^{\text{RDC}} z_j \le 0$
4. **Customer Demand Satisfaction:** $\sum_j y_{j,k} = \text{Dem}_k$
5. **Facility Cardinality & SLA Lane Pruning:** $1 \le \sum_j z_j \le 4$ and $y_{j,k} = 0$ whenever $t_{j,k} > T_k^{\max}$.

---

## Key Scenario Results

| Scenario | Active RDCs | Weekly Cost (INR) | Landed Cost / Unit | Avg Delivery Lead | SLA Compliance |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **S0: Unoptimized 4-DC Heuristic** | `DC1, DC2, DC3, DC4` | ₹27,96,860 | ₹76.63 | 8.43 hrs | 100.0% |
| **S1: Pure Cost MILP (No SLA Caps)** | `DC1, DC2, DC3` | ₹26,97,720 | ₹73.91 | 9.41 hrs | 86.03% |
| **S2: SLA-Constrained Optimal MILP** | **`DC1, DC3, DC4`** | **₹27,66,480** | **₹75.79** | **9.51 hrs** | **100.0%** |
| **S3: +15% Festive Demand Surge** | `DC1, DC3, DC4` | ₹31,42,155 | ₹74.86 | 9.51 hrs | 100.0% |
| **S4: +25% Fuel + Monsoon Block** | `DC1, DC3, DC4` | ₹29,35,443 | ₹80.42 | 9.51 hrs | 100.0% |
| **S5: Express Speed-Weighted (λ=0.55)** | `DC1, DC3, DC4` | ₹27,66,480 | ₹75.79 | 9.51 hrs | 100.0% |

---

## Quickstart

```bash
pip install numpy pandas scipy matplotlib
python supply_chain_network_optimization.py
```

### Repository Structure
```text
├── supply_chain_network_optimization.py                  # Core MILP formulation, HiGHS solver & scenario engine
├── README.md                                             # Mathematical specification & benchmark summary
├── Week4_Supply_Chain_Network_Optimization_Report.docx   # Full executive & technical report
└── outputs/
    └── fig1_network_topology.png                         # Optimal multi-echelon flow diagram
```
