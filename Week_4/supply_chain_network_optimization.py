"""
Multi-Echelon Supply Chain Network Optimization Using Python (MILP)
====================================================================
Solves joint facility location (binary RDC activation) and two-stage continuous
freight allocation across a 3-Plant -> 4-RDC -> 6-Demand-Zone Indian logistics
network subject to capacity, flow conservation, and lane-level SLA constraints.

Author: Himani Agrawal
Solver: SciPy Optimize (HiGHS Branch-and-Cut MILP Engine)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.optimize import milp, LinearConstraint, Bounds

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#CBD5E1'
plt.rcParams['axes.linewidth'] = 0.8

# ==============================================================================
# 1. NETWORK DATA & EMPIRICAL PARAMETERS
# ==============================================================================
PLANTS = [
    {'id': 'P1', 'name': 'Pune Plant (MH)', 'cap': 14000, 'prod_cost': 42.0},
    {'id': 'P2', 'name': 'Sanand Plant (GJ)', 'cap': 16000, 'prod_cost': 39.5},
    {'id': 'P3', 'name': 'Pantnagar Plant (UK)', 'cap': 13000, 'prod_cost': 41.0},
]

RDCS = [
    {'id': 'DC1', 'name': 'Bhiwandi Mega-Hub (Mumbai)', 'cap': 16500, 'fixed_cost': 145000, 'handling_cost': 6.5},
    {'id': 'DC2', 'name': 'Indore Central RDC (MP)', 'cap': 13500, 'fixed_cost': 98000, 'handling_cost': 5.2},
    {'id': 'DC3', 'name': 'Gurugram North RDC (NCR)', 'cap': 15500, 'fixed_cost': 138000, 'handling_cost': 6.8},
    {'id': 'DC4', 'name': 'Nagpur Zero-Mile Hub (MH)', 'cap': 12500, 'fixed_cost': 92000, 'handling_cost': 5.0},
]

ZONES = [
    {'id': 'Z1', 'name': 'Mumbai & Konkan Metro', 'demand': 7800, 'max_lead_hrs': 16},
    {'id': 'Z2', 'name': 'Delhi NCR & Haryana', 'demand': 8200, 'max_lead_hrs': 16},
    {'id': 'Z3', 'name': 'Indore & Malwa Belt', 'demand': 4600, 'max_lead_hrs': 12},
    {'id': 'Z4', 'name': 'Bengaluru & South Corridor', 'demand': 6400, 'max_lead_hrs': 20},
    {'id': 'Z5', 'name': 'Kolkata & East Corridor', 'demand': 5100, 'max_lead_hrs': 22},
    {'id': 'Z6', 'name': 'Jaipur & Rajasthan Cluster', 'demand': 4400, 'max_lead_hrs': 16},
]

# Primary Line-Haul Transport Cost (INR/unit): Plant (3) -> RDC (4)
C_PLANT_RDC = np.array([
    [5.8,  11.4, 24.5, 14.8],
    [10.2, 8.9,  17.6, 16.5],
    [26.4, 19.2, 7.4,  21.8],
])

# Secondary Distribution Cost (INR/unit): RDC (4) -> Customer Zone (6)
C_RDC_ZONE = np.array([
    [3.5,  23.8, 12.6, 16.4, 29.5, 19.8],
    [12.4, 15.2, 3.2,  21.5, 24.2, 11.4],
    [24.1, 3.6,  15.8, 31.2, 22.8, 6.8],
    [14.9, 18.5, 10.5, 17.8, 18.2, 16.9],
])

# Secondary Distribution Transit Time (hours): RDC (4) -> Customer Zone (6)
T_RDC_ZONE = np.array([
    [3.0,  26.0, 13.5, 18.0, 34.0, 21.0],
    [13.5, 16.5, 2.5,  24.0, 27.5, 12.0],
    [26.5, 3.0,  17.0, 35.0, 25.0, 6.5],
    [16.0, 20.0, 11.0, 19.5, 20.5, 18.5],
])


# ==============================================================================
# 2. MIXED-INTEGER LINEAR PROGRAMMING (MILP) SOLVER
# ==============================================================================
def solve_supply_chain_milp(
    plant_caps, rdc_caps, rdc_fixed, zone_demands, zone_max_lead,
    c_p_r, c_r_z, t_r_z, enforce_sla=True, min_open_rdcs=1, max_open_rdcs=4,
    time_penalty_weight=0.0, blocked_plant_rdc=None
):
    n_p, n_r, n_z = len(PLANTS), len(RDCS), len(ZONES)
    n_x, n_y, n_z_vars = n_p * n_r, n_r * n_z, n_r
    total_vars = n_x + n_y + n_z_vars  # 40 variables (36 continuous + 4 binary)

    # Objective vector c
    c = np.zeros(total_vars)
    for i in range(n_p):
        for j in range(n_r):
            c[i * n_r + j] = PLANTS[i]['prod_cost'] + c_p_r[i, j]
    for j in range(n_r):
        for k in range(n_z):
            c[n_x + j * n_z + k] = (
                RDCS[j]['handling_cost'] + c_r_z[j, k] + time_penalty_weight * t_r_z[j, k]
            )
    for j in range(n_r):
        c[n_x + n_y + j] = rdc_fixed[j]

    # Bounds and binary integrality mask
    lb = np.zeros(total_vars)
    ub = np.full(total_vars, np.inf)
    integrality = np.zeros(total_vars)
    for j in range(n_r):
        ub[n_x + n_y + j] = 1.0
        integrality[n_x + n_y + j] = 1

    # SLA transit-time lane pruning
    if enforce_sla:
        for j in range(n_r):
            for k in range(n_z):
                if t_r_z[j, k] > zone_max_lead[k]:
                    ub[n_x + j * n_z + k] = 0.0

    # Primary corridor disruption masking
    if blocked_plant_rdc:
        for (pi, rj) in blocked_plant_rdc:
            ub[pi * n_r + rj] = 0.0

    rows_A, rows_lb, rows_ub = [], [], []

    # (C1) Plant supply capacity
    for i in range(n_p):
        row = np.zeros(total_vars)
        for j in range(n_r):
            row[i * n_r + j] = 1.0
        rows_A.append(row)
        rows_lb.append(-np.inf)
        rows_ub.append(plant_caps[i])

    # (C2) RDC Kirchhoff flow conservation
    for j in range(n_r):
        row = np.zeros(total_vars)
        for i in range(n_p):
            row[i * n_r + j] = 1.0
        for k in range(n_z):
            row[n_x + j * n_z + k] = -1.0
        rows_A.append(row)
        rows_lb.append(0.0)
        rows_ub.append(0.0)

    # (C3) RDC throughput capacity & Big-M facility linking
    for j in range(n_r):
        row = np.zeros(total_vars)
        for k in range(n_z):
            row[n_x + j * n_z + k] = 1.0
        row[n_x + n_y + j] = -rdc_caps[j]
        rows_A.append(row)
        rows_lb.append(-np.inf)
        rows_ub.append(0.0)

    # (C4) Customer demand fulfillment
    for k in range(n_z):
        row = np.zeros(total_vars)
        for j in range(n_r):
            row[n_x + j * n_z + k] = 1.0
        rows_A.append(row)
        rows_lb.append(zone_demands[k])
        rows_ub.append(zone_demands[k])

    # (C5) Active RDC cardinality bounds
    row_card = np.zeros(total_vars)
    for j in range(n_r):
        row_card[n_x + n_y + j] = 1.0
    rows_A.append(row_card)
    rows_lb.append(min_open_rdcs)
    rows_ub.append(max_open_rdcs)

    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(np.array(rows_A), rows_lb, rows_ub),
    )
    if not res.success:
        raise RuntimeError(f"Optimization failed: {res.message}")

    sol = res.x
    x_mat = np.abs(np.round(sol[:n_x].reshape(n_p, n_r), 1))
    y_mat = np.abs(np.round(sol[n_x:n_x + n_y].reshape(n_r, n_z), 1))
    z_vec = np.round(sol[n_x + n_y:]).astype(int)

    prod_cost = sum(x_mat[i, j] * PLANTS[i]['prod_cost'] for i in range(n_p) for j in range(n_r))
    p_r_trans = sum(x_mat[i, j] * c_p_r[i, j] for i in range(n_p) for j in range(n_r))
    r_z_trans = sum(y_mat[j, k] * c_r_z[j, k] for j in range(n_r) for k in range(n_z))
    handling = sum(y_mat[j, k] * RDCS[j]['handling_cost'] for j in range(n_r) for k in range(n_z))
    fixed = sum(z_vec[j] * rdc_fixed[j] for j in range(n_r))
    total_cost = prod_cost + p_r_trans + r_z_trans + handling + fixed

    total_units = sum(zone_demands)
    w_sec_lead = sum(y_mat[j, k] * t_r_z[j, k] for j in range(n_r) for k in range(n_z)) / total_units
    sla_units = sum(
        y_mat[j, k] for j in range(n_r) for k in range(n_z) if t_r_z[j, k] <= zone_max_lead[k]
    )
    sla_pct = (sla_units / total_units) * 100.0

    return {
        'total_cost': round(total_cost, 2),
        'prod_cost': round(prod_cost, 2),
        'primary_trans_cost': round(p_r_trans, 2),
        'secondary_trans_cost': round(r_z_trans, 2),
        'handling_cost': round(handling, 2),
        'fixed_cost': round(fixed, 2),
        'cost_per_unit': round(total_cost / total_units, 2),
        'weighted_delivery_hrs': round(w_sec_lead, 2),
        'sla_compliance_pct': round(sla_pct, 2),
        'open_rdcs': [RDCS[j]['id'] for j in range(n_r) if z_vec[j] == 1],
        'x_mat': x_mat,
        'y_mat': y_mat,
    }


def compute_heuristic_baseline(p_caps, r_caps, r_fixed, z_dem, z_sla):
    """Unoptimized 4-RDC nearest-cost dispatch baseline."""
    heur_y = np.zeros((4, 6))
    rem_rcap = r_caps.copy()
    for k in range(6):
        for j in np.argsort(C_RDC_ZONE[:, k]):
            alloc = min(z_dem[k] - heur_y[:, k].sum(), rem_rcap[j])
            heur_y[j, k] = alloc
            rem_rcap[j] -= alloc

    heur_x = np.zeros((3, 4))
    rem_pcap = p_caps.copy()
    for j in range(4):
        for i in np.argsort(C_PLANT_RDC[:, j]):
            alloc = min(heur_y[j].sum() - heur_x[:, j].sum(), rem_pcap[i])
            heur_x[i, j] = alloc
            rem_pcap[i] -= alloc

    h_prod = sum(heur_x[i, j] * PLANTS[i]['prod_cost'] for i in range(3) for j in range(4))
    h_p_r = sum(heur_x[i, j] * C_PLANT_RDC[i, j] for i in range(3) for j in range(4))
    h_r_z = sum(heur_y[j, k] * C_RDC_ZONE[j, k] for j in range(4) for k in range(6))
    h_hand = sum(heur_y[j, k] * RDCS[j]['handling_cost'] for j in range(4) for k in range(6))
    h_fix = sum(r_fixed)
    h_tot = h_prod + h_p_r + h_r_z + h_hand + h_fix
    h_lead = sum(heur_y[j, k] * T_RDC_ZONE[j, k] for j in range(4) for k in range(6)) / sum(z_dem)
    h_sla = (
        sum(heur_y[j, k] for j in range(4) for k in range(6) if T_RDC_ZONE[j, k] <= z_sla[k])
        / sum(z_dem)
        * 100.0
    )
    return {
        'total_cost': round(h_tot, 2),
        'prod_cost': round(h_prod, 2),
        'primary_trans_cost': round(h_p_r, 2),
        'secondary_trans_cost': round(h_r_z, 2),
        'handling_cost': round(h_hand, 2),
        'fixed_cost': round(h_fix, 2),
        'cost_per_unit': round(h_tot / sum(z_dem), 2),
        'weighted_delivery_hrs': round(h_lead, 2),
        'sla_compliance_pct': round(h_sla, 2),
        'open_rdcs': ['DC1', 'DC2', 'DC3', 'DC4'],
        'x_mat': heur_x,
        'y_mat': heur_y,
    }


def generate_visualizations(scenarios, out_dir="outputs"):
    os.makedirs(out_dir, exist_ok=True)
    s2 = scenarios['S2: SLA-Constrained Optimal MILP']

    # Figure 1: Network Flow Topology
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')
    ax.text(1.4, 9.55, 'ECHELON 1: PLANTS\n(Supply Capacity)', ha='center', va='center', fontsize=10.5, fontweight='bold', color='#1E3A8A')
    ax.text(5.0, 9.55, 'ECHELON 2: REGIONAL DCs\n(Facility Location & Cross-Dock)', ha='center', va='center', fontsize=10.5, fontweight='bold', color='#0D9488')
    ax.text(8.6, 9.55, 'ECHELON 3: DEMAND ZONES\n(SLA-Constrained Delivery)', ha='center', va='center', fontsize=10.5, fontweight='bold', color='#0F172A')

    p_coords = {0: (1.4, 7.6), 1: (1.4, 5.0), 2: (1.4, 2.4)}
    r_coords = {0: (5.0, 8.0), 1: (5.0, 6.0), 2: (5.0, 4.0), 3: (5.0, 2.0)}
    z_coords = {0: (8.6, 8.4), 1: (8.6, 7.0), 2: (8.6, 5.6), 3: (8.6, 4.2), 4: (8.6, 2.8), 5: (8.6, 1.4)}

    for i in range(3):
        for j in range(4):
            vol = s2['x_mat'][i, j]
            if vol > 0:
                x1, y1 = p_coords[i]
                x2, y2 = r_coords[j]
                lw = 1.2 + (vol / 14000.0) * 4.5
                ax.annotate('', xy=(x2 - 0.95, y2), xytext=(x1 + 0.95, y1),
                            arrowprops=dict(arrowstyle='->', lw=lw, color='#3B82F6', alpha=0.72, shrinkA=0, shrinkB=0))
                mx, my = (x1 + x2) / 2 - 0.15, (y1 + y2) / 2 + 0.22
                ax.text(mx, my, f'{int(vol):,} u', fontsize=8.3, fontweight='bold', color='#1E3A8A',
                        bbox=dict(boxstyle='round,pad=0.18', facecolor='#EFF6FF', edgecolor='#93C5FD', lw=0.7))

    for j in range(4):
        for k in range(6):
            vol = s2['y_mat'][j, k]
            if vol > 0:
                x1, y1 = r_coords[j]
                x2, y2 = z_coords[k]
                lw = 1.2 + (vol / 9000.0) * 4.2
                ax.annotate('', xy=(x2 - 0.95, y2), xytext=(x1 + 0.95, y1),
                            arrowprops=dict(arrowstyle='->', lw=lw, color='#0D9488', alpha=0.75, shrinkA=0, shrinkB=0))
                mx, my = (x1 + x2) / 2 + 0.1, (y1 + y2) / 2 + 0.18
                ax.text(mx, my, f'{int(vol):,} u ({T_RDC_ZONE[j, k]:.0f}h)', fontsize=8.0, fontweight='bold', color='#0F766E',
                        bbox=dict(boxstyle='round,pad=0.18', facecolor='#F0FDFA', edgecolor='#5EEAD4', lw=0.7))

    for i, p in enumerate(PLANTS):
        x, y = p_coords[i]
        used = int(s2['x_mat'][i].sum())
        box = mpatches.FancyBboxPatch((x - 0.95, y - 0.55), 1.9, 1.1, boxstyle='round,pad=0.08', facecolor='#1E3A8A', edgecolor='#0F172A', lw=1.2)
        ax.add_patch(box)
        ax.text(x, y + 0.16, f"{p['id']}: {p['name'].split(' (')[0]}", ha='center', va='center', fontsize=8.8, fontweight='bold', color='white')
        ax.text(x, y - 0.20, f"Out: {used:,} / {p['cap']:,} ({used/p['cap']*100:.0f}%)", ha='center', va='center', fontsize=7.8, color='#DBEAFE')

    for j, r in enumerate(RDCS):
        x, y = r_coords[j]
        used = int(s2['y_mat'][j].sum())
        is_open = used > 0
        box = mpatches.FancyBboxPatch((x - 0.95, y - 0.50), 1.9, 1.0, boxstyle='round,pad=0.08',
                                      facecolor='#0D9488' if is_open else '#E2E8F0',
                                      edgecolor='#0F766E' if is_open else '#94A3B8',
                                      lw=1.3, linestyle='-' if is_open else '--')
        ax.add_patch(box)
        ax.text(x, y + 0.16, f"{r['id']}: {r['name'].split(' (')[0]}", ha='center', va='center', fontsize=8.5, fontweight='bold', color='white' if is_open else '#475569')
        ax.text(x, y - 0.18, f"OPEN: {used:,}/{r['cap']:,}" if is_open else "CLOSED (Saves ₹98k/wk)", ha='center', va='center', fontsize=7.6, fontweight='bold', color='#CCFBF1' if is_open else '#64748B')

    for k, z in enumerate(ZONES):
        x, y = z_coords[k]
        box = mpatches.FancyBboxPatch((x - 0.95, y - 0.42), 1.9, 0.84, boxstyle='round,pad=0.06', facecolor='#F8FAFC', edgecolor='#334155', lw=1.1)
        ax.add_patch(box)
        ax.text(x, y + 0.13, f"{z['id']}: {z['name'].split(' &')[0]}", ha='center', va='center', fontsize=8.4, fontweight='bold', color='#0F172A')
        ax.text(x, y - 0.16, f"Dem: {z['demand']:,} | SLA <= {z['max_lead_hrs']}h", ha='center', va='center', fontsize=7.5, color='#475569')

    ax.set_title('Figure 1: Optimal Multi-Echelon Supply Chain Flow Topology (Scenario S2: ₹27.66L/wk)', fontsize=11.5, fontweight='bold', color='#0F172A', pad=8)
    plt.savefig(os.path.join(out_dir, 'fig1_network_topology.png'), dpi=220, bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    p_caps = [p['cap'] for p in PLANTS]
    r_caps = [r['cap'] for r in RDCS]
    r_fixed = [r['fixed_cost'] for r in RDCS]
    z_dem = [z['demand'] for z in ZONES]
    z_sla = [z['max_lead_hrs'] for z in ZONES]

    scenarios = {
        'S0: Unoptimized 4-DC Heuristic': compute_heuristic_baseline(p_caps, r_caps, r_fixed, z_dem, z_sla),
        'S1: Pure Cost MILP (No SLA)': solve_supply_chain_milp(
            p_caps, r_caps, r_fixed, z_dem, z_sla, C_PLANT_RDC, C_RDC_ZONE, T_RDC_ZONE, enforce_sla=False
        ),
        'S2: SLA-Constrained Optimal MILP': solve_supply_chain_milp(
            p_caps, r_caps, r_fixed, z_dem, z_sla, C_PLANT_RDC, C_RDC_ZONE, T_RDC_ZONE, enforce_sla=True
        ),
        'S3: +15% Festive Demand Surge': solve_supply_chain_milp(
            p_caps, r_caps, r_fixed, [int(round(d * 1.15)) for d in z_dem], z_sla, C_PLANT_RDC, C_RDC_ZONE, T_RDC_ZONE, enforce_sla=True
        ),
        'S4: Fuel Shock + Monsoon Disruption': solve_supply_chain_milp(
            p_caps, r_caps, r_fixed, z_dem, z_sla, C_PLANT_RDC * 1.25, C_RDC_ZONE * 1.25, T_RDC_ZONE,
            enforce_sla=True, blocked_plant_rdc=[(1, 0)]
        ),
        'S5: Express Speed-Weighted MILP': solve_supply_chain_milp(
            p_caps, r_caps, r_fixed, z_dem, z_sla, C_PLANT_RDC, C_RDC_ZONE, T_RDC_ZONE,
            enforce_sla=True, time_penalty_weight=0.55
        ),
    }

    rows = []
    for name, res in scenarios.items():
        rows.append({
            'Scenario': name,
            'Open RDCs': ', '.join(res['open_rdcs']),
            'Total Cost (INR)': res['total_cost'],
            'Cost/Unit (INR)': res['cost_per_unit'],
            'Fixed Cost': res['fixed_cost'],
            'Primary Trans': res['primary_trans_cost'],
            'Secondary Trans': res['secondary_trans_cost'],
            'Avg Delivery (hrs)': res['weighted_delivery_hrs'],
            'SLA Compliance (%)': res['sla_compliance_pct'],
        })

    df_summary = pd.DataFrame(rows)
    os.makedirs("outputs", exist_ok=True)
    df_summary.to_csv("outputs/scenario_comparison_summary.csv", index=False)
    generate_visualizations(scenarios, out_dir="outputs")
    print(df_summary.to_string(index=False))
