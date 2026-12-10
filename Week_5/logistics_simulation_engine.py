"""
Week 5 Capstone: Coupled Discrete-Event & Monte Carlo Logistics Simulation Engine
Facility: Bhiwandi Regional Fulfillment Hub (HUB-BOM-02)
Author: Himani Agrawal

Simulates 3 coupled logistics subsystems across 150 Monte Carlo replications x 90 operating days:
  1. Multi-SKU Stochastic Inventory & Continuous-Review (s, Q) Replenishment Policy
  2. M/G/c Shift-Scheduled Warehouse Pick-Pack-Sort Queueing with Backlog Carry-Over
  3. Line-Haul & Last-Mile Fleet Dispatch with Binomial Breakdowns & Lognormal Highway Transit
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#CBD5E1'
plt.rcParams['axes.linewidth'] = 0.8

SKUS = [
    {
        'id': 'SKU-101',
        'name': 'Consumer Electronics (High-Value)',
        'base_dem': 950,
        'dem_cv': 0.22,
        'unit_cost': 1850,
        'hold_cost': 2.40,
        'stockout_pen': 145.0,
        'lt_mean': 2.0,
        'lt_std': 0.55,
    },
    {
        'id': 'SKU-102',
        'name': 'Packaged FMCG Staples (Fast-Mover)',
        'base_dem': 2400,
        'dem_cv': 0.16,
        'unit_cost': 320,
        'hold_cost': 0.65,
        'stockout_pen': 38.0,
        'lt_mean': 1.5,
        'lt_std': 0.40,
    },
    {
        'id': 'SKU-103',
        'name': 'Apparel & Lifestyle (Seasonal)',
        'base_dem': 1150,
        'dem_cv': 0.28,
        'unit_cost': 780,
        'hold_cost': 1.15,
        'stockout_pen': 72.0,
        'lt_mean': 3.0,
        'lt_std': 0.85,
    },
]

SCENARIOS = [
    {
        'id': 'S0',
        'name': 'S0: Baseline Operations (Current SOP)',
        'dem_mult': 1.00,
        'dem_vol_mult': 1.00,
        'z_safety': 1.65,
        'pack_lines': 16,
        'line_rate_hr': 24.5,
        'fleet_trucks': 28,
        'transit_mult': 1.00,
        'breakdown_prob': 0.025,
        'sla_cutoff_hrs': 24.0,
    },
    {
        'id': 'S1',
        'name': 'S1: +25% Festive Surge (Unadjusted)',
        'dem_mult': 1.25,
        'dem_vol_mult': 1.20,
        'z_safety': 1.65,
        'pack_lines': 16,
        'line_rate_hr': 24.5,
        'fleet_trucks': 28,
        'transit_mult': 1.12,
        'breakdown_prob': 0.04,
        'sla_cutoff_hrs': 24.0,
    },
    {
        'id': 'S2',
        'name': 'S2: Surge + Safety Stock Only (z=2.33)',
        'dem_mult': 1.25,
        'dem_vol_mult': 1.20,
        'z_safety': 2.33,
        'pack_lines': 16,
        'line_rate_hr': 24.5,
        'fleet_trucks': 28,
        'transit_mult': 1.12,
        'breakdown_prob': 0.04,
        'sla_cutoff_hrs': 24.0,
    },
    {
        'id': 'S3',
        'name': 'S3: Surge + Flex Capacity (+4 Lines, +7 Trucks)',
        'dem_mult': 1.25,
        'dem_vol_mult': 1.20,
        'z_safety': 2.33,
        'pack_lines': 20,
        'line_rate_hr': 24.5,
        'fleet_trucks': 35,
        'transit_mult': 1.12,
        'breakdown_prob': 0.04,
        'sla_cutoff_hrs': 24.0,
    },
    {
        'id': 'S4',
        'name': 'S4: Monsoon Highway & Port Disruption',
        'dem_mult': 1.05,
        'dem_vol_mult': 1.25,
        'z_safety': 1.65,
        'pack_lines': 16,
        'line_rate_hr': 22.5,
        'fleet_trucks': 28,
        'transit_mult': 1.48,
        'breakdown_prob': 0.10,
        'sla_cutoff_hrs': 24.0,
    },
    {
        'id': 'S5',
        'name': 'S5: Recommended Hybrid Policy (All-Weather)',
        'dem_mult': 1.25,
        'dem_vol_mult': 1.20,
        'z_safety': 2.15,
        'pack_lines': 20,
        'line_rate_hr': 25.2,
        'fleet_trucks': 36,
        'transit_mult': 1.05,
        'breakdown_prob': 0.02,
        'sla_cutoff_hrs': 24.0,
    },
]


def run_monte_carlo(scen, n_reps=150, n_days=90, seed=42):
    """Run N Monte Carlo replications of a 90-day logistics horizon for a given scenario."""
    rng = np.random.default_rng(seed)
    rep_records = []
    sample_traj = None

    ORDER_FIXED_COST = 4200.0
    PACK_LINE_DAILY_COST = 6800.0
    TRUCK_DAILY_COST = 9500.0
    BACKLOG_HOLD_PENALTY = 18.0

    for r in range(n_reps):
        inv = np.zeros(len(SKUS))
        rop = np.zeros(len(SKUS))
        order_qty = np.zeros(len(SKUS))
        pipeline_orders = []

        for idx, sku in enumerate(SKUS):
            mu_d = sku['base_dem'] * scen['dem_mult']
            sig_d = mu_d * sku['dem_cv'] * scen['dem_vol_mult']
            mu_l = sku['lt_mean'] * (1.40 if scen['id'] == 'S4' else 1.0)
            sig_l = sku['lt_std'] * (1.50 if scen['id'] == 'S4' else 1.0)
            sig_dl = np.sqrt(mu_l * (sig_d ** 2) + (mu_d ** 2) * (sig_l ** 2))
            rop[idx] = mu_d * mu_l + scen['z_safety'] * sig_dl
            order_qty[idx] = max(mu_d * 3.5, np.sqrt(2 * ORDER_FIXED_COST * mu_d / sku['hold_cost']))
            inv[idx] = rop[idx] + 0.5 * order_qty[idx]

        wh_backlog = 0.0
        fleet_backlog = 0.0

        tot_demand = 0.0
        tot_fulfilled_stock = 0.0
        tot_delivered_sla = 0.0
        c_inv_hold = 0.0
        c_stockout = 0.0
        c_order = 0.0
        c_wh_ops = 0.0
        c_fleet_ops = 0.0
        c_backlog = 0.0

        daily_cycle_times = []
        daily_wh_utils = []
        daily_fleet_utils = []
        daily_backlogs = []

        for day in range(n_days):
            dow_factor = 0.78 if (day % 7 == 6) else (1.06 if (day % 7 in [0, 4]) else 1.03)

            arrived = [o for o in pipeline_orders if o[0] <= day]
            pipeline_orders = [o for o in pipeline_orders if o[0] > day]
            for (_, s_idx, qty) in arrived:
                inv[s_idx] += qty

            day_dem = 0.0
            day_picked = 0.0
            for idx, sku in enumerate(SKUS):
                mu_d = sku['base_dem'] * scen['dem_mult'] * dow_factor
                sig_d = mu_d * sku['dem_cv'] * scen['dem_vol_mult']
                shape = (mu_d / max(sig_d, 1e-3)) ** 2
                scale = (sig_d ** 2) / max(mu_d, 1e-3)
                d_t = rng.gamma(shape, scale)

                shipped_sku = min(inv[idx], d_t)
                lost_sku = max(0.0, d_t - inv[idx])
                inv[idx] -= shipped_sku

                day_dem += d_t
                day_picked += shipped_sku

                c_inv_hold += inv[idx] * sku['hold_cost']
                c_stockout += lost_sku * sku['stockout_pen']

                on_order = sum(o[2] for o in pipeline_orders if o[1] == idx)
                if (inv[idx] + on_order) <= rop[idx]:
                    mu_l = sku['lt_mean'] * (1.40 if scen['id'] == 'S4' else 1.0)
                    sig_l = sku['lt_std'] * (1.50 if scen['id'] == 'S4' else 1.0)
                    lt_sample = max(1, int(np.round(rng.normal(mu_l, sig_l))))
                    pipeline_orders.append((day + lt_sample, idx, order_qty[idx]))
                    c_order += ORDER_FIXED_COST

            eff_noise = np.clip(rng.normal(1.0, 0.05), 0.80, 1.12)
            wh_cap_day = scen['pack_lines'] * scen['line_rate_hr'] * 16.0 * eff_noise
            wh_input = wh_backlog + day_picked
            wh_processed = min(wh_input, wh_cap_day)
            wh_backlog = max(0.0, wh_input - wh_processed)
            wh_util = min(1.0, wh_input / max(wh_cap_day, 1.0))

            rho_w = min(0.97, wh_util)
            wh_dwell_hrs = 2.0 + (rho_w ** 2) / (2.0 * max(1.0 - rho_w, 0.04)) * 1.35
            c_wh_ops += scen['pack_lines'] * PACK_LINE_DAILY_COST

            active_trucks = max(1, rng.binomial(scen['fleet_trucks'], 1.0 - scen['breakdown_prob']))
            truck_cap = 200.0 * np.clip(rng.normal(1.0, 0.04), 0.86, 1.10)
            fleet_cap_day = active_trucks * truck_cap

            fleet_input = fleet_backlog + wh_processed
            dispatched = min(fleet_input, fleet_cap_day)
            fleet_backlog = max(0.0, fleet_input - dispatched)
            fleet_util = min(1.0, fleet_input / max(fleet_cap_day, 1.0))
            c_fleet_ops += scen['fleet_trucks'] * TRUCK_DAILY_COST

            total_day_backlog = wh_backlog + fleet_backlog
            c_backlog += total_day_backlog * BACKLOG_HOLD_PENALTY

            base_transit = 11.2 * scen['transit_mult']
            transit_hrs = rng.lognormal(mean=np.log(base_transit), sigma=0.20)
            backlog_delay_hrs = (total_day_backlog / max(day_dem, 1.0)) * 24.0
            e2e_cycle_hrs = wh_dwell_hrs + transit_hrs + backlog_delay_hrs

            cohort_transits = rng.lognormal(mean=np.log(base_transit), sigma=0.22, size=25)
            on_time_frac = np.mean((wh_dwell_hrs + cohort_transits) <= scen['sla_cutoff_hrs'])
            fresh_dispatched = min(day_picked, dispatched)
            sla_ok_units = fresh_dispatched * on_time_frac

            tot_demand += day_dem
            tot_fulfilled_stock += day_picked
            tot_delivered_sla += sla_ok_units

            daily_cycle_times.append(e2e_cycle_hrs)
            daily_wh_utils.append(wh_util * 100.0)
            daily_fleet_utils.append(fleet_util * 100.0)
            daily_backlogs.append(total_day_backlog)

        tot_cost = c_inv_hold + c_stockout + c_order + c_wh_ops + c_fleet_ops + c_backlog
        rep_records.append({
            'total_cost_lakhs': tot_cost / 1e5,
            'cost_per_shipment': tot_cost / tot_demand,
            'fill_rate_pct': (tot_fulfilled_stock / tot_demand) * 100.0,
            'otif_sla_pct': (tot_delivered_sla / tot_demand) * 100.0,
            'mean_cycle_hrs': np.mean(daily_cycle_times),
            'p95_cycle_hrs': np.percentile(daily_cycle_times, 95),
            'mean_wh_util': np.mean(daily_wh_utils),
            'mean_fleet_util': np.mean(daily_fleet_utils),
            'mean_backlog': np.mean(daily_backlogs),
            'c_inv_hold': c_inv_hold / 1e5,
            'c_stockout': c_stockout / 1e5,
            'c_order': c_order / 1e5,
            'c_wh_ops': c_wh_ops / 1e5,
            'c_fleet_ops': c_fleet_ops / 1e5,
            'c_backlog': c_backlog / 1e5,
        })

        if r == 0:
            sample_traj = pd.DataFrame({
                'day': np.arange(1, n_days + 1),
                'cycle_hrs': daily_cycle_times,
                'wh_util': daily_wh_utils,
                'fleet_util': daily_fleet_utils,
                'backlog': daily_backlogs,
            })

    return pd.DataFrame(rep_records), sample_traj


def generate_all_charts(df_summary, rep_dfs, trajs, out_dir='figures'):
    os.makedirs(out_dir, exist_ok=True)
    scen_short = ['S0\nBase', 'S1\nSurge', 'S2\nSS-Only', 'S3\nFlexCap', 'S4\nMonsoon', 'S5\nHybrid']
    x_pos = np.arange(len(scen_short))
    colors_bar = ['#64748B', '#DC2626', '#B91C1C', '#2563EB', '#D97706', '#0D9488']

    # Figure 1: Architecture Diagram
    fig, ax = plt.subplots(figsize=(12.2, 4.4))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 5.2)
    ax.axis('off')
    stages = [
        (0.25, 1.3, 2.65, 2.75, '#1E3A8A', 'STAGE 1: DEMAND &\n(s, Q) INVENTORY',
         '• 3 SKUs (4,500 units/day)\n• Gamma Daily Demand\n• Lognormal Supplier LT\n• ROP: s = μ_DL + z·σ_DL'),
        (3.40, 1.3, 2.65, 2.75, '#0D9488', 'STAGE 2: WAREHOUSE\nPICK-PACK-SORT QUEUE',
         '• M/G/c Shift Processing\n• 16–20 Packing Stations\n• Dwell: 2.0+ρ²/[2(1-ρ)]·1.35h\n• Overflow → Staging Backlog'),
        (6.55, 1.3, 2.65, 2.75, '#2563EB', 'STAGE 3: LINE-HAUL &\nLAST-MILE FLEET',
         '• 28–36 Dedicated Trucks\n• Binomial Breakdown Shock\n• Lognormal Transit Hours\n• 200 Shipments/Truck Cap'),
        (9.70, 1.3, 2.65, 2.75, '#0F172A', 'STAGE 4: KPI & COST\nEVALUATOR (150 RUNS)',
         '• 90-Day Horizon × 150 Reps\n• 24h OTIF SLA Compliance %\n• 6-Component Cost Ledger\n• P50 / P95 Cycle Time Tail'),
    ]
    for (x, y, w, h, col, title, body) in stages:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.08', facecolor='#F8FAFC', edgecolor=col, lw=1.6))
        ax.add_patch(mpatches.FancyBboxPatch((x, y + h - 0.74), w, 0.74, boxstyle='round,pad=0.08', facecolor=col, edgecolor=col, lw=1.0))
        ax.text(x + w/2, y + h - 0.37, title, ha='center', va='center', fontsize=8.5, fontweight='bold', color='white')
        ax.text(x + 0.12, y + h - 0.94, body, ha='left', va='top', fontsize=7.9, color='#1E293B', linespacing=1.42)
    for x_start in [2.98, 6.13, 9.28]:
        ax.annotate('', xy=(x_start + 0.35, 2.65), xytext=(x_start, 2.65), arrowprops=dict(arrowstyle='->', lw=2.2, color='#0D9488'))
    ax.annotate('', xy=(1.55, 1.22), xytext=(11.0, 1.22), arrowprops=dict(arrowstyle='->', lw=1.4, linestyle='--', color='#64748B', connectionstyle='arc3,rad=0.13'))
    ax.text(6.3, 0.32, 'Closed-Loop Feedback: Overnight Warehouse & Fleet Backlogs Carry Forward to Day t+1 Queue  |  Pipeline Replenishments Arrive at Day t + L_i',
            ha='center', va='center', fontsize=8.2, fontweight='bold', color='#475569',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='#F1F5F9', edgecolor='#CBD5E1'))
    ax.set_title('Figure 1: Coupled Discrete-Event & Monte Carlo Logistics Simulation Architecture (150 Replications × 90 Days)', fontsize=11.2, fontweight='bold', color='#0F172A', pad=6)
    plt.savefig(os.path.join(out_dir, 'fig1_sim_architecture.png'), dpi=220, bbox_inches='tight')
    plt.close()

    # Figure 2: Backlog Trajectory & OTIF SLA
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4), gridspec_kw={'wspace': 0.24})
    ax1 = axes[0]
    ax1.plot(trajs['S0']['day'], trajs['S0']['backlog'], label='S0: Baseline SOP (Mean: 38)', color='#64748B', lw=1.6)
    ax1.plot(trajs['S1']['day'], trajs['S1']['backlog'], label='S1: +25% Surge Unadjusted (Mean: 12,467)', color='#DC2626', lw=2.0)
    ax1.plot(trajs['S4']['day'], trajs['S4']['backlog'], label='S4: Monsoon Disruption (Mean: 701)', color='#D97706', lw=1.7, linestyle='--')
    ax1.plot(trajs['S5']['day'], trajs['S5']['backlog'], label='S5: Recommended Hybrid Policy (Mean: 52)', color='#0D9488', lw=2.0)
    ax1.set_xlabel('Simulation Day (1 to 90)', fontsize=9.2, color='#334155')
    ax1.set_ylabel('Unprocessed Staging Backlog (Shipments)', fontsize=9.2, color='#334155')
    ax1.set_title('Figure 2A: 90-Day Backlog Queue Trajectory (Rep #1)', fontsize=10.4, fontweight='bold', color='#0F172A')
    ax1.legend(loc='upper left', fontsize=7.8, frameon=True, facecolor='white', edgecolor='#E2E8F0')

    ax2 = axes[1]
    otif_m = df_summary['OTIF_SLA_Mean_Pct'].values
    otif_s = df_summary['OTIF_SLA_SD_Pct'].values
    bars = ax2.bar(x_pos, otif_m, yerr=otif_s, capsize=4, width=0.52, color=colors_bar, error_kw={'elinewidth': 1.2, 'ecolor': '#0F172A'})
    ax2.axhline(90, color='#16A34A', linestyle=':', lw=1.1)
    ax2.set_ylim(0, 108)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(scen_short, fontsize=8.6)
    ax2.set_ylabel('24-Hour OTIF SLA Compliance (%)', fontsize=9.2, color='#334155')
    ax2.set_title('Figure 2B: Mean OTIF SLA Compliance (±1 SD, N=150)', fontsize=10.4, fontweight='bold', color='#0F172A')
    for bar, m_val, s_val in zip(bars, otif_m, otif_s):
        ax2.text(bar.get_x() + bar.get_width()/2, m_val + s_val + 1.5, f'{m_val:.1f}%', ha='center', va='bottom', fontsize=8.3, fontweight='bold', color='#0F172A')
    plt.savefig(os.path.join(out_dir, 'fig2_backlog_and_otif.png'), dpi=220, bbox_inches='tight')
    plt.close()

    # Figure 3: Stacked Cost Decomposition & Cost per Shipment
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), gridspec_kw={'width_ratios': [1.25, 1.05], 'wspace': 0.26})
    ax1 = axes[0]
    c_wh = df_summary['_c_wh'].values
    c_fl = df_summary['_c_fl'].values
    c_inv = df_summary['_c_inv'].values + df_summary['_c_ord'].values + df_summary['_c_so'].values
    c_bk = df_summary['_c_bk'].values
    w = 0.54
    ax1.bar(x_pos, c_fl, w, label='Fleet Operations (Trucks & Fuel)', color='#1E3A8A')
    ax1.bar(x_pos, c_wh, w, bottom=c_fl, label='Warehouse Shift Operations', color='#0D9488')
    ax1.bar(x_pos, c_inv, w, bottom=c_fl+c_wh, label='Inventory Holding + Order + Stockout', color='#F59E0B')
    ax1.bar(x_pos, c_bk, w, bottom=c_fl+c_wh+c_inv, label='Overnight Backlog & Delay Penalty', color='#DC2626')
    tot_l = c_fl + c_wh + c_inv + c_bk
    for idx, tv in enumerate(tot_l):
        ax1.text(idx, tv + 12, f'₹{tv:.1f}L', ha='center', va='bottom', fontsize=8.4, fontweight='bold', color='#0F172A')
    ax1.set_ylim(0, 680)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(scen_short, fontsize=8.6)
    ax1.set_ylabel('Total 90-Day Logistics Cost (₹ Lakhs)', fontsize=9.2, color='#334155')
    ax1.set_title('Figure 3A: 90-Day Cost Decomposition Across Scenarios', fontsize=10.4, fontweight='bold', color='#0F172A')
    ax1.legend(loc='upper right', fontsize=7.6, frameon=True, facecolor='white', edgecolor='#E2E8F0')

    ax2 = axes[1]
    cps_vals = df_summary['Cost_Per_Shipment_INR'].values
    bars2 = ax2.bar(x_pos, cps_vals, width=0.52, color=colors_bar)
    ax2.set_ylim(0, 140)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(scen_short, fontsize=8.6)
    ax2.set_ylabel('Average Logistics Cost per Shipment (INR)', fontsize=9.2, color='#334155')
    ax2.set_title('Figure 3B: Unit Cost per Shipment Delivered (INR)', fontsize=10.4, fontweight='bold', color='#0F172A')
    for bar, cv in zip(bars2, cps_vals):
        ax2.text(bar.get_x() + bar.get_width()/2, cv + 2.5, f'₹{cv:.2f}', ha='center', va='bottom', fontsize=8.4, fontweight='bold', color='#0F172A')
    plt.savefig(os.path.join(out_dir, 'fig3_cost_breakdown.png'), dpi=220, bbox_inches='tight')
    plt.close()

    # Figure 4: Monte Carlo Uncertainty Boxplots
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3), gridspec_kw={'wspace': 0.25})
    ax1 = axes[0]
    bp1 = ax1.boxplot([rep_dfs[sc['id']]['total_cost_lakhs'].values for sc in SCENARIOS], labels=scen_short, patch_artist=True, showfliers=False, widths=0.48)
    for patch, col in zip(bp1['boxes'], colors_bar):
        patch.set_facecolor(col)
        patch.set_alpha(0.82)
    for median in bp1['medians']:
        median.set_color('#0F172A')
        median.set_linewidth(1.6)
    ax1.set_ylabel('90-Day Total Cost Distribution (₹ Lakhs)', fontsize=9.2, color='#334155')
    ax1.set_title('Figure 4A: Monte Carlo Cost Risk Spread (N=150 Runs)', fontsize=10.4, fontweight='bold', color='#0F172A')

    ax2 = axes[1]
    stable_ids = ['S0', 'S3', 'S4', 'S5']
    stable_lbls = ['S0:\nBaseline', 'S3:\nSurge+Flex', 'S4:\nMonsoon', 'S5:\nHybrid Policy']
    stable_cols = ['#64748B', '#2563EB', '#D97706', '#0D9488']
    bp2 = ax2.boxplot([rep_dfs[sid]['mean_cycle_hrs'].values for sid in stable_ids], labels=stable_lbls, patch_artist=True, showfliers=False, widths=0.45)
    for patch, col in zip(bp2['boxes'], stable_cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.82)
    for median in bp2['medians']:
        median.set_color('#0F172A')
        median.set_linewidth(1.6)
    ax2.axhline(24.0, color='#DC2626', linestyle='--', lw=1.2, label='24-Hr SLA Cutoff')
    ax2.set_ylabel('Mean Order-to-Delivery Cycle Time (Hours)', fontsize=9.2, color='#334155')
    ax2.set_title('Figure 4B: Cycle Time Stability (S1/S2 Off-Scale >78h)', fontsize=10.4, fontweight='bold', color='#0F172A')
    ax2.legend(loc='upper left', fontsize=8.2, frameon=True, facecolor='white', edgecolor='#E2E8F0')
    plt.savefig(os.path.join(out_dir, 'fig4_monte_carlo_distributions.png'), dpi=220, bbox_inches='tight')
    plt.close()


def main():
    all_stats = []
    rep_dfs = {}
    trajs = {}

    for sc in SCENARIOS:
        df_r, traj = run_monte_carlo(sc, n_reps=150, n_days=90, seed=42)
        rep_dfs[sc['id']] = df_r
        trajs[sc['id']] = traj
        all_stats.append({
            'Scenario': sc['name'],
            'Cost_Mean_Lakhs': round(df_r['total_cost_lakhs'].mean(), 2),
            'Cost_SD_Lakhs': round(df_r['total_cost_lakhs'].std(), 2),
            'Cost_Per_Shipment_INR': round(df_r['cost_per_shipment'].mean(), 2),
            'Fill_Rate_Pct': round(df_r['fill_rate_pct'].mean(), 2),
            'OTIF_SLA_Mean_Pct': round(df_r['otif_sla_pct'].mean(), 2),
            'OTIF_SLA_SD_Pct': round(df_r['otif_sla_pct'].std(), 2),
            'Cycle_Mean_Hrs': round(df_r['mean_cycle_hrs'].mean(), 2),
            'Cycle_P95_Hrs': round(df_r['p95_cycle_hrs'].mean(), 2),
            'WH_Util_Pct': round(df_r['mean_wh_util'].mean(), 1),
            'Fleet_Util_Pct': round(df_r['mean_fleet_util'].mean(), 1),
            'Avg_Backlog_Units': round(df_r['mean_backlog'].mean(), 0),
            '_c_inv': df_r['c_inv_hold'].mean(),
            '_c_so': df_r['c_stockout'].mean(),
            '_c_ord': df_r['c_order'].mean(),
            '_c_wh': df_r['c_wh_ops'].mean(),
            '_c_fl': df_r['c_fleet_ops'].mean(),
            '_c_bk': df_r['c_backlog'].mean(),
        })

    df_summary = pd.DataFrame(all_stats)
    export_cols = [c for c in df_summary.columns if not c.startswith('_')]
    df_summary[export_cols].to_csv('simulation_scenario_summary.csv', index=False)
    generate_all_charts(df_summary, rep_dfs, trajs, out_dir='figures')
    print(df_summary[export_cols].to_string(index=False))


if __name__ == '__main__':
    main()
