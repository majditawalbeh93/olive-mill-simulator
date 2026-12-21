import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from olive_mill_simpy import run_simulation

os.makedirs("results", exist_ok=True)
SEEDS = list(range(300, 330))  # 30 independent replications (CRN)
POLICIES = ["FIFO", "SPT", "APPOINTMENTS", "HYBRID"]


def ci_95(series):
    mean = series.mean()
    sem = stats.sem(series)
    h = sem * stats.t.ppf(0.975, len(series) - 1)
    return mean, h


# 1. Main 30-Replication Experiment (c = 2 pressing lines)
all_runs = []
for policy in POLICIES:
    for s in SEEDS:
        summary, _ = run_simulation(seed=s, policy=policy, n_press_lines=2, rate_multiplier=1.0)
        all_runs.append(summary)

df_runs = pd.DataFrame(all_runs)
df_runs.to_csv("results/replications_30_runs.csv", index=False)

# Summary table with 95% CI & Paired t-test vs FIFO
fifo_waits = df_runs[df_runs["policy"] == "FIFO"]["avg_wait_min"].values
fifo_mean = fifo_waits.mean()

summary_rows = []
for policy in POLICIES:
    sub = df_runs[df_runs["policy"] == policy]
    w_mean, w_ci = ci_95(sub["avg_wait_min"])
    u_mean, u_ci = ci_95(sub["press_util_pct"])
    r_mean, r_ci = ci_95(sub["pct_over_60m"])
    reduction_pct = ((fifo_mean - w_mean) / fifo_mean) * 100.0
    if policy == "FIFO":
        p_val = np.nan
    else:
        _, p_val = stats.ttest_rel(fifo_waits, sub["avg_wait_min"].values)
    summary_rows.append({
        "Policy": policy,
        "Avg_Wait_Min": round(w_mean, 2),
        "Wait_CI95": round(w_ci, 2),
        "Wait_Reduction_Pct": round(reduction_pct, 2),
        "Press_Util_Pct": round(u_mean, 2),
        "Util_CI95": round(u_ci, 2),
        "Risk_Over_60m_Pct": round(r_mean, 2),
        "Paired_t_pvalue": p_val,
    })

df_summary = pd.DataFrame(summary_rows)
df_summary.to_csv("results/summary_comparison.csv", index=False)
print("\n=== 30-Replication Summary (CRN, 95% CI) ===")
print(df_summary.to_string(index=False))

# 2. Sensitivity Analysis (+/- 15% Demand & 3 Pressing Lines)
sens_configs = [
    ("FIFO (-15% Demand)", "FIFO", 2, 0.85),
    ("FIFO (Base)", "FIFO", 2, 1.00),
    ("FIFO (+15% Demand)", "FIFO", 2, 1.15),
    ("HYBRID (-15% Demand)", "HYBRID", 2, 0.85),
    ("HYBRID (Base)", "HYBRID", 2, 1.00),
    ("HYBRID (+15% Demand)", "HYBRID", 2, 1.15),
    ("FIFO (3 Lines Hardware)", "FIFO", 3, 1.00),
]
sens_rows = []
for label, pol, lines, mult in sens_configs:
    waits, utils = [], []
    for s in SEEDS:
        summ, _ = run_simulation(seed=s, policy=pol, n_press_lines=lines, rate_multiplier=mult)
        waits.append(summ["avg_wait_min"])
        utils.append(summ["press_util_pct"])
    w_m, w_h = ci_95(pd.Series(waits))
    u_m, _ = ci_95(pd.Series(utils))
    sens_rows.append({
        "Scenario": label,
        "Avg_Wait_Min": round(w_m, 2),
        "Wait_CI95": round(w_h, 2),
        "Press_Util_Pct": round(u_m, 2),
    })

df_sens = pd.DataFrame(sens_rows)
df_sens.to_csv("results/sensitivity_analysis.csv", index=False)
print("\n=== Sensitivity Analysis (30 Replications) ===")
print(df_sens.to_string(index=False))

# 3. Generate High-Resolution Comparison Chart for Part 3 Report
fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=300)
colors = ["#1b365d", "#2a7b88", "#d9822b", "#2e7d32"]

# Panel A: Average Waiting Time with 95% CI
axes[0].bar(df_summary["Policy"], df_summary["Avg_Wait_Min"], yerr=df_summary["Wait_CI95"],
            capsize=5, color=colors, edgecolor="black", alpha=0.9)
axes[0].axhline(fifo_mean * 0.65, color="red", linestyle="--", label="Target (-35% Wait)")
axes[0].set_title("Average Waiting Time (30 Runs, 95% CI)", fontweight="bold")
axes[0].set_ylabel("Minutes")
axes[0].legend()
axes[0].grid(axis="y", linestyle=":", alpha=0.6)

# Panel B: Pressing Line Utilization
axes[1].bar(df_summary["Policy"], df_summary["Press_Util_Pct"], yerr=df_summary["Util_CI95"],
            capsize=5, color=colors, edgecolor="black", alpha=0.9)
axes[1].axhline(85.0, color="green", linestyle="--", label="Target Utilization (>=85%)")
axes[1].set_title("Pressing Line Utilization (30 Runs, 95% CI)", fontweight="bold")
axes[1].set_ylabel("Utilization (%)")
axes[1].set_ylim(0, 105)
axes[1].legend()
axes[1].grid(axis="y", linestyle=":", alpha=0.6)

plt.tight_layout()
plt.savefig("results/scenario_comparison_30runs.png", dpi=300)
print("\nSaved charts and CSVs in results/ folder successfully!")