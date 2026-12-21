import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from olive_mill_simpy import run_simulation

os.makedirs("results", exist_ok=True)
SEEDS = list(range(300, 330))  # 30 independent replications (CRN)
POLICIES = ["FIFO", "SPT", "APPOINTMENTS", "HYBRID", "SMART_QUALITY"]


def ci_95(series):
    mean = series.mean()
    sem = stats.sem(series)
    h = sem * stats.t.ppf(0.975, len(series) - 1)
    return mean, h


all_runs = []
stage_waits = []
training_dfs = []

for policy in POLICIES:
    for s in SEEDS:
        summary, res_df = run_simulation(
            seed=s, policy=policy, max_lines=4, malaxers_per_line=7,
            rate_multiplier=1.0, dynamic_scaling=True, enable_breakdowns=True
        )
        all_runs.append(summary)

        res_df["policy"] = policy
        res_df["seed"] = s
        training_dfs.append(res_df)

        if policy in ("FIFO", "SMART_QUALITY"):
            stage_waits.append({
                "Policy": policy,
                "1. Weigh": res_df["wait_weigh"].mean(),
                "2. Wash": res_df["wait_wash"].mean(),
                "3. Malax": res_df["wait_malax"].mean(),
                "4. Decanter": res_df["wait_decanter"].mean(),
                "5. Separator": res_df["wait_sep"].mean(),
                "6. Filling": res_df["wait_fill"].mean(),
            })

# Save full ML training dataset (~25,000 rows)
df_train = pd.concat(training_dfs, ignore_index=True)
df_train.to_csv("results/mill_training_dataset.csv", index=False)
print(f"Saved ML training dataset: results/mill_training_dataset.csv ({len(df_train):,} rows)")

df_runs = pd.DataFrame(all_runs)
df_runs.to_csv("results/replications_30_runs.csv", index=False)

fifo_waits = df_runs[df_runs["policy"] == "FIFO"]["avg_wait_min"].values
fifo_mean = fifo_waits.mean()

summary_rows = []
for policy in POLICIES:
    sub = df_runs[df_runs["policy"] == policy]
    w_mean, w_ci = ci_95(sub["avg_wait_min"])
    ot_mean, _ = ci_95(sub["overtime_hours"])
    u_mean, _ = ci_95(sub["effective_util_pct"])
    r_mean, _ = ci_95(sub["real_acidity_risk_pct"])
    p_mean, _ = ci_95(sub["net_profit_jod"])
    ot_cost, _ = ci_95(sub["overtime_cost_jod"])
    act_mean = sub["avg_active_lines"].mean()
    reduction_pct = ((fifo_mean - w_mean) / fifo_mean) * 100.0
    p_val = np.nan if policy == "FIFO" else stats.ttest_rel(fifo_waits, sub["avg_wait_min"].values)[1]

    summary_rows.append({
        "Policy": policy,
        "Avg_Wait_Min": round(w_mean, 2),
        "Wait_CI95": round(w_ci, 2),
        "Wait_Reduction_Pct": round(reduction_pct, 2),
        "Overtime_Hrs": round(ot_mean, 2),
        "Acidity_Risk_Pct": round(r_mean, 2),
        "Overtime_Cost_JOD": round(ot_cost, 1),
        "Net_Profit_JOD": round(p_mean, 1),
        "Avg_Active_Lines": round(act_mean, 2),
        "Paired_t_pvalue": p_val,
    })

df_summary = pd.DataFrame(summary_rows)
df_summary.to_csv("results/summary_comparison.csv", index=False)
print("\n=== 30-Replication Summary (v2.0: 5 Policies, Breakdowns, Perishability & JOD Financials) ===")
print(df_summary.to_string(index=False))

# Sensitivity Analysis
sens_configs = [
    ("FIFO (-15% Demand)", "FIFO", 0.85, True),
    ("FIFO (Base + Breakdowns)", "FIFO", 1.00, True),
    ("FIFO (+15% Demand)", "FIFO", 1.15, True),
    ("SMART_QUALITY (-15% Demand)", "SMART_QUALITY", 0.85, True),
    ("SMART_QUALITY (Base + Breakdowns)", "SMART_QUALITY", 1.00, True),
    ("SMART_QUALITY (+15% Demand)", "SMART_QUALITY", 1.15, True),
    ("SMART_QUALITY (No Breakdowns)", "SMART_QUALITY", 1.00, False),
]
sens_rows = []
for label, pol, mult, brk in sens_configs:
    waits, ots, profits, risks = [], [], [], []
    for s in SEEDS:
        summ, _ = run_simulation(seed=s, policy=pol, rate_multiplier=mult, enable_breakdowns=brk)
        waits.append(summ["avg_wait_min"])
        ots.append(summ["overtime_hours"])
        profits.append(summ["net_profit_jod"])
        risks.append(summ["real_acidity_risk_pct"])
    w_m, w_h = ci_95(pd.Series(waits))
    sens_rows.append({
        "Scenario": label,
        "Avg_Wait_Min": round(w_m, 2),
        "Wait_CI95": round(w_h, 2),
        "Overtime_Hrs": round(np.mean(ots), 2),
        "Acidity_Risk_Pct": round(np.mean(risks), 2),
        "Net_Profit_JOD": round(np.mean(profits), 1),
    })

df_sens = pd.DataFrame(sens_rows)
df_sens.to_csv("results/sensitivity_analysis.csv", index=False)
print("\n=== Sensitivity Analysis (30 Replications) ===")
print(df_sens.to_string(index=False))

# High-Resolution Chart
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5), dpi=300)
colors = ["#1b365d", "#2a7b88", "#d9822b", "#2e7d32", "#7b1fa2"]

axes[0].bar(df_summary["Policy"], df_summary["Avg_Wait_Min"], yerr=df_summary["Wait_CI95"],
            capsize=5, color=colors, edgecolor="black", alpha=0.9)
axes[0].set_title("Average Waiting Time (5 Policies, Breakdowns, 30 Runs)", fontweight="bold")
axes[0].set_ylabel("Minutes")
axes[0].tick_params(axis="x", rotation=15)
axes[0].grid(axis="y", linestyle=":", alpha=0.6)

df_stages = pd.DataFrame(stage_waits).groupby("Policy").mean().T
df_stages.plot(kind="bar", ax=axes[1], color=["#1b365d", "#7b1fa2"], edgecolor="black", alpha=0.9)
axes[1].set_title("6-Stage Bottleneck Breakdown (FIFO vs SMART_QUALITY)", fontweight="bold")
axes[1].set_ylabel("Average Wait (Minutes)")
axes[1].tick_params(axis="x", rotation=20)
axes[1].grid(axis="y", linestyle=":", alpha=0.6)

plt.tight_layout()
plt.savefig("results/scenario_comparison_30runs.png", dpi=300)
print("\nSaved v2.0 charts and CSVs in results/ folder!")