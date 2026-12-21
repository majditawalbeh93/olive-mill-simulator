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


# 1. Main 30-Replication Experiment (4 Lines x 7 Malaxers, Dynamic Scaling, Overtime Allowed)
all_runs = []
stage_waits = []

for policy in POLICIES:
    for s in SEEDS:
        summary, res_df = run_simulation(
            seed=s, policy=policy, max_lines=4, malaxers_per_line=7,
            rate_multiplier=1.0, dynamic_scaling=True
        )
        summary["overtime_hours"] = max(0.0, (res_df["finish_time"].max() - 720.0) / 60.0)
        all_runs.append(summary)

        if policy in ("FIFO", "HYBRID"):
            stage_waits.append({
                "Policy": policy,
                "1. Weigh": res_df["wait_weigh"].mean(),
                "2. Wash": res_df["wait_wash"].mean(),
                "3. Malax (7/line)": res_df["wait_malax"].mean(),
                "4. Decanter": res_df["wait_decanter"].mean(),
                "5. Separator": res_df["wait_sep"].mean(),
                "6. Filling": res_df["wait_fill"].mean(),
            })

df_runs = pd.DataFrame(all_runs)
df_runs.to_csv("results/replications_30_runs.csv", index=False)

fifo_waits = df_runs[df_runs["policy"] == "FIFO"]["avg_wait_min"].values
fifo_mean = fifo_waits.mean()

summary_rows = []
for policy in POLICIES:
    sub = df_runs[df_runs["policy"] == policy]
    w_mean, w_ci = ci_95(sub["avg_wait_min"])
    ot_mean, ot_ci = ci_95(sub["overtime_hours"])
    u_mean, _ = ci_95(sub["effective_util_pct"])
    r_mean, _ = ci_95(sub["pct_over_60m"])
    act_mean = sub["avg_active_lines"].mean()
    reduction_pct = ((fifo_mean - w_mean) / fifo_mean) * 100.0
    p_val = np.nan if policy == "FIFO" else stats.ttest_rel(fifo_waits, sub["avg_wait_min"].values)[1]

    summary_rows.append({
        "Policy": policy,
        "Avg_Wait_Min": round(w_mean, 2),
        "Wait_CI95": round(w_ci, 2),
        "Wait_Reduction_Pct": round(reduction_pct, 2),
        "Overtime_Hrs": round(ot_mean, 2),
        "Avg_Active_Lines": round(act_mean, 2),
        "Eff_Util_Pct": round(u_mean, 2),
        "Risk_Over_60m_Pct": round(r_mean, 2),
        "Paired_t_pvalue": p_val,
    })

df_summary = pd.DataFrame(summary_rows)
df_summary.to_csv("results/summary_comparison.csv", index=False)
print("\n=== 30-Replication Summary (6-Stage, 4 Lines x 7 Malaxers, CRN) ===")
print(df_summary.to_string(index=False))

# 2. Sensitivity Analysis (Static 4 Lines vs Dynamic Scaling & +/-15% Demand)
sens_configs = [
    ("FIFO (-15% Demand, Dynamic)", "FIFO", 4, 0.85, True),
    ("FIFO (Base, Dynamic)", "FIFO", 4, 1.00, True),
    ("FIFO (+15% Demand, Dynamic)", "FIFO", 4, 1.15, True),
    ("HYBRID (-15% Demand, Dynamic)", "HYBRID", 4, 0.85, True),
    ("HYBRID (Base, Dynamic)", "HYBRID", 4, 1.00, True),
    ("HYBRID (+15% Demand, Dynamic)", "HYBRID", 4, 1.15, True),
    ("HYBRID (Base, Always 4 Lines)", "HYBRID", 4, 1.00, False),
]
sens_rows = []
for label, pol, lines, mult, dyn in sens_configs:
    waits, ots, acts = [], [], []
    for s in SEEDS:
        summ, rdf = run_simulation(seed=s, policy=pol, max_lines=lines, rate_multiplier=mult, dynamic_scaling=dyn)
        waits.append(summ["avg_wait_min"])
        ots.append(max(0.0, (rdf["finish_time"].max() - 720.0) / 60.0))
        acts.append(summ["avg_active_lines"])
    w_m, w_h = ci_95(pd.Series(waits))
    sens_rows.append({
        "Scenario": label,
        "Avg_Wait_Min": round(w_m, 2),
        "Wait_CI95": round(w_h, 2),
        "Overtime_Hrs": round(np.mean(ots), 2),
        "Avg_Active_Lines": round(np.mean(acts), 2),
    })

df_sens = pd.DataFrame(sens_rows)
df_sens.to_csv("results/sensitivity_analysis.csv", index=False)
print("\n=== Sensitivity Analysis (30 Replications) ===")
print(df_sens.to_string(index=False))

# 3. High-Resolution Comparison Chart
fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=300)
colors = ["#1b365d", "#2a7b88", "#d9822b", "#2e7d32"]

axes[0].bar(df_summary["Policy"], df_summary["Avg_Wait_Min"], yerr=df_summary["Wait_CI95"],
            capsize=5, color=colors, edgecolor="black", alpha=0.9)
axes[0].set_title("Average Waiting Time (6-Stage, 30 Runs, 95% CI)", fontweight="bold")
axes[0].set_ylabel("Minutes")
axes[0].grid(axis="y", linestyle=":", alpha=0.6)

# Stage-by-stage bottleneck comparison (FIFO vs HYBRID)
df_stages = pd.DataFrame(stage_waits).groupby("Policy").mean().T
df_stages.plot(kind="bar", ax=axes[1], color=["#1b365d", "#2e7d32"], edgecolor="black", alpha=0.9)
axes[1].set_title("Waiting Time Breakdown Across the 6 Mill Stages", fontweight="bold")
axes[1].set_ylabel("Average Wait (Minutes)")
axes[1].tick_params(axis="x", rotation=25)
axes[1].grid(axis="y", linestyle=":", alpha=0.6)

plt.tight_layout()
plt.savefig("results/scenario_comparison_30runs.png", dpi=300)
print("\nSaved updated 6-stage charts and CSVs in results/ folder!")