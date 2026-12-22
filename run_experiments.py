import os
import json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from olive_mill_simpy import run_simulation

os.makedirs("results", exist_ok=True)
SEEDS = list(range(300, 330))  # 30 independent replications (Strict CRN)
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
            seed=s,
            policy=policy,
            max_lines=4,
            malaxers_per_line=7,
            rate_multiplier=1.0,
            dynamic_scaling=True,
            enable_breakdowns=True,
        )
        all_runs.append(summary)

        res_df["policy"] = policy
        res_df["seed"] = s
        training_dfs.append(res_df)

        if policy in ("FIFO", "HYBRID"):
            stage_waits.append({
                "Policy": policy,
                "1. Weigh": res_df["wait_weigh"].mean(),
                "2. Wash": res_df["wait_wash"].mean(),
                "3. Malax": res_df["wait_malax"].mean(),
                "4. Decanter": res_df["wait_decanter"].mean(),
                "5. Separator": res_df["wait_sep"].mean(),
                "6. Filling": res_df["wait_fill"].mean(),
            })

# Verify Strict CRN (identical farmer counts per seed across all 5 policies)
df_runs = pd.DataFrame(all_runs)
crn_check = df_runs.groupby("seed")["n_farmers"].nunique().eq(1).all()
print(f"Strict CRN Verification (identical farmer count per seed across all policies): {crn_check}")

df_train = pd.concat(training_dfs, ignore_index=True)
df_train.to_csv("results/mill_training_dataset.csv", index=False)
print(f"Saved ML training dataset: results/mill_training_dataset.csv ({len(df_train):,} rows)")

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
        "Avg_Active_Lines": round(act_mean, 2),
        "Effective_Util_Pct": round(u_mean, 2),
        "Paired_t_pvalue": p_val,
    })

df_summary = pd.DataFrame(summary_rows)
df_summary.to_csv("results/summary_comparison.csv", index=False)
print("\n=== 30-Replication Summary (v3.0: Strict CRN, Time-Weighted Lines, Weight Scaling) ===")
print(df_summary.to_string(index=False))

# Sensitivity Analysis
sens_configs = [
    ("FIFO (-15% Demand)", "FIFO", 0.85, True),
    ("FIFO (Base + Breakdowns)", "FIFO", 1.00, True),
    ("FIFO (+15% Demand)", "FIFO", 1.15, True),
    ("HYBRID (-15% Demand)", "HYBRID", 0.85, True),
    ("HYBRID (Base + Breakdowns)", "HYBRID", 1.00, True),
    ("HYBRID (+15% Demand)", "HYBRID", 1.15, True),
    ("HYBRID (No Breakdowns)", "HYBRID", 1.00, False),
]
sens_rows = []
for label, pol, mult, brk in sens_configs:
    waits, ots, risks, utils, acts = [], [], [], [], []
    for s in SEEDS:
        summ, _ = run_simulation(seed=s, policy=pol, rate_multiplier=mult, enable_breakdowns=brk)
        waits.append(summ["avg_wait_min"])
        ots.append(summ["overtime_hours"])
        risks.append(summ["real_acidity_risk_pct"])
        utils.append(summ["effective_util_pct"])
        acts.append(summ["avg_active_lines"])
    w_m, w_h = ci_95(pd.Series(waits))
    sens_rows.append({
        "Scenario": label,
        "Avg_Wait_Min": round(w_m, 2),
        "Wait_CI95": round(w_h, 2),
        "Overtime_Hrs": round(np.mean(ots), 2),
        "Acidity_Risk_Pct": round(np.mean(risks), 2),
        "Avg_Active_Lines": round(np.mean(acts), 2),
        "Effective_Util_Pct": round(np.mean(utils), 2),
    })

df_sens = pd.DataFrame(sens_rows)
df_sens.to_csv("results/sensitivity_analysis.csv", index=False)
print("\n=== Sensitivity Analysis (30 Replications) ===")
print(df_sens.to_string(index=False))

# Export metadata JSON so index.html KPI cards always match latest run automatically
fifo_row = df_summary[df_summary["Policy"] == "FIFO"].iloc[0]
best_row = df_summary.sort_values("Avg_Wait_Min").iloc[0]
hyb_brk = df_sens[df_sens["Scenario"] == "HYBRID (Base + Breakdowns)"].iloc[0]
hyb_nobrk = df_sens[df_sens["Scenario"] == "HYBRID (No Breakdowns)"].iloc[0]

run_meta = {
    "version": "v3.0",
    "crn_verified": bool(crn_check),
    "total_rows": int(len(df_train)),
    "best_policy": str(best_row["Policy"]),
    "fifo_wait_min": float(fifo_row["Avg_Wait_Min"]),
    "best_wait_min": float(best_row["Avg_Wait_Min"]),
    "wait_reduction_pct": float(best_row["Wait_Reduction_Pct"]),
    "best_p_value": float(best_row["Paired_t_pvalue"]),
    "fifo_overtime_hrs": float(fifo_row["Overtime_Hrs"]),
    "best_overtime_hrs": float(best_row["Overtime_Hrs"]),
    "overtime_saved_hrs": round(float(fifo_row["Overtime_Hrs"] - best_row["Overtime_Hrs"]), 2),
    "breakdown_wait_delta_min": round(float(hyb_brk["Avg_Wait_Min"] - hyb_nobrk["Avg_Wait_Min"]), 2),
    "breakdown_ot_delta_hrs": round(float(hyb_brk["Overtime_Hrs"] - hyb_nobrk["Overtime_Hrs"]), 2),
}
with open("results/run_metadata.json", "w", encoding="utf-8") as f:
    json.dump(run_meta, f, ensure_ascii=False, indent=2)

# High-Resolution Chart
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5), dpi=300)
colors = ["#1b365d", "#2a7b88", "#d9822b", "#2e7d32", "#7b1fa2"]

axes[0].bar(
    df_summary["Policy"], df_summary["Avg_Wait_Min"], yerr=df_summary["Wait_CI95"],
    capsize=5, color=colors, edgecolor="black", alpha=0.9
)
axes[0].set_title("Average Waiting Time (Strict CRN, 5 Policies, 30 Runs)", fontweight="bold")
axes[0].set_ylabel("Minutes")
axes[0].tick_params(axis="x", rotation=15)
axes[0].grid(axis="y", linestyle=":", alpha=0.6)

df_stages = pd.DataFrame(stage_waits).groupby("Policy").mean().T
df_stages.plot(kind="bar", ax=axes[1], color=["#1b365d", "#2e7d32"], edgecolor="black", alpha=0.9)
axes[1].set_title("6-Stage Bottleneck Breakdown (FIFO vs HYBRID)", fontweight="bold")
axes[1].set_ylabel("Average Wait (Minutes)")
axes[1].tick_params(axis="x", rotation=20)
axes[1].grid(axis="y", linestyle=":", alpha=0.6)

plt.tight_layout()
plt.savefig("results/scenario_comparison_30runs.png", dpi=300)
print("\nSaved v3.0 charts, CSVs, and run_metadata.json in results/ folder!")
