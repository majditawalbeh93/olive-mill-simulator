import os
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, roc_auc_score, f1_score

try:
    from xgboost import XGBRegressor, XGBClassifier
    USE_XGB = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
    USE_XGB = False

os.makedirs("results", exist_ok=True)
df = pd.read_csv("results/mill_training_dataset.csv")
engine_name = "XGBoost" if USE_XGB else "HistGradientBoosting"
print(f"Loaded dataset: {len(df):,} rows | Engine: {engine_name}")

base_features = [
    "arrival_time",
    "weight_kg",
    "malaxers_needed",
    "harvest_age_hrs",
    "queue_at_arrival",
    "pending_kg_at_arrival",
    "busy_malaxers_at_arrival",
    "decanter_queue_at_arrival",
    "down_lines_at_arrival",
    "active_lines_at_arrival",
    "container",
]

# ================= 1. OVERALL MODEL (ALL 5 POLICIES COMBINED) =================
X_all = pd.get_dummies(
    df[base_features + ["policy"]],
    columns=["container", "policy"],
    drop_first=False,
    dtype=float,
)
y_wait = df["total_wait"].astype(float)
y_risk = df["high_acidity_risk"].astype(int)

train_mask = df["seed"] < 324
X_tr, X_te = X_all[train_mask], X_all[~train_mask]
y_w_tr, y_w_te = y_wait[train_mask], y_wait[~train_mask]
y_r_tr, y_r_te = y_risk[train_mask], y_risk[~train_mask]

if USE_XGB:
    reg_all = XGBRegressor(
        n_estimators=350, max_depth=6, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=-1
    )
    clf_all = XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.06,
        random_state=42, n_jobs=-1, eval_metric="logloss"
    )
else:
    reg_all = HistGradientBoostingRegressor(max_iter=350, max_depth=6, learning_rate=0.05, random_state=42)
    clf_all = HistGradientBoostingClassifier(max_iter=200, max_depth=5, learning_rate=0.06, random_state=42)

reg_all.fit(X_tr, y_w_tr)
pred_w_all = np.clip(reg_all.predict(X_te), 0, None)
mae_all = mean_absolute_error(y_w_te, pred_w_all)
r2_all = r2_score(y_w_te, pred_w_all)

clf_all.fit(X_tr, y_r_tr)
pred_r_prob = clf_all.predict_proba(X_te)[:, 1]
pred_r = (pred_r_prob >= 0.5).astype(int)
acc_all = accuracy_score(y_r_te, pred_r)
f1_all = f1_score(y_r_te, pred_r)
auc_all = roc_auc_score(y_r_te, pred_r_prob)

print("\n=== 1. Overall Surrogate ML Evaluation (Unseen Test Days: Seeds 324-329) ===")
print(f"[Wait Time Regression]    MAE: {mae_all:.2f} min | R2 Score: {r2_all:.4f}")
print(f"[Acidity Risk Classifier] Accuracy: {acc_all*100:.2f}% | F1: {f1_all:.4f} | ROC-AUC: {auc_all:.4f}")

# ================= 2. PER-POLICY EVALUATION (STRICT CRN CHECK) =================
policy_rows = []
for pol in ["FIFO", "SPT", "APPOINTMENTS", "HYBRID", "SMART_QUALITY"]:
    sub = df[df["policy"] == pol].copy()
    Xp = pd.get_dummies(sub[base_features], columns=["container"], drop_first=False, dtype=float)
    yw = sub["total_wait"].astype(float)
    yr = sub["high_acidity_risk"].astype(int)

    tr_m = sub["seed"] < 324
    if USE_XGB:
        reg_p = XGBRegressor(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=-1
        )
        clf_p = XGBClassifier(
            n_estimators=180, max_depth=4, learning_rate=0.06,
            random_state=42, n_jobs=-1, eval_metric="logloss"
        )
    else:
        reg_p = HistGradientBoostingRegressor(max_iter=300, max_depth=5, learning_rate=0.05, random_state=42)
        clf_p = HistGradientBoostingClassifier(max_iter=180, max_depth=4, learning_rate=0.06, random_state=42)

    reg_p.fit(Xp[tr_m], yw[tr_m])
    pw = np.clip(reg_p.predict(Xp[~tr_m]), 0, None)

    clf_p.fit(Xp[tr_m], yr[tr_m])
    pr_prob = clf_p.predict_proba(Xp[~tr_m])[:, 1]
    pr = (pr_prob >= 0.5).astype(int)

    policy_rows.append({
        "Policy": pol,
        "Test_Rows": int((~tr_m).sum()),
        "Wait_MAE_Min": round(mean_absolute_error(yw[~tr_m], pw), 2),
        "Wait_R2": round(r2_score(yw[~tr_m], pw), 4),
        "Acidity_Acc_Pct": round(accuracy_score(yr[~tr_m], pr) * 100.0, 2),
        "Acidity_AUC": round(roc_auc_score(yr[~tr_m], pr_prob), 4),
    })

df_pol = pd.DataFrame(policy_rows)
df_pol.to_csv("results/ml_policy_comparison.csv", index=False)
print("\n=== 2. Per-Policy Predictability Comparison (Strict CRN Test Rows) ===")
print(df_pol.to_string(index=False))

metrics_dict = {
    "version": "v3.0",
    "engine": engine_name,
    "train_rows": int(train_mask.sum()),
    "test_rows": int((~train_mask).sum()),
    "overall_wait_mae_min": round(float(mae_all), 2),
    "overall_wait_r2": round(float(r2_all), 4),
    "overall_acidity_acc_pct": round(float(acc_all * 100.0), 2),
    "overall_acidity_f1": round(float(f1_all), 4),
    "overall_acidity_auc": round(float(auc_all), 4),
}

# Save overall models & metadata bundle for closed-loop Streamlit integration
with open("results/surrogate_ml_models.pkl", "wb") as f:
    pickle.dump({
        "version": "v3.0",
        "engine": engine_name,
        "reg": reg_all,
        "clf": clf_all,
        "columns": list(X_all.columns),
        "metrics": metrics_dict,
    }, f)

with open("results/ml_metadata.json", "w", encoding="utf-8") as f:
    json.dump(metrics_dict, f, ensure_ascii=False, indent=2)

print("\nSaved trained models to results/surrogate_ml_models.pkl")
print("Saved ML metadata to results/ml_metadata.json")
print("Saved per-policy table to results/ml_policy_comparison.csv")

# ================= 3. EVALUATION CHART =================
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5), dpi=300)

colors = ["#1b365d", "#2a7b88", "#d9822b", "#2e7d32", "#7b1fa2"]
axes[0].bar(df_pol["Policy"], df_pol["Wait_R2"], color=colors, edgecolor="black", alpha=0.9)
axes[0].set_title("Wait-Time Predictability (R²) by Scheduling Policy (v3.0 CRN)", fontweight="bold")
axes[0].set_ylabel("Out-of-Sample R² Score")
axes[0].tick_params(axis="x", rotation=15)
axes[0].grid(axis="y", linestyle=":", alpha=0.6)
for i, v in enumerate(df_pol["Wait_R2"]):
    y_pos = max(v, 0) + 0.015
    axes[0].text(i, y_pos, f"{v:.3f}\n({df_pol['Wait_MAE_Min'].iloc[i]:.0f}m)", ha="center", fontsize=8.5, fontweight="bold")

if USE_XGB:
    imp = pd.Series(reg_all.feature_importances_, index=X_all.columns).sort_values(ascending=True).tail(10)
    imp.plot(kind="barh", ax=axes[1], color="#c89d3c", edgecolor="black")
    axes[1].set_title("Top 10 Features Driving Waiting Time (XGBoost)", fontweight="bold")
    axes[1].set_xlabel("Feature Importance")
else:
    axes[1].hist(y_w_te - pred_w_all, bins=30, color="#c89d3c", edgecolor="black")
    axes[1].set_title("Prediction Error Distribution (Minutes)", fontweight="bold")
    axes[1].set_xlabel("Error (Actual - Predicted)")

plt.tight_layout()
plt.savefig("results/ml_surrogate_evaluation.png", dpi=300)
print("Saved evaluation chart to results/ml_surrogate_evaluation.png")
