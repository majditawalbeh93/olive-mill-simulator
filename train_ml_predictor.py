import os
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
print(f"Loaded dataset: {len(df):,} rows | Engine: {'XGBoost' if USE_XGB else 'HistGradientBoosting'}")

feature_cols = [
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
    "policy",
]
X = pd.get_dummies(df[feature_cols], columns=["container", "policy"], drop_first=False)
y_wait = df["total_wait"]
y_risk = df["high_acidity_risk"].astype(int)

# Out-of-sample split by simulation day (Seeds 300-323 Train, Seeds 324-329 Test)
train_mask = df["seed"] < 324
X_train, X_test = X[train_mask], X[~train_mask]
y_wait_tr, y_wait_te = y_wait[train_mask], y_wait[~train_mask]
y_risk_tr, y_risk_te = y_risk[train_mask], y_risk[~train_mask]

if USE_XGB:
    reg = XGBRegressor(n_estimators=350, max_depth=6, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=-1)
    clf = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.06, random_state=42, n_jobs=-1, eval_metric="logloss")
else:
    reg = HistGradientBoostingRegressor(max_iter=350, max_depth=6, learning_rate=0.05, random_state=42)
    clf = HistGradientBoostingClassifier(max_iter=200, max_depth=5, learning_rate=0.06, random_state=42)

reg.fit(X_train, y_wait_tr)
pred_wait = np.clip(reg.predict(X_test), 0, None)
mae = mean_absolute_error(y_wait_te, pred_wait)
r2 = r2_score(y_wait_te, pred_wait)

clf.fit(X_train, y_risk_tr)
pred_risk_prob = clf.predict_proba(X_test)[:, 1]
pred_risk = (pred_risk_prob >= 0.5).astype(int)
acc = accuracy_score(y_risk_te, pred_risk)
f1 = f1_score(y_risk_te, pred_risk)
auc = roc_auc_score(y_risk_te, pred_risk_prob)

print("\n=== Surrogate ML Model Evaluation (Unseen Test Days: Seeds 324-329) ===")
print(f"[Wait Time Regression]   MAE: {mae:.2f} min | R2 Score: {r2:.4f}")
print(f"[Acidity Risk Classifier] Accuracy: {acc*100:.2f}% | F1: {f1:.4f} | ROC-AUC: {auc:.4f}")

with open("results/surrogate_ml_models.pkl", "wb") as f:
    pickle.dump({"reg": reg, "clf": clf, "columns": list(X.columns)}, f)
print("Saved trained models to results/surrogate_ml_models.pkl")

fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=300)
axes[0].scatter(y_wait_te[:1200], pred_wait[:1200], alpha=0.35, s=14, color="#2e5232")
max_v = max(y_wait_te.max(), pred_wait.max())
axes[0].plot([0, max_v], [0, max_v], "r--", lw=1.5, label="Perfect Prediction")
axes[0].set_title(f"Actual vs. Predicted Wait Time (R² = {r2:.3f}, MAE = {mae:.1f}m)", fontweight="bold")
axes[0].set_xlabel("Actual SimPy Wait (min)")
axes[0].set_ylabel("ML Predicted Wait (min)")
axes[0].legend()
axes[0].grid(linestyle=":", alpha=0.6)

if USE_XGB:
    imp = pd.Series(reg.feature_importances_, index=X.columns).sort_values(ascending=True).tail(10)
    imp.plot(kind="barh", ax=axes[1], color="#c89d3c", edgecolor="black")
    axes[1].set_title("Top 10 Features Driving Waiting Time (XGBoost)", fontweight="bold")
    axes[1].set_xlabel("Feature Importance")
else:
    axes[1].hist(y_wait_te - pred_wait, bins=30, color="#c89d3c", edgecolor="black")
    axes[1].set_title("Prediction Error Distribution (Minutes)", fontweight="bold")
    axes[1].set_xlabel("Error (Actual - Predicted)")

plt.tight_layout()
plt.savefig("results/ml_surrogate_evaluation.png", dpi=300)
print("Saved evaluation chart to results/ml_surrogate_evaluation.png")