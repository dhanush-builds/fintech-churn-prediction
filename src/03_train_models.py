# Step 3: Train, compare and evaluate the models.
#
# Data is split in 3 parts:
#   train (64%)      -> to fit the models
#   validation (16%) -> to compare models and choose the threshold
#   test (20%)       -> used only ONCE at the end for the final result

import os
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score,
                             confusion_matrix, ConfusionMatrixDisplay,
                             roc_curve, precision_recall_curve)

from features import add_features, CAT_COLS, NUM_COLS

os.makedirs("outputs/model", exist_ok=True)
os.makedirs("models", exist_ok=True)

# ---- 1. load data and make features ----
df = pd.read_csv("data/cleaned_data.csv")
df = add_features(df)

X = df[CAT_COLS + NUM_COLS]
y = df["churn_90d"]
print("Class balance:\n", y.value_counts(normalize=True).round(3))

# ---- 2. train / validation / test split (stratified) ----
# first 80:20 split
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42)
# then take 20% of the training part as validation
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.20, stratify=y_train_full,
    random_state=42)
print("Train:", X_train.shape, "Validation:", X_val.shape, "Test:", X_test.shape)

# ---- 3. preprocessing: One-Hot for text, StandardScaler for numbers ----
preprocess = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ("num", StandardScaler(), NUM_COLS),
])

# ---- 4. the three models ----
# class_weight="balanced" because only 5% of customers churn
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=10, min_samples_leaf=20,
        class_weight="balanced", n_jobs=-1, random_state=42),
    "Extra Trees": ExtraTreesClassifier(
        n_estimators=200, max_depth=10, min_samples_leaf=20,
        class_weight="balanced", n_jobs=-1, random_state=42),
}


def get_scores(y_true, prob, threshold=0.5):
    pred = (prob >= threshold).astype(int)
    return {
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred),
        "F1": f1_score(y_true, pred),
        "ROC-AUC": roc_auc_score(y_true, prob),
        "PR-AUC": average_precision_score(y_true, prob),
    }


# ---- 5. fit every model and score it on the validation set ----
pipelines = {}
val_results = {}
for name, model in models.items():
    pipe = Pipeline([("prep", preprocess), ("model", model)])
    pipe.fit(X_train, y_train)
    pipelines[name] = pipe
    prob = pipe.predict_proba(X_val)[:, 1]
    val_results[name] = get_scores(y_val, prob, 0.5)

val_table = pd.DataFrame(val_results).T.round(4)
print("\nValidation results (threshold 0.5):")
print(val_table)
val_table.to_csv("outputs/model/validation_results.csv")

# ---- 6. choose the best model ----
# PR-AUC is best here because churn is the rare class
best_name = val_table["PR-AUC"].idxmax()
best_pipe = pipelines[best_name]
print("\nBest model (highest PR-AUC):", best_name)

# ---- 7. threshold tuning on validation data ----
# Business idea: missing a churner is worse than sending an offer to a
# customer who would have stayed, but we also do not want to spam everybody.
# So we look for the threshold with the best F2 score (recall counts
# 2x more than precision) while keeping precision above 10%.
val_prob = best_pipe.predict_proba(X_val)[:, 1]
rows = []
for t in np.arange(0.10, 0.91, 0.05):
    pred = (val_prob >= t).astype(int)
    p = precision_score(y_val, pred, zero_division=0)
    r = recall_score(y_val, pred)
    f1 = f1_score(y_val, pred)
    f2 = (5 * p * r) / (4 * p + r) if (4 * p + r) > 0 else 0
    rows.append({"threshold": round(t, 2), "precision": p, "recall": r,
                 "f1": f1, "f2": f2, "customers_flagged": int(pred.sum())})
th_table = pd.DataFrame(rows)
print("\nThreshold table (validation data):")
print(th_table.round(3).to_string(index=False))
th_table.to_csv("outputs/model/threshold_table.csv", index=False)

ok = th_table[th_table["precision"] >= 0.10]
best_threshold = float(ok.loc[ok["f2"].idxmax(), "threshold"])
print("\nChosen threshold:", best_threshold)

# ---- 8. final evaluation on the TEST set (used only once) ----
test_prob = best_pipe.predict_proba(X_test)[:, 1]
test_scores = get_scores(y_test, test_prob, best_threshold)
print("\nFinal TEST results for", best_name, "at threshold", best_threshold)
for k, v in test_scores.items():
    print(f"  {k}: {v:.4f}")

# all three models on test at their default 0.5 for comparison table
test_table = pd.DataFrame({
    n: get_scores(y_test, p.predict_proba(X_test)[:, 1], 0.5)
    for n, p in pipelines.items()}).T.round(4)
print("\nAll models on test set (threshold 0.5):")
print(test_table)
test_table.to_csv("outputs/model/test_results_all_models.csv")

# ---- 9. charts ----
pred = (test_prob >= best_threshold).astype(int)
cm = confusion_matrix(y_test, pred)
print("\nConfusion matrix (rows = actual, columns = predicted):\n", cm)
ConfusionMatrixDisplay(cm, display_labels=["Stayed", "Churned"]).plot(
    cmap="Blues")
plt.title(f"{best_name} (threshold {best_threshold})")
plt.savefig("outputs/model/confusion_matrix.png", bbox_inches="tight")
plt.close()

plt.figure(figsize=(6, 5))
for name, pipe in pipelines.items():
    fpr, tpr, _ = roc_curve(y_test, pipe.predict_proba(X_test)[:, 1])
    plt.plot(fpr, tpr, label=name)
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
plt.title("ROC curve (test set)")
plt.legend()
plt.savefig("outputs/model/roc_curve.png", bbox_inches="tight")
plt.close()

plt.figure(figsize=(6, 5))
for name, pipe in pipelines.items():
    p, r, _ = precision_recall_curve(y_test, pipe.predict_proba(X_test)[:, 1])
    plt.plot(r, p, label=name)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall curve (test set)")
plt.legend()
plt.savefig("outputs/model/pr_curve.png", bbox_inches="tight")
plt.close()

# ---- 10. which features matter most ----
# (works for the tree models; for logistic regression we use coefficients)
prep = best_pipe.named_steps["prep"]
model = best_pipe.named_steps["model"]
names = list(prep.get_feature_names_out())
if hasattr(model, "feature_importances_"):
    imp = pd.Series(model.feature_importances_, index=names)
else:
    imp = pd.Series(model.coef_[0], index=names).abs()
imp = imp.sort_values(ascending=False)
print("\nTop 10 important features:")
print(imp.head(10).round(4))
imp.head(15).sort_values().plot(kind="barh", figsize=(7, 6))
plt.title("Top features")
plt.savefig("outputs/model/feature_importance.png", bbox_inches="tight")
plt.close()
imp.to_csv("outputs/model/feature_importance.csv", header=["importance"])

# ---- 11. save the model and the settings for the app ----
joblib.dump(best_pipe, "models/churn_model.joblib")
settings = {"best_model": best_name, "threshold": best_threshold,
            "test_scores": {k: round(v, 4) for k, v in test_scores.items()}}
with open("models/model_info.json", "w") as f:
    json.dump(settings, f, indent=2)
print("\nSaved models/churn_model.joblib and models/model_info.json")
