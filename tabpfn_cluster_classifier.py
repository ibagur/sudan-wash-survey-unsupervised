#!/usr/bin/env python3
"""
================================================================================
WASH Survey — TabPFN Cluster Classifier
================================================================================

PURPOSE
-------
Trains a TabPFNClassifier (V2.5) to predict household vulnerability cluster
membership from survey indicators. The cluster labels were produced by the
unsupervised PCA+K-Means pipeline in tawila_wash_clustering_pipeline.py.

This script enables rapid classification of new households without re-running
the full unsupervised pipeline.

PIPELINE OVERVIEW
-----------------
  0. CONFIGURATION        — Constants and paths
  1. DATA LOADING         — Read clustered household CSV, print distribution
  2. FEATURE PREPARATION  — Drop identifiers/sparse columns, encode categoricals
  3. TRAIN/TEST SPLIT     — Stratified 80/20 split
  4. DEVICE DETECTION     — Apple MPS → CPU fallback
  5. MODEL INITIALISATION — TabPFNClassifier (auto model selection)
  6. FIT & PREDICT        — Zero-shot in-context learning
  7. EVALUATION METRICS   — Accuracy, F1, ROC-AUC, MCC, confusion matrix
  8. SHAP IMPORTANCE      — tabpfn-extensions NaN-masker SHAP, top-N ranking

DEPENDENCIES
------------
  pip install pandas numpy scikit-learn matplotlib seaborn tabpfn torch
  pip install "tabpfn-extensions[interpretability]"

INPUT
-----
  data/households_with_cluster.csv
    369 rows × 235 columns (234 survey features + cluster label)

OUTPUTS
-------
  output/tabpfn_classification_report.txt      — all classification metrics
  output/tabpfn_confusion_matrix.png           — confusion matrix heatmap
  output/tabpfn_shap_importance.png            — horizontal bar chart, top-20 features by mean |SHAP|

USAGE
-----
  python tabpfn_cluster_classifier.py

================================================================================
"""

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  STAGE 0 — CONFIGURATION                                                   ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

import os

# --- File paths ---
INPUT_FILE  = os.path.join(os.path.dirname(__file__), "data", "households_with_cluster.csv")
OUTPUT_DIR  = os.path.join(os.path.dirname(__file__), "output")

# --- Column roles ---
TARGET_COL       = "cluster"
ID_COLS          = ["index"]          # row identifiers — not features

# --- Preprocessing ---
SPARSE_THRESHOLD = 0.95               # drop columns with >95% missing values

# --- Experiment settings ---
TEST_SIZE    = 0.2
RANDOM_STATE = 42

# --- SHAP interpretability ---
SHAP_N_SAMPLES = 30   # test samples used for SHAP (caps compute time)


os.makedirs(OUTPUT_DIR, exist_ok=True)

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  IMPORTS                                                                   ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import OrdinalEncoder, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
    matthews_corrcoef,
    confusion_matrix,
)

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  STAGE 1 — DATA LOADING                                                    ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

print("=" * 72)
print("STAGE 1 — Data Loading")
print("=" * 72)

df = pd.read_csv(INPUT_FILE)

print(f"Loaded:  {df.shape[0]} rows × {df.shape[1]} columns")
print(f"Target:  {TARGET_COL!r}")
print(f"\nCluster distribution:")
print(df[TARGET_COL].value_counts().to_string())

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  STAGE 2 — FEATURE PREPARATION                                             ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

print("\n" + "=" * 72)
print("STAGE 2 — Feature Preparation")
print("=" * 72)

# --- Drop non-feature columns ---
drop_cols = [TARGET_COL] + [c for c in ID_COLS if c in df.columns]

# Drop free-text survey write-in columns (conditional follow-up fields)
free_text_prefixes = ("comment", "if_other", "if_others")
drop_cols += [c for c in df.columns if c.lower().startswith(free_text_prefixes)]

# Drop sparse columns (>SPARSE_THRESHOLD NaN) — conditional follow-up fields
sparse_cols = [
    c for c in df.columns
    if c not in drop_cols and df[c].isna().mean() > SPARSE_THRESHOLD
]
print(f"Dropping {len(sparse_cols)} sparse columns (>{SPARSE_THRESHOLD:.0%} missing):")
if sparse_cols:
    for c in sparse_cols[:10]:
        print(f"  {c}  ({df[c].isna().mean():.1%} missing)")
    if len(sparse_cols) > 10:
        print(f"  … and {len(sparse_cols) - 10} more")
drop_cols += sparse_cols
drop_cols = list(dict.fromkeys(drop_cols))   # deduplicate, preserve order

X = df.drop(columns=drop_cols)
print(f"\nFeature matrix: {X.shape[0]} rows × {X.shape[1]} columns")

# --- Encode object columns to ordinal integers ---
# TabPFN V2.5 (OSS) expects a numeric array via the sklearn API.
# OrdinalEncoder converts strings to integers; NaN is passed through natively.
obj_cols = X.select_dtypes(include="object").columns.tolist()
if obj_cols:
    enc = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        encoded_missing_value=np.nan,   # preserve NaN for TabPFN
    )
    X[obj_cols] = enc.fit_transform(X[obj_cols])
    print(f"Encoded {len(obj_cols)} object columns with OrdinalEncoder")

X = X.astype(float)   # ensure uniform dtype (int + float → float, NaN-safe)
print(f"Feature dtypes after encoding: {X.dtypes.value_counts().to_dict()}")

# --- Encode target ---
le = LabelEncoder()
y  = le.fit_transform(df[TARGET_COL])
print(f"\nTarget classes: {list(le.classes_)}  →  {list(range(len(le.classes_)))}")

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  STAGE 3 — TRAIN / TEST SPLIT                                              ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

print("\n" + "=" * 72)
print("STAGE 3 — Train / Test Split")
print("=" * 72)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

print(f"Train: {X_train.shape[0]} samples  |  Test: {X_test.shape[0]} samples")
print(f"Train class distribution: {dict(zip(*np.unique(y_train, return_counts=True)))}")
print(f"Test  class distribution: {dict(zip(*np.unique(y_test,  return_counts=True)))}")

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  STAGE 4 — DEVICE DETECTION                                                ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

print("\n" + "=" * 72)
print("STAGE 4 — Device Detection")
print("=" * 72)

import torch

if torch.backends.mps.is_available():
    device = "mps"
    print("Using Apple MPS (Metal Performance Shaders)")
elif torch.cuda.is_available():
    device = "cuda"
    print(f"Using CUDA GPU: {torch.cuda.get_device_name(0)}")
else:
    device = "cpu"
    print("MPS / CUDA not available — falling back to CPU")

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  STAGE 5 — MODEL INITIALISATION                                            ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

print("\n" + "=" * 72)
print("STAGE 5 — Model Initialisation (TabPFN)")
print("=" * 72)

from tabpfn import TabPFNClassifier

clf = TabPFNClassifier(device=device)
print(f"TabPFNClassifier (v{__import__('tabpfn').__version__}) initialised on device={device!r}")

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  STAGE 6 — FIT AND PREDICT                                                 ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

print("\n" + "=" * 72)
print("STAGE 6 — Fit and Predict")
print("=" * 72)

print("Fitting model (zero-shot in-context learning) …")
clf.fit(X_train, y_train)
print("Done.")

y_pred       = clf.predict(X_test)
y_pred_proba = clf.predict_proba(X_test)   # shape: (n_samples, n_classes)
print(f"Predictions complete. y_pred shape: {y_pred.shape}")

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  STAGE 7 — EVALUATION METRICS                                              ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

print("\n" + "=" * 72)
print("STAGE 7 — Evaluation Metrics")
print("=" * 72)

n_classes    = len(le.classes_)
multiclass   = "ovr" if n_classes > 2 else "raise"
roc_avg      = "weighted"

acc  = accuracy_score(y_test, y_pred)
mcc  = matthews_corrcoef(y_test, y_pred)
clsf = classification_report(y_test, y_pred, target_names=le.classes_)

if n_classes == 2:
    auc = roc_auc_score(y_test, y_pred_proba[:, 1])
else:
    auc = roc_auc_score(y_test, y_pred_proba, multi_class=multiclass, average=roc_avg)

cm = confusion_matrix(y_test, y_pred)
cm_df = pd.DataFrame(cm, index=le.classes_, columns=le.classes_)

report_lines = [
    "=" * 72,
    "TabPFN Cluster Classifier — Evaluation Report",
    "=" * 72,
    f"Dataset :  {INPUT_FILE}",
    f"Device  :  {device}",
    f"Train N :  {X_train.shape[0]}   Test N: {X_test.shape[0]}",
    f"Features:  {X_train.shape[1]}",
    "",
    f"Accuracy                    : {acc:.4f}",
    f"ROC-AUC (weighted OvR)      : {auc:.4f}",
    f"Matthews Correlation Coeff  : {mcc:.4f}",
    "",
    "Classification Report:",
    "-" * 50,
    clsf,
    "Confusion Matrix (rows=actual, cols=predicted):",
    "-" * 50,
    cm_df.to_string(),
    "",
]

report_text = "\n".join(report_lines)
print(report_text)

report_path = os.path.join(OUTPUT_DIR, "tabpfn_classification_report.txt")
with open(report_path, "w") as f:
    f.write(report_text)
print(f"\nReport saved → {report_path}")

# --- Confusion matrix heatmap ---
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(
    cm_df,
    annot=True,
    fmt="d",
    cmap="Blues",
    linewidths=0.5,
    ax=ax,
)
ax.set_title("TabPFN — Confusion Matrix", fontsize=13, pad=12)
ax.set_ylabel("Actual cluster", fontsize=11)
ax.set_xlabel("Predicted cluster", fontsize=11)
plt.tight_layout()

cm_plot_path = os.path.join(OUTPUT_DIR, "tabpfn_confusion_matrix.png")
fig.savefig(cm_plot_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Confusion matrix plot saved → {cm_plot_path}")

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  STAGE 8 — SHAP FEATURE IMPORTANCE                                         ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

print("\n" + "=" * 72)
print("STAGE 8 — SHAP Feature Importance (tabpfn-extensions)")
print("=" * 72)

shap_plot_path  = None   # set on success; checked in DONE block
beeswarm_path   = None

try:
    from tabpfn_extensions import interpretability

    shap_sample = X_test.iloc[:SHAP_N_SAMPLES]   # DataFrame → keeps column names
    print(f"Computing SHAP values on {len(shap_sample)} test samples …")

    shap_values = interpretability.shap.get_shap_values(
        estimator=clf,
        test_x=shap_sample,
    )
    # get_shap_values() may return a SHAP Explanation object or a plain ndarray
    if hasattr(shap_values, "values"):
        shap_values = shap_values.values   # extract underlying numpy array
    # shape is (n_samples, n_features) or (n_samples, n_features, n_classes)
    # For binary classification, class-0 SHAP = -class-1 SHAP, so mean(axis=2)
    # cancels to zero — take the positive class slice instead.
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, -1]   # last class (positive class for binary)

    feature_names  = X.columns.tolist()
    mean_abs_shap  = np.abs(shap_values).mean(axis=0)
    shap_series    = (
        pd.Series(mean_abs_shap, index=feature_names)
        .sort_values(ascending=False)
    )
    top10 = shap_series.head(10)

    print("\nTop-10 features by mean |SHAP|:")
    print("-" * 55)
    for feat, val in top10.items():
        print(f"  {feat:<50s}  {val:.4f}")

    # --- Bar chart (top-20, ascending so highest is at top of chart) ---
    top20 = shap_series.head(20).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(top20.index, top20.values, color="steelblue")
    ax.set_xlabel("Mean |SHAP value|", fontsize=11)
    ax.set_title("SHAP Feature Importance — Top 20 Features", fontsize=13)
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()

    shap_plot_path = os.path.join(OUTPUT_DIR, "tabpfn_shap_importance.png")
    fig.savefig(shap_plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"SHAP importance plot saved → {shap_plot_path}")

    # --- Beeswarm plot (per-sample SHAP, coloured by feature value) ---
    top_n        = min(20, len(shap_series))
    top_features = shap_series.head(top_n).index.tolist()   # descending importance

    feat_idx  = [feature_names.index(f) for f in top_features]
    shap_top  = shap_values[:, feat_idx]                            # (n_samples, top_n)
    feat_vals = shap_sample[top_features].values.astype(float)     # (n_samples, top_n)

    # Normalise each feature column to [0, 1] for colour mapping
    feat_norm = np.zeros_like(feat_vals)
    for j in range(feat_vals.shape[1]):
        col = feat_vals[:, j]
        lo, hi = np.nanmin(col), np.nanmax(col)
        feat_norm[:, j] = (col - lo) / (hi - lo) if hi > lo else 0.5

    rng   = np.random.default_rng(42)
    cmap  = plt.cm.coolwarm
    fig2, ax2 = plt.subplots(figsize=(10, max(6, top_n * 0.45)))

    # Plot from bottom (least important) to top (most important)
    for j, feat in enumerate(reversed(top_features)):
        rank   = top_features.index(feat)   # column index in shap_top / feat_norm
        x_vals = shap_top[:, rank]
        c_vals = feat_norm[:, rank]
        y_jit  = rng.uniform(-0.28, 0.28, size=len(x_vals))
        ax2.scatter(x_vals, j + y_jit, c=c_vals, cmap=cmap,
                    vmin=0, vmax=1, s=20, alpha=0.85, linewidths=0)

    ax2.set_yticks(range(top_n))
    ax2.set_yticklabels(list(reversed(top_features)), fontsize=9)
    ax2.axvline(0, color="grey", linewidth=0.8, linestyle="--")
    ax2.set_xlabel("SHAP value (impact on model output)", fontsize=11)
    ax2.set_title(
        "Feature importances for each feature for each test example\n"
        "(a dot is one feature for one example)",
        fontsize=11,
    )

    sm   = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = fig2.colorbar(sm, ax=ax2, pad=0.02)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Low", "High"])
    cbar.set_label("Feature value", fontsize=10)
    plt.tight_layout()

    beeswarm_path = os.path.join(OUTPUT_DIR, "tabpfn_shap_beeswarm.png")
    fig2.savefig(beeswarm_path, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print(f"SHAP beeswarm plot saved  → {beeswarm_path}")

    # --- Append to report ---
    shap_lines = (
        ["",
         "=" * 72,
         f"SHAP Feature Importance — Top 10 (computed on {len(shap_sample)} test samples)",
         "=" * 72]
        + [f"  {f:<50s}  {v:.4f}" for f, v in top10.items()]
    )
    with open(report_path, "a") as f:
        f.write("\n" + "\n".join(shap_lines))
    print(f"SHAP results appended → {report_path}")

except ImportError:
    print("tabpfn-extensions not installed — skipping SHAP.")
    print('  Install with: pip install "tabpfn-extensions[interpretability]"')

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  DONE                                                                      ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

print("\n" + "=" * 72)
print("Pipeline complete.")
print(f"  Report        : {report_path}")
print(f"  Confusion mat : {cm_plot_path}")
if shap_plot_path:
    print(f"  SHAP chart    : {shap_plot_path}")
if beeswarm_path:
    print(f"  SHAP beeswarm : {beeswarm_path}")
print("=" * 72)
