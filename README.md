# Tawila WASH Survey — Clustering & Classification Analysis

End-to-end analysis of household-level WASH (Water, Sanitation, and Hygiene) survey data from Tawila IDP camp, Sudan (February 2026). The project combines an **unsupervised clustering pipeline** to identify distinct household vulnerability groups with a **supervised TabPFN classifier** that can rapidly assign new households to those groups.

---

## Overview

- **369 households** surveyed across four camp sections (Camps A–D)
- **234 survey variables** covering five WASH domains
- **K=2 primary result** (silhouette 0.595), **K=3 refinement** (silhouette 0.554)
- **86.2% agreement** between K-Means and hierarchical clustering (validation)
- **Strong geographic signal**: Chi-square p = 2.3×10⁻²⁴ — clusters align with camp sections
- **TabPFN classifier** trained on cluster labels achieves high predictive performance with SHAP-based feature importance

---

## Scripts

| Script | Role |
|---|---|
| `tawila_wash_clustering_pipeline.py` | Stage 1–10 unsupervised pipeline: feature engineering → PCA → K-Means → profiling |
| `tabpfn_cluster_classifier.py` | Follow-up supervised classifier: predicts cluster membership for new households |

---

## Quick Start

### Requirements

Python 3.11+

```bash
# Unsupervised pipeline
pip install pandas numpy scikit-learn scipy matplotlib seaborn prince openpyxl

# TabPFN classifier (additional)
pip install tabpfn torch "tabpfn-extensions[interpretability]"
```

### Run

```bash
# Step 1 — run the clustering pipeline (generates cluster assignments)
python tawila_wash_clustering_pipeline.py

# Step 2 — train and evaluate the cluster classifier
python tabpfn_cluster_classifier.py
```

The clustering pipeline reads from `data/20260210_wash_survey_hh_container_level_PROCESSED.xlsx` and writes all outputs to `output/`. The classifier reads `data/households_with_cluster.csv` (produced by the pipeline) and appends its outputs to `output/`.

---

## Input Data

| Sheet | Rows | Columns | Description |
|---|---|---|---|
| `household` | 369 | 233 | One row per surveyed household |
| `container` | 836 | 29 | One row per observed water container |

`total_hh_lpd` (total litres per day) is computed from the container sheet and merged into household data via `parent_index`.

---

## Outputs

### Unsupervised pipeline (`output/`)

| File | Description |
|---|---|
| `clustered_households_k2.csv` | Household-level cluster assignments (K=2) |
| `clustered_households_k3.csv` | Household-level cluster assignments (K=3) |
| `cluster_profiles_k2.csv` | Per-cluster mean indicator values (K=2) |
| `cluster_profiles_k3.csv` | Per-cluster mean indicator values (K=3) |
| `mca_sensitivity_results.csv` | PCA vs MCA vs FAMD agreement metrics |
| `*.png` (8 files) | PCA scatter, elbow/silhouette, radar, heatmap, boxplots, K=3 variants, sensitivity comparison |

### TabPFN classifier (`output/`)

| File | Description |
|---|---|
| `tabpfn_classification_report.txt` | Accuracy, F1, ROC-AUC, MCC, confusion matrix |
| `tabpfn_confusion_matrix.png` | Confusion matrix heatmap |
| `tabpfn_shap_importance.png` | Horizontal bar chart — top-20 features by mean \|SHAP\| |
| `tabpfn_shap_beeswarm.png` | SHAP beeswarm plot — feature direction and magnitude per sample |

---

## Pipeline Architecture

### Unsupervised pipeline — `tawila_wash_clustering_pipeline.py`

Single sequential script with 10 clearly delimited stages:

| Stage | Description |
|---|---|
| 1 — Data loading | Read household + container sheets; merge `total_hh_lpd` |
| 2 — Feature selection | Select 60 WASH features across 5 domains |
| 3 — Encoding | Binary → 0/1, ordinals → integers, water source → JMP flag, WASH concern → one-hot |
| 4 — Imputation | Conditional binary flags → 0, continuous → median |
| 5 — Feature engineering | L/p/d, children ratio, vulnerability score (0–4), water coping count, sanitation environment risk |
| 6 — Dimensionality reduction | PCA (primary, 20 components); MCA and FAMD for sensitivity |
| 7 — K selection | Elbow method + silhouette scores for K=2..8; K=2 selected |
| 8 — Clustering | K-Means (K=2 primary, K=3 refinement) + hierarchical clustering (Ward linkage) for validation |
| 9 — Profiling | Per-cluster means, Kruskal-Wallis significance tests, Chi-square geographic association |
| 10 — Sensitivity analysis | Compare PCA vs MCA vs FAMD cluster agreement |

### TabPFN classifier — `tabpfn_cluster_classifier.py`

Single sequential script with 8 stages:

| Stage | Description |
|---|---|
| 0 — Configuration | Constants and output paths |
| 1 — Data loading | Read clustered household CSV; print class distribution |
| 2 — Feature preparation | Drop identifiers and sparse columns (>95% missing); encode categoricals |
| 3 — Train/test split | Stratified 80/20 split |
| 4 — Device detection | Apple MPS → CPU fallback for compatibility |
| 5 — Model initialisation | TabPFNClassifier V2 (in-context learning, no gradient training) |
| 6 — Fit & predict | Zero-shot prediction on held-out test set |
| 7 — Evaluation | Accuracy, macro F1, ROC-AUC, MCC, per-class report, confusion matrix |
| 8 — SHAP importance | NaN-masker SHAP via `tabpfn-extensions`; bar chart and beeswarm plot of top-20 features |

---

## Key Results

### K=2 (Primary)

| Cluster | Households | Profile |
|---|---|---|
| 0 — High Vulnerability | ~196 (53%) | 79% water access problems; 10.5 L/p/d; high sanitation risk |
| 1 — Moderate Needs | ~173 (47%) | Better water access; above-Sphere L/p/d; lower sanitation risk |

Geographic concentration (Chi-square = 113.2, p = 2.3×10⁻²⁴):
- Camps B & C: 84–86% in high-vulnerability cluster
- Camps A & D: 63–77% in moderate-needs cluster

### K=3 (Refinement)

| Cluster | Households | Profile |
|---|---|---|
| 0 — Low Need | 159 (43.1%) | 16% water problems; 21.3 L/p/d; concentrated in Camp D |
| 1 — Sanitation Crisis | 65 (17.6%) | 94% sanitation problems; 88% open defecation; moderate water access |
| 2 — Multi-Sector Crisis | 145 (39.3%) | 80% water problems; 10.7 L/p/d; 61% sanitation problems; 3% soap availability |

---

## Configuration

### Unsupervised pipeline

Key constants at the top of `tawila_wash_clustering_pipeline.py`:

| Constant | Default | Description |
|---|---|---|
| `INPUT_FILE` | `data/...PROCESSED.xlsx` | Path to input workbook |
| `OUTPUT_DIR` | `output/` | Directory for all outputs |
| `K_RANGE` | `range(2, 9)` | Cluster counts to evaluate |
| `KMEANS_N_INIT` | `50` | Random restarts per K-Means run |
| `KMEANS_MAX_ITER` | `1000` | Max iterations per restart |
| `RANDOM_STATE` | `42` | Seed for reproducibility |
| `PCA_N_COMPONENTS` | `20` | Max PCA components to retain |
| `SIGNIFICANCE_ALPHA` | `0.01` | p-value threshold for Kruskal-Wallis tests |

### TabPFN classifier

Key constants at the top of `tabpfn_cluster_classifier.py`:

| Constant | Default | Description |
|---|---|---|
| `INPUT_FILE` | `data/households_with_cluster.csv` | Clustered household CSV from the pipeline |
| `OUTPUT_DIR` | `output/` | Directory for classifier outputs |
| `TARGET_COL` | `cluster` | Column containing cluster labels |
| `SPARSE_THRESHOLD` | `0.95` | Drop columns with >95% missing values |
| `TEST_SIZE` | `0.2` | Fraction held out for evaluation |
| `RANDOM_STATE` | `42` | Seed for reproducibility |
| `SHAP_N_SAMPLES` | `30` | Test samples used for SHAP computation |

---

## Documentation

- `docs/tawila_clustering_methodology.md` — Detailed methodology for a non-technical humanitarian audience: feature selection rationale, encoding decisions, PCA intuition, cluster interpretation, limitations.
- `cluster_analysis/` — Static HTML dashboard and PNG visualisation for the K=3 solution.

---

## Design Decisions

- **PCA before K-Means** — 67–69 features → 20 principal components to mitigate the curse of dimensionality and remove correlated noise before clustering.
- **`matplotlib.use('Agg')`** — Set explicitly; both scripts are designed for non-interactive/server execution.
- **`KMEANS_N_INIT = 50`** — High restart count for stable convergence; avoids poor local minima.
- **K=2 primary, K=3 refinement** — Both solutions are computed and saved. K=2 provides the clearest separation; K=3 distinguishes sanitation-specific failure (Camp B) from multi-sector collapse (Camp C).
- **Sensitivity analysis** — PCA vs FAMD agreement of 91% confirms the PCA-based result is robust despite the mixed categorical/continuous feature space.
- **TabPFN for classification** — Chosen for its strong out-of-the-box performance on small tabular datasets without hyperparameter tuning; operates as zero-shot in-context learning.
- **SHAP via `tabpfn-extensions`** — The NaN-masker wrapper handles TabPFN's internal data handling; raw SHAP values are aggregated per class and plotted as bar chart and beeswarm.

---

*Analysis performed February 2026. Data: Tawila IDP camp WASH household survey.*
