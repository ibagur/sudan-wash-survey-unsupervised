# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

End-to-end unsupervised clustering analysis of household-level WASH (Water, Sanitation, and Hygiene) survey data from Tawila IDP camp, Sudan (February 2026). The goal is to identify distinct household groups with similar WASH conditions for area-based humanitarian targeting.

## Running the Pipeline

```bash
# Install dependencies
pip install pandas numpy scikit-learn scipy matplotlib seaborn prince openpyxl

# Run the full pipeline
python tawila_wash_clustering_pipeline.py
```

Python 3.11 is required. There is no test suite.

## Input / Output

**Input:** `data/20260210_wash_survey_hh_container_level_PROCESSED.xlsx`
- Sheet `household`: 369 rows × 233 columns (one row per household)
- Sheet `container`: 836 rows × 29 columns (one row per container observed)
- `total_hh_lpd` is computed from the container sheet and merged into household data via `parent_index`

**Outputs written to `output/`:**
- `clustered_households_k2.csv` / `clustered_households_k3.csv` — household cluster assignments
- `cluster_profiles_k2.csv` / `cluster_profiles_k3.csv` — per-cluster mean indicator values
- `mca_sensitivity_results.csv` — PCA vs MCA vs FAMD agreement metrics
- 8 PNG plots (PCA scatter, elbow/silhouette, radar, heatmap, boxplots, sensitivity comparison)

## Pipeline Architecture

`tawila_wash_clustering_pipeline.py` is a single-file sequential script with 10 clearly delimited stages (marked with box-drawing comment headers):

| Stage | What it does |
|-------|-------------|
| 1 | Load household + container sheets; merge `total_hh_lpd` |
| 2 | Select 60 WASH features across 5 domains (demographics, water, sanitation, solid waste, hygiene) |
| 3 | Encode categoricals: binary → 0/1, ordinals → integers, primary water source → JMP improved/unimproved flag, WASH concern → one-hot |
| 4 | Impute missing values: conditional binary flags → 0, continuous → median |
| 5 | Engineer composite features: L/p/d, children ratio, vulnerability score (0–4), water coping count, sanitation environment risk |
| 6 | Standardise (z-score); run PCA (up to 20 components) |
| 7 | Evaluate K=2..8 via elbow + silhouette; select optimal K |
| 8 | K-Means (K=2 primary, K=3 refinement) + hierarchical clustering for validation |
| 9 | Profile clusters: per-cluster means, Kruskal-Wallis significance tests, geographic distribution (Chi-square) |
| 10 | Sensitivity analysis: compare PCA vs MCA (via `prince`) vs FAMD dimensionality reduction |

Key configuration constants at the top of the file: `INPUT_FILE`, `OUTPUT_DIR`, `K_RANGE`, `KMEANS_N_INIT`, `KMEANS_MAX_ITER`, `RANDOM_STATE`, `PCA_N_COMPONENTS`, `SIGNIFICANCE_ALPHA`.

## Key Design Decisions

- **PCA before K-Means** — 70 features → lower-dimensional space to avoid the curse of dimensionality
- **K=2 is the primary result; K=3 is a refinement** — both are run and saved
- `matplotlib.use('Agg')` is set explicitly — the script is intended for non-interactive/server execution
- `RANDOM_STATE = 42` and `KMEANS_N_INIT = 50` ensure reproducibility and stable convergence
- The `prince` library provides MCA and FAMD for sensitivity analysis (not available in scikit-learn)

## Documentation

`docs/tawila_clustering_methodology.md` — detailed methodology explanation (intended for non-technical humanitarian audience), covering feature selection rationale, encoding choices, PCA intuition, and cluster interpretation guidance.

`cluster_analysis/` — contains a static HTML dashboard and a PNG visualisation for the K=3 solution.
