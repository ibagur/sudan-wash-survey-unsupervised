# WASH Vulnerability Clustering & Classification — Methodology Overview

*Tawila IDP Camp, Sudan · February 2026*

---

## 1. Context

In humanitarian WASH programming, efficient resource allocation requires identifying which households face the most acute needs. Household-level survey data is rich but high-dimensional — hundreds of variables covering water access, sanitation conditions, hygiene practices, and demographic vulnerability — making manual segmentation impractical and subjective.

This analysis was conducted on a **369-household WASH survey** from Tawila IDP camp (February 2026), administered across four camp sections (Camps A–D) by four humanitarian organisations (IRC, SCI, TGH, SI). The survey covered 234 variables across five WASH domains: water supply, water quality, sanitation, solid waste management, and hygiene.

The analytical objective was twofold:

1. **Discover** distinct groups of households with similar WASH conditions through unsupervised learning — without assuming in advance how many groups exist or what defines them.
2. **Enable rapid classification** of new or future households into those groups using a supervised model trained on the discovered labels.

---

## 2. Unsupervised Pipeline — PCA + K-Means

### 2.1 The Core Challenge

Raw survey data cannot be fed directly into a clustering algorithm. With ~234 variables, many of which are correlated (e.g., several water access problem flags that co-occur), the algorithm would struggle to find meaningful structure. The solution is a two-stage dimensionality reduction → clustering tandem.

### 2.2 Feature Engineering and Preparation

- **60 raw WASH features** were selected from the 234-variable survey, spanning demographics, water supply, sanitation, solid waste, and hygiene.
- Categorical variables were encoded numerically: binary yes/no → 0/1, ordinal scales → ordered integers, primary water source → a single JMP improved/unimproved flag, top WASH concern → one-hot columns.
- Missing values were handled by domain: conditional binary flags (i.e., sub-questions only asked if a household reported a problem) were filled with 0; continuous variables were filled with the column median.
- **5 composite indicators** were engineered to capture higher-level vulnerability signals:
  - Litres per person per day (Sphere minimum: 15 L/p/d)
  - Children ratio (proportion under 18)
  - Vulnerability score (0–4): sum of binary flags for children under 5, pregnant/lactating women, child in malnutrition treatment, members with disabilities
  - Water coping count: number of negative coping strategies
  - Sanitation environment risk: open defecation + visible faeces + damaged/full latrine
- All features were **z-score standardised** so that no single variable dominates due to scale differences.
- Final feature matrix: approximately **67–69 features** per household.

### 2.3 Dimensionality Reduction — PCA

**Principal Component Analysis (PCA)** projects the 67–69 standardised features into a lower-dimensional space of uncorrelated components that capture the maximum variance in the data.

Key points:
- Up to 20 principal components were retained.
- PCA removes correlated noise across WASH indicators (e.g., multiple correlated water problem flags collapse into a single latent "water access" dimension).
- This addresses the **curse of dimensionality**: in high-dimensional spaces, distances between points become uninformative, which degrades clustering quality. Reducing to 20 components while retaining most variance gives K-Means a cleaner signal.
- Sensitivity analysis confirmed that PCA-based clustering achieved **91% agreement** with FAMD (Factor Analysis of Mixed Data), validating that the PCA simplification did not distort the underlying structure.

### 2.4 Clustering — K-Means

**K-Means** was applied to the PCA-transformed data. The number of clusters K was selected empirically:
- Elbow method and silhouette scores were computed for K = 2 through 8.
- **K=2 was selected** as the primary solution (silhouette = 0.595 — a strong, well-separated result).
- **K=3 was retained** as a refinement that further distinguishes sanitation-only failure from multi-sector collapse.
- Hierarchical clustering (Ward linkage) was run in parallel as a validation check: **86.2% agreement** with K-Means confirmed the result is not an artefact of the algorithm.

### 2.5 Cluster Profiles — K=2 (Primary Result)

| Cluster | Households | Key characteristics |
|---|---|---|
| **High Vulnerability** | ~196 (53%) | 79% report water access problems; median 10.5 L/p/d (below Sphere minimum); elevated sanitation risk; concentrated in Camps B & C |
| **Moderate Needs** | ~173 (47%) | Better water access; above-Sphere L/p/d; lower sanitation risk; concentrated in Camps A & D |

Geographic association was strong: Chi-square = 113.2, p = 2.3×10⁻²⁴ — the clusters are not randomly distributed across the camp but reflect real spatial differences in infrastructure and service delivery.

### 2.6 Cluster Profiles — K=3 (Refinement)

| Cluster | Households | Key characteristics |
|---|---|---|
| **Low Need** | 159 (43%) | 16% water problems; 21.3 L/p/d; concentrated in Camp D |
| **Sanitation Crisis** | 65 (18%) | 94% sanitation problems; 88% open defecation; water access relatively better |
| **Multi-Sector Crisis** | 145 (39%) | 80% water problems; 10.7 L/p/d; 61% sanitation problems; 3% soap availability |

The K=3 solution reveals that Camps B and C face structurally different crises: Camp B households cluster into the Sanitation Crisis group (latrine infrastructure failure), while Camp C households cluster into Multi-Sector Crisis (simultaneous water scarcity and sanitation collapse). This distinction has direct implications for intervention design.

---

## 3. Supervised Classifier — TabPFN

### 3.1 Purpose

Once the unsupervised pipeline has produced cluster labels, a natural operational need emerges: **how do you classify a new household rapidly, without re-running the full clustering pipeline?** The answer is to train a supervised classifier on the labelled data produced by the pipeline, treating the discovered cluster assignments as the ground truth.

### 3.2 What is TabPFN?

**TabPFN** (Tabular Prior-Fitted Networks) is a transformer-based model pre-trained on millions of synthetic tabular datasets. It performs **in-context learning**: rather than training via gradient descent on the target dataset, it conditions on the training data at inference time and produces predictions in a single forward pass. This makes it exceptionally well-suited to small tabular datasets where traditional models would overfit or require extensive tuning.

Key properties:
- No hyperparameter optimisation required — it works well out of the box on small datasets (up to ~10,000 rows and ~500 features).
- Produces calibrated probability estimates alongside class predictions.
- Natively handles mixed feature types (numeric and categorical).

### 3.3 Setup

- **Input:** the 369-household CSV exported by the unsupervised pipeline, including the cluster label column.
- **Features:** all 234 survey columns after dropping identifiers and columns with >95% missing values — approximately 210 features used by the model.
- **Target:** K=2 cluster label (`cluster_0` / `cluster_1`).
- **Split:** stratified 80/20 train/test (295 training, 74 test households).

No feature engineering or preprocessing beyond dropping sparse columns and encoding remaining categoricals was performed — TabPFN handles the rest internally.

### 3.4 Performance

| Metric | Value |
|---|---|
| Accuracy | **94.6%** |
| Macro F1 | **0.95** |
| ROC-AUC (weighted OvR) | **0.988** |
| Matthews Correlation Coefficient | **0.893** |

Per-class breakdown:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| cluster_0 (High Vulnerability) | 0.93 | 0.97 | 0.95 |
| cluster_1 (Moderate Needs) | 0.97 | 0.91 | 0.94 |

Only 4 misclassifications in 74 test households: 1 false positive (cluster_0 predicted as cluster_1) and 3 false negatives (cluster_1 predicted as cluster_0). The near-perfect ROC-AUC (0.988) confirms that the model's predicted probabilities are well-calibrated and the two groups are highly separable.

### 3.5 Feature Importance — SHAP

SHAP (SHapley Additive exPlanations) values were computed via the `tabpfn-extensions` NaN-masker wrapper to explain which survey variables most drove the classifier's predictions. The top features by mean |SHAP|:

| Rank | Feature | Interpretation |
|---|---|---|
| 1 | Latrine damaged/non-functional/full (last 30 days) | Core sanitation access indicator |
| 2 | Chlorine level in stored water | Water quality and treatment proxy |
| 3 | Household has pregnant or lactating women | Demographic vulnerability flag |
| 4 | Recent new arrivals (last 2 weeks) | Displacement and settlement stability |
| 5 | Camp name | Geographic/infrastructure context |
| 6 | Biggest WASH-related concern | Household self-reported priority |
| 7 | Water access problems (type) | Core water access indicator |
| 8 | Total household size | Scale of need |

The SHAP results are consistent with the cluster profiles: sanitation access (latrine damage) and water quality (chlorine) are the two strongest discriminators, followed by demographic and geographic variables. This validates that the classifier is learning the same latent structure that the unsupervised pipeline discovered — not spurious correlations.

### 3.6 Operational Use

The trained classifier allows field teams to:
- Score new household records immediately without re-running the full PCA + K-Means pipeline.
- Use predicted probabilities (not just hard labels) to flag borderline cases for manual review.
- Identify which survey questions carry the most predictive weight — informing future survey design by highlighting which indicators are most discriminating for vulnerability targeting.

---

## 4. Pipeline Summary

```
Raw survey data (369 households × 234 variables)
        │
        ▼
   Feature selection, encoding, imputation, engineering
        │  (~67–69 features)
        ▼
   Z-score standardisation
        │
        ▼
   PCA (20 components)          ← reduces noise, removes collinearity
        │
        ▼
   K-Means (K=2 primary)        ← discovers vulnerability groups
        │
        ├── Cluster profiles + significance tests
        ├── Hierarchical clustering validation (86.2% agreement)
        └── K=3 refinement
        │
        ▼
   Cluster labels exported to CSV
        │
        ▼
   TabPFN classifier (in-context learning, no gradient training)
        │
        ├── 94.6% accuracy on held-out test set
        ├── ROC-AUC 0.988
        └── SHAP feature importance → interpretability
```

---

*Document prepared March 2026.*
