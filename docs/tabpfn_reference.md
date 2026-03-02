# TabPFN Reference Guide

> Source: https://docs.priorlabs.ai — Prior Labs documentation (read March 2026)

---

## What is TabPFN?

**TabPFN** (Tabular Prior-Fitted Network) is a **tabular foundation model** from Prior Labs that delivers predictions in seconds with **no dataset-specific training required**. It uses a transformer architecture pre-trained on billions of synthetic datasets to learn the learning process itself — making predictions via **in-context learning** (ICL) rather than re-optimising its weights on each new dataset.

Key properties:
- <20M parameters — ~40× smaller than some foundation models
- Zero-shot inference: fit + predict happens in a single forward pass
- Handles missing values and categorical features natively
- Scikit-learn-compatible API
- Explainability via SHAP integration and calibrated probabilities

---

## Access Methods

| Method | Best For | GPU Required? |
|--------|----------|---------------|
| **OSS Python package** (`tabpfn`) | Research, full data control, custom extensions | Yes (CUDA) |
| **API client** (`tabpfn-client`) | Production, no hardware management | No |
| **REST API** | Direct HTTP integration | No |

---

## Installation

```bash
# OSS package (requires GPU + PyTorch)
pip install tabpfn

# API client
pip install tabpfn-client

# Extensions (anomaly detection, synthetic data)
pip install "tabpfn-extensions[unsupervised]"
```

---

## Capabilities

### 1. Classification

Supports binary and multi-class classification with calibrated probability outputs.

```python
from tabpfn import TabPFNClassifier

model = TabPFNClassifier()          # add device="cuda" if GPU available
model.fit(X_train, y_train)
y_pred       = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)   # calibrated probabilities
```

**Extended features:**
- `ManyClassClassifier` — handles hundreds of target classes
- `AutoTabPFN` — ensembles multiple models for higher accuracy
- Metric tuning — optimise for F1, balanced accuracy, etc. instead of log-loss

**Model version selection:**
```python
from tabpfn import TabPFNClassifier, ModelVersion
model = TabPFNClassifier.create_default_for_version(ModelVersion.V2_5)
```

---

### 2. Regression

Predicts full output distributions rather than point estimates, enabling uncertainty quantification.

```python
from tabpfn import TabPFNRegressor

reg = TabPFNRegressor()
reg.fit(X_train, y_train)

# Point estimates
y_mean   = reg.predict(X_test, output_type="mean")    # default
y_median = reg.predict(X_test, output_type="median")

# Prediction intervals
y_q = reg.predict(X_test, output_type="quantiles", quantiles=[0.1, 0.5, 0.9])

# Full distribution (dict with mean, median, mode, quantiles)
y_main = reg.predict(X_test, output_type="main")

# Raw logits for custom loss computation
y_full = reg.predict(X_test, output_type="full")
```

**`output_type` options:** `"mean"` | `"median"` | `"mode"` | `"quantiles"` | `"main"` | `"full"`

Custom losses (MAPE, asymmetric) can be applied to the full predictive distribution without retraining.

---

### 3. Time Series Forecasting (TabPFN-TS)

Recasts forecasting as tabular regression with automated feature engineering.

```python
# No GPU required; <20M parameter model
from tabpfn_extensions.time_series import (
    TimeSeriesDataFrame, FeatureTransformer,
    TabPFNTimeSeriesPredictor,
    RunningIndexFeature, CalendarFeature, AutoSeasonalFeature
)

# 1. Wrap data
tsdf = TimeSeriesDataFrame(df, target_col="value", time_col="date")

# 2. Feature engineering
transformer = FeatureTransformer([
    RunningIndexFeature(),
    CalendarFeature(),
    AutoSeasonalFeature(),
])
X, y = transformer.transform(tsdf)

# 3. Forecast
predictor = TabPFNTimeSeriesPredictor()
forecasts  = predictor.predict(X_test)   # point + quantile outputs
```

**Key properties:**
- Zero-shot — no task-specific training
- Handles exogenous variables, multiple series, missing values
- Produces quantile forecasts natively (uncertainty intervals)
- CPU-friendly

---

### 4. Anomaly Detection (Unsupervised)

Identifies outliers by estimating sample likelihood under the learned joint distribution.

```python
pip install "tabpfn-extensions[unsupervised]"
```

```python
import torch
from tabpfn import TabPFNClassifier, TabPFNRegressor
from tabpfn_extensions.unsupervised import TabPFNUnsupervisedModel

clf = TabPFNClassifier(n_estimators=4)
reg = TabPFNRegressor(n_estimators=4)

model = TabPFNUnsupervisedModel(tabpfn_clf=clf, tabpfn_reg=reg)
model.fit(X)

scores = model.outliers(
    torch.tensor(X, dtype=torch.float32),
    n_permutations=10,    # average over random feature orderings
)
```

**Methodology:** Uses the chain rule of probability — decomposes joint probability into conditional terms (continuous via PDF, categorical via PMF), aggregates log-probabilities across features, averages across multiple feature permutations for stability. Lower score = more anomalous.

---

### 5. Synthetic Data Generation

Generates realistic synthetic tabular data while preserving feature dependencies.

```python
from tabpfn_extensions.unsupervised import (
    TabPFNUnsupervisedModel, GenerateSyntheticDataExperiment
)

model = TabPFNUnsupervisedModel(tabpfn_clf=clf, tabpfn_reg=reg)
model.fit(X)

experiment = GenerateSyntheticDataExperiment(
    model=model,
    n_samples=500,
    temp=1.0,          # sampling diversity (higher = more variability)
    indices=list(range(X.shape[1])),
    attribute_names=feature_names,
)
X_synthetic = experiment.generate()
```

**Use cases:** data augmentation for small datasets, privacy-preserving dataset sharing.

---

### 6. Fine-Tuning

Adapts TabPFN to uncommon distributions via gradient descent on user-provided data.

```python
from tabpfn_extensions.finetuning import FinetunedTabPFNClassifier

finetuned = FinetunedTabPFNClassifier(
    device="cuda",      # GPU required
    epochs=30,
    learning_rate=1e-5,
)
finetuned.fit(X_train, y_train)
y_proba = finetuned.predict_proba(X_test)
```

Also available: `FinetunedTabPFNRegressor`

**When to fine-tune:** domain-specific data (healthcare, finance, IoT sensors) that differs significantly from TabPFN's synthetic pre-training distribution.

---

## API Client Usage

For cloud-based inference (no local GPU needed):

```python
pip install tabpfn-client
```

```python
import tabpfn_client

# First-time auth (interactive)
# Just run a prediction — SDK prompts for sign-in

# Programmatic auth (store token for automation)
token = tabpfn_client.get_access_token()
tabpfn_client.set_access_token(token)
```

Same scikit-learn interface as the OSS package.

---

## REST API Workflow

```
POST /v1/fit
  Body: { training_data, task_type, model_path }
  Returns: { model_id }

POST /v1/predict
  Body: { model_id, test_data }
  Returns: { predictions }
```

Model path example: `"tabpfn-v2.5-classifier-v2.5_default.ckpt"`

---

## Advanced Extensions

| Extension | Description |
|-----------|-------------|
| `AutoTabPFN` | Ensemble of TabPFN models; best out-of-the-box accuracy |
| `RF-PFN` | Hybrid tree-based + TabPFN approach |
| Hyperparameter optimisation | Automated tuning for edge cases |
| SHAP integration | Feature importance and local explainability |

---

## Model Versions

| Version | Notes |
|---------|-------|
| `TabPFN v2.5` | Latest recommended; `ModelVersion.V2_5` |
| `TabPFN v2` | Previous stable |
| `TabPFN v1` | Original release |

---

## Key Limitations & Considerations

- **Dataset size**: Designed for small-to-medium tabular datasets (performance may vary on very large tables)
- **Fine-tuning**: Requires GPU; recommended only when distribution mismatch is significant
- **Anomaly detection / synthetic data**: Requires separate `tabpfn-extensions[unsupervised]` install
- **Mixed data types**: Handles categoricals natively; no manual encoding needed
- **Missing values**: Handled natively without imputation

---

## Useful Links

- Docs: https://docs.priorlabs.ai
- OSS package: https://github.com/PriorLabs/tabpfn
- API client: https://github.com/PriorLabs/tabpfn-client
- Interactive demo: Google Colab notebook (linked in docs)
- OpenAPI spec: available in docs for REST integration
- Community: Discord (linked from docs)
