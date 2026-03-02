#!/usr/bin/env python3
"""
Simplified TabPFN Regression: Educational Example
==================================================

This script demonstrates TabPFN regression in a clear, educational format.
Perfect for learning the complete ML pipeline: Load → Clean → Engineer → Train → Evaluate

Dataset: Jamaica WASH activities (humanitarian water/sanitation)
Challenge: Predict population_reached with only 85 samples (87% missing targets)
Model: TabPFN - a transformer-based foundation model for tabular data

Key Concepts Demonstrated:
- Handling extreme sparsity and zero-inflation
- Log1p transformation for skewed targets
- Mixed-type features (categorical + numerical)
- Feature engineering for time-series data
- Using Apple Silicon GPU (MPS) with fallback
- Baseline comparison for model evaluation

Author: Educational version for VIU Master's students
Date: 2026-02-08
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

try:
    from tabpfn import TabPFNRegressor
    import torch
except ImportError as e:
    print(f"\n✗ Missing required packages: {e}")
    print("  Install with: pip install tabpfn torch")
    exit(1)


# ============================================================
# CONFIGURATION
# ============================================================

# File paths
DATA_PATH = "data/kobo_5w_export_20260129.csv"
DELIMITER = ";"
TARGET_COLUMN = "total_population_reached"

# Model configuration
DEVICE = "mps"  # Apple Silicon GPU (will auto-fallback to CPU if unavailable)
N_ESTIMATORS = 8  # TabPFN's internal ensemble size
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Feature lists (defined upfront for clarity)
CATEGORICAL_FEATURES = [
    'LeadOrganization_name',
    'ImplementingOrganization_name',
    'activity_type',
    'activity_Status',
    'resource_type',
    'parish',
    'location_type',
    'community_grouped'
]

NUMERICAL_FEATURES = [
    'quantity_resource_log1p',
    'activity_duration_days',
    'start_month',
    'start_day_of_week',
    'zero_quantity'
]


# ============================================================
# FUNCTION 1: LOAD AND CLEAN DATA
# ============================================================

def load_and_clean_data():
    """
    Load CSV, remove duplicates, filter valid targets, drop sparse columns.

    Returns:
        pd.DataFrame: Cleaned dataframe with valid targets
    """
    print("=" * 80)
    print("[1] Loading and Cleaning Data")
    print("=" * 80)

    # Load CSV with semicolon delimiter (common in European exports)
    df = pd.read_csv(DATA_PATH, delimiter=DELIMITER, encoding='utf-8')
    print(f"✓ Loaded {df.shape[0]} rows, {df.shape[1]} columns")

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Filter to rows with valid targets
    # WARNING: This removes 87.5% of data! Only 85 samples have target values.
    # This extreme sparsity is the core challenge of this regression problem.
    df = df[df[TARGET_COLUMN].notna()].copy()
    print(f"✓ Filtered to {len(df)} rows with valid targets (87.5% were missing)")

    # Drop columns with >95% missing values
    # These columns have too little information to be useful for prediction
    missing_pct = df.isnull().sum() / len(df)
    cols_to_drop = missing_pct[missing_pct > 0.95].index.tolist()
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)
        print(f"✓ Dropped {len(cols_to_drop)} high-missingness columns")

    # Warn if sample size is very small
    if len(df) < 100:
        print(f"\n⚠ WARNING: Only {len(df)} samples! Results will have high variance.")
        print(f"   Rule of thumb: Need 10-20 samples per feature for stable regression")

    return df


# ============================================================
# FUNCTION 2: ENGINEER FEATURES
# ============================================================

def engineer_features(df):
    """
    Create temporal, duration, quantity, and community features.

    Feature engineering transforms raw data into meaningful signals:
    - Temporal features capture seasonality (e.g., rainy season effects)
    - Duration features measure project length
    - Quantity features handle skewness with log transformation
    - Community grouping handles high-cardinality categoricals

    Args:
        df: Cleaned dataframe

    Returns:
        pd.DataFrame: Dataframe with engineered features
    """
    print("\n" + "=" * 80)
    print("[2] Engineering Features")
    print("=" * 80)

    # Parse dates (convert string dates to datetime objects)
    df['start_date'] = pd.to_datetime(df['start_date'], errors='coerce')
    df['end_date'] = pd.to_datetime(df['end_date'], errors='coerce')

    # Temporal features: Capture seasonality patterns
    # Month (1-12) might capture rainy vs dry season effects
    # Day of week (0-6) might capture weekday vs weekend patterns
    df['start_month'] = df['start_date'].dt.month
    df['start_day_of_week'] = df['start_date'].dt.dayofweek
    print("✓ Created temporal features (month, day_of_week)")

    # Duration feature: How long did the activity last?
    # Longer activities might reach more people
    df['activity_duration_days'] = (df['end_date'] - df['start_date']).dt.days
    print("✓ Created duration feature")

    # Quantity features: Transform skewed distribution
    # log1p(x) = log(1 + x) handles zeros gracefully: log1p(0) = 0
    # Why log1p? Resource quantities are highly skewed (few large values, many small)
    # Log transformation reduces skewness, making it easier for models to learn
    df['quantity_resource'] = pd.to_numeric(df['quantity_resource'], errors='coerce')
    df['quantity_resource_log1p'] = np.log1p(df['quantity_resource'].fillna(0))

    # Zero flag: Is quantity exactly zero? This is a strong signal
    df['zero_quantity'] = (df['quantity_resource'] == 0).astype(int)
    print("✓ Created quantity features (log1p transform, zero flag)")

    # Community grouping: Handle high-cardinality categorical
    # If 'community' has 100+ unique values, most appear only once
    # Solution: Keep top-5 most frequent, group rest as "Other"
    if 'community' in df.columns:
        top_communities = df['community'].value_counts().head(5).index
        df['community_grouped'] = df['community'].apply(
            lambda x: x if x in top_communities else 'Other'
        )
        print("✓ Created community_grouped (top-5 + 'Other')")

    print(f"✓ Feature engineering complete. New shape: {df.shape}")

    return df


# ============================================================
# FUNCTION 3: PREPARE FEATURES FOR TABPFN
# ============================================================

def prepare_features(df):
    """
    Select features, convert categoricals to 'category' dtype, prepare for TabPFN.

    TabPFN Requirements:
    - Categorical columns must have dtype='category' (not 'object')
    - Need to pass categorical_indices (list of column positions)
    - Keep feature count <20 for stable performance with small samples

    Args:
        df: Dataframe with engineered features

    Returns:
        tuple: (X, y, categorical_indices)
            X: Feature matrix (13 features)
            y: Target variable
            categorical_indices: Positions of categorical features
    """
    print("\n" + "=" * 80)
    print("[3] Preparing Features for TabPFN")
    print("=" * 80)

    # Select features that exist in the dataframe
    # We define 8 categorical + 5 numerical = 13 total features
    all_features = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
    available_features = [f for f in all_features if f in df.columns]

    # Extract X (features) and y (target)
    X = df[available_features].copy()
    y = df[TARGET_COLUMN]

    # Convert categorical columns to 'category' dtype
    # TabPFN v2.5+ requires this to distinguish categorical from numerical
    # Also track their positions in the feature list
    categorical_indices = []
    for i, col in enumerate(available_features):
        if col in CATEGORICAL_FEATURES:
            X[col] = X[col].astype('category')
            categorical_indices.append(i)

    print(f"✓ Selected {len(available_features)} features:")
    print(f"  - {len(categorical_indices)} categorical")
    print(f"  - {len(available_features) - len(categorical_indices)} numerical")

    # Analyze target distribution (educational insight)
    zero_count = (y == 0).sum()
    zero_pct = (zero_count / len(y)) * 100
    print(f"\n✓ Target statistics:")
    print(f"  - Mean: {y.mean():.1f}")
    print(f"  - Median: {y.median():.1f}")
    print(f"  - Zeros: {zero_count}/{len(y)} ({zero_pct:.1f}%)")
    print(f"  - Min: {y.min():.1f}, Max: {y.max():.1f}")
    print(f"  ⚠ High zero-inflation ({zero_pct:.0f}%)! Log1p transform will help.")

    return X, y, categorical_indices


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():
    """
    Main execution pipeline: demonstrates complete ML workflow.
    """

    print("\n" + "=" * 80)
    print("TabPFN Regression: Educational Example")
    print("Dataset: Jamaica WASH Activities (85 samples)")
    print("=" * 80 + "\n")

    # ========================================
    # STEP 1-3: Data Preparation
    # ========================================

    df = load_and_clean_data()
    df = engineer_features(df)
    X, y, categorical_indices = prepare_features(df)

    # Train/test split with stratification attempt
    # Stratification tries to keep similar target distributions in train/test
    # With only 85 samples, this might fail (fallback to random split)
    print("\n" + "=" * 80)
    print("[4] Train/Test Split")
    print("=" * 80)

    try:
        # Create quartile bins for stratification
        y_bins = pd.qcut(y, q=4, labels=False, duplicates='drop')
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_bins
        )
        print("✓ Stratified split successful")
    except:
        # Fallback to random split if stratification fails
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
        print("⚠ Stratification failed (too few samples), using random split")

    print(f"✓ Train set: {len(X_train)} samples")
    print(f"✓ Test set:  {len(X_test)} samples")

    # ========================================
    # STEP 4: Baseline Model (Mean Predictor)
    # ========================================

    print("\n" + "=" * 80)
    print("[5] Baseline Model: Mean Predictor")
    print("=" * 80)
    print("\nAlways start with a simple baseline to know if complex models add value.")
    print("Mean Predictor: Predict the training set mean for all test samples.")

    # Baseline: Just predict the mean every time
    # This is the simplest possible model - if TabPFN can't beat this, it's useless!
    y_pred_baseline = np.full(len(X_test), y_train.mean())

    baseline_rmse = np.sqrt(mean_squared_error(y_test, y_pred_baseline))
    baseline_mae = mean_absolute_error(y_test, y_pred_baseline)
    baseline_r2 = r2_score(y_test, y_pred_baseline)

    print(f"\nBaseline Results:")
    print(f"  RMSE: {baseline_rmse:>10.2f}")
    print(f"  MAE:  {baseline_mae:>10.2f}")
    print(f"  R²:   {baseline_r2:>10.4f}")
    print(f"\nBaseline R² is usually ~0.0 (explains no variance).")
    print(f"TabPFN should achieve R² > 0.1 to be useful.")

    # ========================================
    # STEP 5: TabPFN Model
    # ========================================

    print("\n" + "=" * 80)
    print("[6] TabPFN Model Training")
    print("=" * 80)

    # Log1p transformation for zero-inflated targets
    # Why? Our target has 41% zeros and is highly right-skewed
    # log1p(x) = log(1+x) compresses large values, handles zeros naturally
    # We'll reverse this with expm1() after prediction
    print("\nApplying log1p transformation to target...")
    print("  Why? Target is zero-inflated (41% zeros) and right-skewed")
    print("  log1p(x) = log(1 + x) → stable for x >= 0, handles zeros")
    y_train_transformed = np.log1p(y_train)

    # Device selection: Try MPS (Apple Silicon GPU), fallback to CPU
    device_to_use = DEVICE
    if DEVICE == 'mps':
        if not torch.backends.mps.is_available():
            print("⚠ MPS not available, falling back to CPU")
            device_to_use = 'cpu'
        else:
            print("✓ Using MPS (Apple Silicon GPU) for faster training")

    # Initialize TabPFN
    # TabPFN is a pre-trained transformer that does "in-context learning"
    # It encodes training data into attention mechanism (no gradient updates!)
    # n_estimators: Internal ensemble size (higher = better but slower)
    # memory_saving_mode: Critical for MPS to avoid memory overflow
    print(f"\nInitializing TabPFN...")
    print(f"  device: {device_to_use}")
    print(f"  n_estimators: {N_ESTIMATORS} (internal ensemble)")
    print(f"  categorical_features: {len(categorical_indices)} features")

    model = TabPFNRegressor(
        device=device_to_use,
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        categorical_features_indices=categorical_indices,
        memory_saving_mode=True
    )

    print("✓ Model initialized")

    # Fit model (this encodes training data into the transformer)
    print("✓ Fitting model...")
    model.fit(X_train, y_train_transformed)
    print("✓ Model fitted")

    # Predict on test set
    print("✓ Making predictions...")
    y_pred_transformed = model.predict(X_test)

    # Inverse transform: expm1() reverses log1p()
    # Also ensure non-negative (population can't be negative!)
    y_pred = np.expm1(y_pred_transformed)
    y_pred = np.maximum(y_pred, 0)
    print("✓ Predictions complete (applied expm1 inverse transform)")

    # ========================================
    # STEP 6: Evaluate TabPFN
    # ========================================

    print("\n" + "=" * 80)
    print("[7] TabPFN Evaluation")
    print("=" * 80)

    tabpfn_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    tabpfn_mae = mean_absolute_error(y_test, y_pred)
    tabpfn_r2 = r2_score(y_test, y_pred)

    print(f"\nTabPFN Results:")
    print(f"  RMSE: {tabpfn_rmse:>10.2f}")
    print(f"  MAE:  {tabpfn_mae:>10.2f}")
    print(f"  R²:   {tabpfn_r2:>10.4f}")

    # Compute improvement over baseline
    improvement = ((baseline_rmse - tabpfn_rmse) / baseline_rmse) * 100

    print("\n" + "-" * 80)
    if improvement > 0:
        print(f"✓ Improvement over baseline: {improvement:.1f}% (RMSE reduction)")
        print(f"  TabPFN is {improvement:.1f}% more accurate than just predicting the mean!")
    else:
        print(f"✗ TabPFN worse than baseline: {improvement:.1f}%")
        print(f"  This can happen with very small samples (<100). Try collecting more data.")
    print("-" * 80)

    # ========================================
    # STEP 7: Sample Predictions
    # ========================================

    print("\n" + "=" * 80)
    print("[8] Sample Predictions")
    print("=" * 80)
    print("\nFirst 5 test samples:")
    print(f"{'True':>10}  {'Predicted':>10}  {'Error':>10}  {'Error %':>10}")
    print("-" * 45)

    for i in range(min(5, len(y_test))):
        true_val = y_test.iloc[i]
        pred_val = y_pred[i]
        error = pred_val - true_val
        error_pct = (error / true_val * 100) if true_val > 0 else 0
        print(f"{true_val:>10.1f}  {pred_val:>10.1f}  {error:>10.1f}  {error_pct:>9.1f}%")

    # ========================================
    # SUMMARY & NEXT STEPS
    # ========================================

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    print(f"\n📊 Dataset:")
    print(f"  - Total samples: {len(X)}")
    print(f"  - Features: {len(X.columns)}")
    print(f"  - Samples/feature ratio: {len(X)/len(X.columns):.1f} (ideal: >10)")

    print(f"\n🎯 Model Performance:")
    print(f"  - TabPFN R²: {tabpfn_r2:.3f}")
    print(f"  - Baseline R²: {baseline_r2:.3f}")
    print(f"  - Improvement: {improvement:.1f}%")

    print(f"\n⚠ IMPORTANT CAVEATS:")
    print(f"  With only {len(X)} samples, these results are PRELIMINARY!")
    print(f"  - High variance: Different train/test splits will give different results")
    print(f"  - Limited generalization: May not work on new data")
    print(f"  - For production: Aim for 1000+ samples")

    print(f"\n📚 NEXT STEPS FOR LEARNING:")
    print(f"  1. Cross-validation: More robust evaluation with multiple splits")
    print(f"  2. Uncertainty quantiles: Get prediction intervals (Q10, Q50, Q90)")
    print(f"  3. Feature importance: Which features matter most?")
    print(f"  4. Comparison models: Try XGBoost, LightGBM, Random Forest")
    print(f"  5. Visualization: Plot actual vs predicted scatter plot")
    print(f"  6. Error analysis: Which samples have largest errors? Why?")

    print("\n" + "=" * 80)
    print("✓ Tutorial complete! You've seen the full TabPFN workflow.")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
