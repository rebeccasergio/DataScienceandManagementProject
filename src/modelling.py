"""
Red Wine Quality - Modelling

This script replaces notebooks/02_modelling.ipynb.
Run it from VS Code (Run button) or from the terminal, in the repository folder:
    python3 src/modelling.py

It compares three regression models with 5-fold cross-validation on the
training set. The test set is NOT used yet (that is the next step).
"""

from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# Path(__file__) is this file (src/modelling.py); two .parent steps give the
# repository root, so the script works from any folder.
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "winequality-red.csv"

# ---------------------------------------------------------------------------
# 1. Load and clean the data
# ---------------------------------------------------------------------------
# We repeat the cleaning step decided in the EDA: duplicates are removed.
df = pd.read_csv(DATA_PATH)
df = df.drop_duplicates().reset_index(drop=True)
print("Data after cleaning:", df.shape)  # (1359, 12)

# ---------------------------------------------------------------------------
# 2. Features and target
# ---------------------------------------------------------------------------
# X contains the 11 physicochemical features, y the quality score to predict.
X = df.drop(columns="quality")  # input variables
y = df["quality"]               # target variable
print("X:", X.shape, " y:", y.shape)

# ---------------------------------------------------------------------------
# 3. Train/test split
# ---------------------------------------------------------------------------
# We keep 20% of the data as a test set, used only once at the very end.
# stratify=y keeps the same proportion of each quality score in both sets, so
# the rare scores 3 and 8 also appear in the test set. random_state=42 makes
# the split reproducible.
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,      # 20% test, 80% train
    random_state=42,    # fixed seed -> same split every time
    stratify=y,         # same quality proportions in both sets
)
print("Train:", X_train.shape, " Test:", X_test.shape)  # 1087 / 272
print("\nQuality scores in the test set:")
print(y_test.value_counts().sort_index())
# Limitation: the test set has only 2 wines with score 3 and 3 with score 8,
# so any metric on these rare scores is based on very few cases.

# ---------------------------------------------------------------------------
# 4. Models
# ---------------------------------------------------------------------------
# Three models of increasing complexity. Linear regression is wrapped in a
# Pipeline so that standardisation is learned only on the training part of
# each fold, avoiding information leakage.
models = {
    # Baseline: always predicts the mean quality of the training data.
    # A real model must beat it, otherwise it is useless.
    "Baseline (mean)": DummyRegressor(strategy="mean"),

    # Linear regression on standardised features: simple and interpretable.
    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression()),
    ]),

    # Random forest: average of many decision trees. It captures non-linear
    # relationships, is robust to outliers and does not need scaling.
    "Random Forest": RandomForestRegressor(random_state=42),
}

# ---------------------------------------------------------------------------
# 5. Cross-validation
# ---------------------------------------------------------------------------
# 5-fold cross-validation on the training set only: the training set is split
# into 5 parts; each model is trained on 4 parts and evaluated on the 5th, in
# rotation, and the 5 scores are averaged. The test set is not touched.
cv = KFold(n_splits=5, shuffle=True, random_state=42)

# MAE: average error in quality points. RMSE: penalises large errors more.
# R2: share of the variability of quality explained (0 = baseline, 1 = perfect).
scoring = {
    "MAE": "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2",
}

results = []
for name, model in models.items():
    scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring)
    results.append({
        "Model": name,
        # sklearn returns errors as negative numbers ("higher is better"),
        # so we put a minus sign in front to get positive errors
        "MAE": -scores["test_MAE"].mean(),
        "RMSE": -scores["test_RMSE"].mean(),
        "R2": scores["test_R2"].mean(),
    })

cv_results = pd.DataFrame(results).round(3)
print("\nCross-validation results (mean of 5 folds):")
print(cv_results.to_string(index=False))

# Interpretation:
# Both models clearly outperform the baseline (MAE from 0.70 to ~0.50). The
# random forest achieves the best scores on all metrics (MAE 0.497, RMSE 0.646,
# R2 0.377), but its advantage over linear regression is small. An R2 below 0.4
# confirms that physicochemical features explain only part of the variability
# in quality. We select the random forest as the final model and keep linear
# regression for interpretation.
