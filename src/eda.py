"""
Red Wine Quality - Exploratory Data Analysis (EDA)
"""

from pathlib import Path        #costruisce percorsi dei file

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns       #costruisce grafici statistici

# ---------------------------------------------------------------------------
# Paths    
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "winequality-red.csv"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)  # create figures/ if it does not exist yet


def save_figure(filename):
    """Save the current figure in figures/"""
    plt.savefig(FIG_DIR / filename, dpi=150, bbox_inches="tight")
    print(f"Figure saved: figures/{filename}")


# ---------------------------------------------------------------------------
# 1. Load the data
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
print(df.head())

# ---------------------------------------------------------------------------
# 2. Data structure
# ---------------------------------------------------------------------------
# The dataset has 1,599 wines and 12 columns: 11 continuous physicochemical
# features (float) and the target quality (integer)
print("\nShape (rows, columns):", df.shape)     # (rows, columns)
df.info()  # column names, data types, non-null counts 

# ---------------------------------------------------------------------------
# 3. Missing values and duplicates
# ---------------------------------------------------------------------------
# There are no missing values, so no imputation is needed. However, there are
# 240 duplicated rows
print("\nMissing values per column:")
print(df.isnull().sum())        # segna true dove una cella è vuota 
print("Duplicated rows:", df.duplicated().sum())        # conta le righe identiche a una precedente

# ---------------------------------------------------------------------------
# 4. Descriptive statistics
# ---------------------------------------------------------------------------
# Features have very different scales (e.g. density ~ 1 vs total sulfur dioxide
# up to 289), so standardisation will be needed for linear models. Some features
# (residual sugar, chlorides, total sulfur dioxide) have a maximum far above the
# 75th percentile, suggesting outliers. Quality ranges only from 3 to 8,
# with a median of 6.
print("\nDescriptive statistics:")
print(df.describe().T)  # .T transposes: one row per column, easier to read

# ---------------------------------------------------------------------------
# 5. Remove duplicates
# ---------------------------------------------------------------------------
# We remove the 240 duplicated rows to avoid the same sample appearing in both
# training and test sets, which would give an overly optimistic evaluation.
df = df.drop_duplicates().reset_index(drop=True)  # reset_index renumbers rows 0..n-1
print("\nShape after removing duplicates:", df.shape)  # (1359, 12)

# ---------------------------------------------------------------------------
# 6. Target distribution
# ---------------------------------------------------------------------------
# If some scores are rare, the model has few examples to learn from and its
# predictions for those scores may be less reliable.
print("\nNumber of wines per quality score:")
print(df["quality"].value_counts().sort_index())        # conta quanti vini ci sono per voto e li ordina

plt.figure(figsize=(7, 5))
sns.countplot(x="quality", data=df)     # grafico a barre
plt.title("Distribution of wine quality")
plt.xlabel("Quality score")
plt.ylabel("Number of wines")
save_figure("quality_distribution.png")
# More than 80% of wines have score 5 or 6, while 3 and 8 are very rare:
# the target is imbalanced.

# ---------------------------------------------------------------------------
# 7. Feature distributions (histograms)
# ---------------------------------------------------------------------------
# Most features are right-skewed (residual sugar, chlorides, sulfur dioxides,
# sulphates), with a few wines showing very high values. Density and pH are
# roughly symmetric. Citric acid has many zero values. These long tails may
# influence linear regression, while tree-based models are more robust to them.
df.hist(bins=30, figsize=(15, 10))  # one histogram per column, in a grid
plt.suptitle("Feature distributions")
plt.tight_layout()
save_figure("feature_histograms.png")

# ---------------------------------------------------------------------------
# 8. Outliers (boxplots)
# ---------------------------------------------------------------------------
# Boxplots show the median, the interquartile range and the points beyond the
# whiskers (potential outliers). Several features show many high-value outliers
# (residual sugar, chlorides, sulphates, sulfur dioxides). Since these values are
# chemically plausible and not measurement errors, we keep them. We will compare
# linear regression (sensitive to extreme values) with a random forest
# (robust to them).
features = df.columns.drop("quality")  # the 11 features without target
fig, axes = plt.subplots(3, 4, figsize=(16, 10))  # grid of 12 subplots
for ax, col in zip(axes.flatten(), features):   
    # trasforma la griglia 3×4 in una lista di 12 riquadri
    # li accoppia uno a uno con le 11 variabili. Il ciclo disegna un boxplot per variabile.
    sns.boxplot(y=df[col], ax=ax)
    ax.set_title(col)
axes.flatten()[-1].axis("off")  # hide the 12th subplot, which is empty
plt.tight_layout()
save_figure("feature_boxplots.png")

# ---------------------------------------------------------------------------
# 9. Correlations
# ---------------------------------------------------------------------------
# Alcohol (+0.48) and volatile acidity (-0.40) are the features most correlated
# with quality, followed by sulphates (+0.25) and citric acid (+0.23). No single
# feature has a strong correlation, so we expect limited predictive performance.
# Some features are strongly correlated with each other (fixed acidity-pH -0.69,
# free-total sulfur dioxide +0.67, density-alcohol -0.50), which may make linear
# regression coefficients unstable. Correlation does not imply causation.
corr = df.corr()  # Pearson correlation matrix between all columns

plt.figure(figsize=(12, 9))
# red = positive, blue = negative correlation; annot writes the values
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation matrix")
save_figure("correlation_heatmap.png")

print("\nCorrelation of each feature with quality:")
print(corr["quality"].drop("quality").sort_values(ascending=False))

# ---------------------------------------------------------------------------
# 10. Key features by quality score
# ---------------------------------------------------------------------------
# We compare the distribution of the four features most correlated with quality
# across quality scores: better wines tend to have more alcohol, less volatile
# acidity, more sulphates and more citric acid.
top_features = ["alcohol", "volatile acidity", "sulphates", "citric acid"]
fig, axes = plt.subplots(1, 4, figsize=(18, 5))
for ax, col in zip(axes, top_features):
    sns.boxplot(x="quality", y=col, data=df, ax=ax)
    ax.set_title(f"{col} by quality")
plt.tight_layout()
save_figure("top_features_by_quality.png")

# ---------------------------------------------------------------------------
# Show all figures (close the windows to end the script)
# ---------------------------------------------------------------------------
plt.show()
