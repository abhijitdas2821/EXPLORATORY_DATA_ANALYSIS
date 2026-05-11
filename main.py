# ==========================================
# EDA ON IRIS DATASET
# ==========================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris

# ==========================================
# LOAD IRIS DATASET
# ==========================================

iris = load_iris()

# Create DataFrame
df = pd.DataFrame(iris.data, columns=iris.feature_names)

# Add target column
df['species'] = iris.target

# Convert numeric target to species names
df['species'] = df['species'].map({
    0: 'setosa',
    1: 'versicolor',
    2: 'virginica'
})

# ==========================================
# 1. ASK MEANINGFUL QUESTIONS
# ==========================================

print("Meaningful Questions:")
questions = [
    "1. Which flower species has the largest petal length?",
    "2. Are sepal dimensions related to petal dimensions?",
    "3. Which species are easiest to separate?",
    "4. Are there any outliers in measurements?",
    "5. Which features are most correlated?"
]

for q in questions:
    print(q)

# ==========================================
# 2. EXPLORE DATA STRUCTURE
# ==========================================

print("\n========== DATA OVERVIEW ==========\n")

# First 5 rows
print(df.head())

# Shape
print("\nDataset Shape:", df.shape)

# Column names
print("\nColumns:")
print(df.columns)

# Data types
print("\nData Types:")
print(df.dtypes)

# Info
print("\nDataset Info:")
print(df.info())

# Statistical Summary
print("\nStatistical Summary:")
print(df.describe())

# ==========================================
# CHECK MISSING VALUES
# ==========================================

print("\nMissing Values:")
print(df.isnull().sum())

# ==========================================
# CHECK DUPLICATES
# ==========================================

print("\nDuplicate Rows:", df.duplicated().sum())

# ==========================================
# 3. IDENTIFY TRENDS & PATTERNS
# ==========================================

# Species count
plt.figure(figsize=(6,4))
sns.countplot(x='species', data=df)
plt.title("Count of Iris Species")
plt.show()

# Pairplot
sns.pairplot(df, hue='species')
plt.show()

# Correlation Heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df.drop('species', axis=1).corr(),
            annot=True,
            cmap='coolwarm')

plt.title("Correlation Heatmap")
plt.show()

# Histograms
df.hist(figsize=(12,8), bins=20)
plt.suptitle("Feature Distributions")
plt.show()

# ==========================================
# ANOMALY / OUTLIER DETECTION
# ==========================================

numeric_cols = df.select_dtypes(include=np.number).columns

for col in numeric_cols:
    plt.figure(figsize=(6,4))
    sns.boxplot(x=df[col])
    plt.title(f"Boxplot of {col}")
    plt.show()

# ==========================================
# 4. HYPOTHESIS TESTING
# ==========================================

from scipy.stats import ttest_ind

# Example:
# Compare petal length between setosa and virginica

group1 = df[df['species'] == 'setosa']['petal length (cm)']
group2 = df[df['species'] == 'virginica']['petal length (cm)']

t_stat, p_value = ttest_ind(group1, group2)

print("\nT-Test Results")
print("T-statistic:", t_stat)
print("P-value:", p_value)

if p_value < 0.05:
    print("Reject Null Hypothesis")
    print("Petal lengths are significantly different.")
else:
    print("Fail to Reject Null Hypothesis")

# ==========================================
# 5. DETECT DATA ISSUES
# ==========================================

print("\n========== DATA ISSUES ==========")

# Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Unique Values
print("\nUnique Values:")
print(df.nunique())

# Outlier Detection using IQR
print("\nOutlier Detection:")

for col in numeric_cols:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df[(df[col] < lower) | (df[col] > upper)]

    print(f"{col}: {len(outliers)} outliers")

# ==========================================
# FINAL INSIGHTS
# ==========================================

print("\n========== FINAL INSIGHTS ==========")

print("""
1. Iris dataset contains 3 flower species.
2. Petal length and petal width are highly correlated.
3. Setosa species is clearly separable from others.
4. Few outliers exist in some measurements.
5. No missing values found in dataset.
6. Petal features are most useful for classification.
""")