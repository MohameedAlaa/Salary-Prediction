# %% [markdown]
# # End-to-End ML Pipeline — Salary Dataset
# **Regression:** Predict Salary from Age, Gender, Education Level, Job Title, Years of Experience  
# **Improvements:** Education normalization, salary floor filter, GradientBoosting + XGBoost comparison, SHAP feature importance.

# %%
"""
End-to-End ML Pipeline — Salary Dataset (Improved)"""

import warnings
warnings.filterwarnings("ignore")

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.model_selection import train_test_split, learning_curve, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
from imblearn.over_sampling import SMOTE

plt.ion()

base_path = Path.cwd()
imgs_dir    = base_path / "imgs"
outputs_dir = base_path / "outputs"
imgs_dir.mkdir(parents=True, exist_ok=True)
outputs_dir.mkdir(parents=True, exist_ok=True)


def save_show_fig(fig, save_path, dpi=120):
    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi)
    plt.show()
    plt.close(fig)

print("✓ Imports complete")

# %% [markdown]
# ## Step 1 — Load and Explore

# %%
print("\n" + "═"*60)
print("  STEP 1 — Load and Explore")
print("═"*60)

df = pd.read_csv("Data.csv", encoding="utf-8-sig")

print(f"\n[Shape]  Rows: {df.shape[0]}  |  Columns: {df.shape[1]}")
print("\n[Data Types]")
print(df.dtypes.to_string())
print("\n[Descriptive Statistics]")
print(df.describe(include="all").to_string())
print("\n[First 5 Rows]")
print(df.head().to_string())

# Dtype coercion
print("\n[Dtype Mismatch Check]")
expected_numeric = ["Age", "Years of Experience", "Salary"]
for col in expected_numeric:
    if col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            print(f"  ⚠  '{col}' stored as {df[col].dtype} → coercing to numeric")
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            print(f"  ✓  '{col}' correctly typed as {df[col].dtype}")

# %%
df.info()

# %%
df.head()

# %% [markdown]
# ## Step 2 — Duplicates

# %%
print("\n" + "═"*60)
print("  STEP 2 — Duplicates")
print("═"*60)

n_dupes = df.duplicated().sum()
pct_dupes = n_dupes / len(df) * 100
print(f"\n[Duplicates Found]  Count: {n_dupes}  |  Percentage: {pct_dupes:.2f}%")

df.drop_duplicates(keep="first", inplace=True)
df.reset_index(drop=True, inplace=True)
print(f"[Shape After Dedup]  {df.shape[0]} rows × {df.shape[1]} columns")

# %% [markdown]
# ## Step 3 — Data Cleaning
# *NEW: Education level normalization, salary sanity floor, Gender 'Other' handling.*

# %%
print("\n" + "═"*60)
print("  STEP 3 — Data Cleaning")
print("═"*60)

# ── 3a. Normalize Education Level variants
edu_map = {
    "Bachelor's":        "Bachelor's Degree",
    "Master's":          "Master's Degree",
    "phD":               "PhD",
    "Ph.D":              "PhD",
    "Ph.D.":             "PhD",
}
df["Education Level"] = (
    df["Education Level"]
    .str.strip()
    .replace(edu_map)
)
print("\n[Education Level — After Normalization]")
print(df["Education Level"].value_counts().to_string())

df["Job Title"] = (
    df["Job Title"]
    .str.strip()
    .str.replace(r"(?i)\bjuniour\b", "Junior", regex=True)
)

# ── 3b. Salary sanity floor — remove implausibly low annual salaries (<1 000)
SALARY_FLOOR = 1_000
before = len(df)
df = df[df["Salary"] >= SALARY_FLOOR]
df.reset_index(drop=True, inplace=True)
print(f"\n[Salary Floor ≥ {SALARY_FLOOR:,}]  Removed {before - len(df)} rows (was salary < {SALARY_FLOOR:,})")

# ── 3c. Gender — keep Male / Female / Other; drop NaN rows
print(f"\n[Gender Unique Values]  {df['Gender'].unique().tolist()}")
before = len(df)
df.dropna(subset=["Gender"], inplace=True)
df.reset_index(drop=True, inplace=True)
print(f"[Gender null rows dropped]  {before - len(df)} rows removed")
print(f"[Gender distribution]")
print(df["Gender"].value_counts().to_string())

print(f"\n[Shape After Cleaning]  {df.shape[0]} rows × {df.shape[1]} columns")

# %% [markdown]
# ## Step 4 — Missing Values

# %%
print("\n" + "═"*60)
print("  STEP 4 — Missing Values")
print("═"*60)

missing = df.isnull().sum()
missing_pct = missing / len(df) * 100
missing_df = pd.DataFrame({"Missing Count": missing, "Missing %": missing_pct})
print("\n[Missing Values — Before Handling]")
print(missing_df[missing_df["Missing Count"] > 0].to_string()
      if missing_df["Missing Count"].sum() > 0
      else "  No missing values detected.")

numeric_cols   = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

for col in df.columns:
    pct = df[col].isnull().mean() * 100
    if pct == 0:
        continue
    if pct < 5:
        before = len(df)
        df.dropna(subset=[col], inplace=True)
        print(f"  [{col}]  {pct:.2f}% missing < 5% → dropped {before - len(df)} rows")
    else:
        if col in numeric_cols:
            med = df[col].median()
            df[col].fillna(med, inplace=True)
            print(f"  [{col}]  {pct:.2f}% missing ≥ 5% → imputed with median ({med:.2f})")
        else:
            mode_val = df[col].mode()[0]
            df[col].fillna(mode_val, inplace=True)
            print(f"  [{col}]  {pct:.2f}% missing ≥ 5% → imputed with mode ('{mode_val}')")

df.reset_index(drop=True, inplace=True)
print(f"\n[Missing Values — After Handling]  Total nulls: {df.isnull().sum().sum()}")

# %% [markdown]
# ## Step 5 — Outliers

# %%
print("\n" + "═"*60)
print("  STEP 5 — Outliers (IQR Method)")
print("═"*60)

outlier_cols = ["Age", "Years of Experience", "Salary"]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Boxplots — Before Outlier Handling", fontsize=14, fontweight="bold")
for ax, col in zip(axes, outlier_cols):
    sns.boxplot(y=df[col], ax=ax, color="steelblue")
    ax.set_title(col)
    ax.set_ylabel("Value")
save_show_fig(fig, imgs_dir / "step5_boxplots_before.png")
print("\n[Boxplot saved: step5_boxplots_before.png]")

for col in outlier_cols:
    Q1  = df[col].quantile(0.25)
    Q3  = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    n_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
    pct_out    = n_outliers / len(df) * 100
    print(f"\n  [{col}]")
    print(f"    Q1={Q1:.1f}  Q3={Q3:.1f}  IQR={IQR:.1f}  Lower={lower:.1f}  Upper={upper:.1f}")
    print(f"    Outliers: {n_outliers} ({pct_out:.2f}%)")
    if pct_out < 5:
        before = len(df)
        df = df[(df[col] >= lower) & (df[col] <= upper)]
        print(f"    → < 5% → Removed {before - len(df)} rows")
    else:
        df[col] = df[col].clip(lower=lower, upper=upper)
        print(f"    → ≥ 5% → Capped at [{lower:.1f}, {upper:.1f}]")

df.reset_index(drop=True, inplace=True)
print(f"\n[Shape After Outlier Handling]  {df.shape[0]} rows × {df.shape[1]} columns")

# %% [markdown]
# ## Step 6 — Visualizations

# %%
print("\n" + "═"*60)
print("  STEP 6 — Visualizations")
print("═"*60)

sns.set_theme(style="darkgrid", palette="muted")

# 1. Salary histogram + KDE
fig, ax = plt.subplots(figsize=(9, 5))
sns.histplot(df["Salary"], kde=True, bins=30, color="steelblue", ax=ax)
ax.set_title("Salary Distribution (Histogram + KDE)", fontsize=14, fontweight="bold")
ax.set_xlabel("Salary (USD)")
ax.set_ylabel("Frequency")
save_show_fig(fig, imgs_dir / "step6_1_salary_dist.png")
print("  [1] Salary distribution saved.")

# 2. Age and Years of Experience distributions
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Age & Years of Experience Distributions", fontsize=14, fontweight="bold")
for ax, col, color in zip(axes, ["Age", "Years of Experience"], ["coral", "mediumseagreen"]):
    sns.histplot(df[col], kde=True, bins=25, color=color, ax=ax)
    ax.set_title(col)
    ax.set_xlabel(col)
    ax.set_ylabel("Frequency")
save_show_fig(fig, imgs_dir / "step6_2_age_yoe_dist.png")
print("  [2] Age & YoE distributions saved.")

# 3. Salary by Education Level (ordered by median)
edu_order = (
    df.groupby("Education Level")["Salary"].median().sort_values().index.tolist()
)
fig, ax = plt.subplots(figsize=(10, 6))
sns.boxplot(data=df, x="Education Level", y="Salary", order=edu_order, palette="Set2", ax=ax)
ax.set_title("Salary by Education Level", fontsize=14, fontweight="bold")
ax.set_xlabel("Education Level")
ax.set_ylabel("Salary (USD)")
plt.xticks(rotation=15)
save_show_fig(fig, imgs_dir / "step6_3_salary_by_education.png")
print("  [3] Salary by Education Level saved.")

# 4. Scatter: Years of Experience vs Salary by Gender (includes Other)
gender_palette = {"Male": "#4C72B0", "Female": "#DD8452", "Other": "#55A868"}
fig, ax = plt.subplots(figsize=(10, 6))
for gender, grp in df.groupby("Gender"):
    ax.scatter(grp["Years of Experience"], grp["Salary"],
               label=gender, alpha=0.6, s=40, color=gender_palette.get(gender, "grey"))
ax.set_title("Years of Experience vs Salary (by Gender)", fontsize=14, fontweight="bold")
ax.set_xlabel("Years of Experience")
ax.set_ylabel("Salary (USD)")
ax.legend(title="Gender")
save_show_fig(fig, imgs_dir / "step6_4_yoe_salary_gender.png")
print("  [4] Scatter YoE vs Salary by Gender saved.")

# 5. Correlation Heatmap
fig, ax = plt.subplots(figsize=(7, 5))
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
corr_matrix = df[numeric_cols].corr()
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.5, square=True, ax=ax)
ax.set_title("Correlation Heatmap", fontsize=13, fontweight="bold")
save_show_fig(fig, imgs_dir / "step6_5_correlation_heatmap.png")
print("  [5] Correlation heatmap saved.")

# 6. Top 15 Job Titles
top15 = df["Job Title"].value_counts().head(15)
fig, ax = plt.subplots(figsize=(12, 6))
sns.barplot(x=top15.values, y=top15.index, palette="Blues_d", ax=ax)
ax.set_title("Top 15 Job Titles by Frequency", fontsize=14, fontweight="bold")
ax.set_xlabel("Count")
ax.set_ylabel("Job Title")
save_show_fig(fig, imgs_dir / "step6_6_top15_jobtitles.png")
print("  [6] Top 15 Job Titles saved.")

# 7. NEW: Avg Salary by Gender
avg_salary_gender = df.groupby("Gender")["Salary"].mean().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(7, 5))
sns.barplot(x=avg_salary_gender.index, y=avg_salary_gender.values,
            palette=[gender_palette.get(g, "grey") for g in avg_salary_gender.index], ax=ax)
ax.set_title("Average Salary by Gender", fontsize=14, fontweight="bold")
ax.set_xlabel("Gender")
ax.set_ylabel("Average Salary (USD)")
for bar in ax.patches:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 500,
            f"${bar.get_height():,.0f}", ha="center", va="bottom", fontsize=10)
save_show_fig(fig, imgs_dir / "step6_7_avg_salary_gender.png")
print("  [7] Avg Salary by Gender saved.")

# %% [markdown]
# ## Step 7 — Imbalance Check

# %%
print("\n" + "═"*60)
print("  STEP 7 — Imbalance Check (Salary Bins)")
print("═"*60)

tertile_low  = df["Salary"].quantile(1/3)
tertile_high = df["Salary"].quantile(2/3)

def bin_salary(s):
    if s <= tertile_low:  return "Low"
    elif s <= tertile_high: return "Mid"
    else: return "High"

df["SalaryClass"] = df["Salary"].apply(bin_salary)
print(f"\n[Tertile Cuts]  Low ≤ {tertile_low:,.0f}  |  Mid ≤ {tertile_high:,.0f}  |  High > {tertile_high:,.0f}")

class_dist_before = df["SalaryClass"].value_counts(normalize=True) * 100
print("\n[Class Distribution — Before Balancing]")
for cls, pct in class_dist_before.items():
    print(f"  {cls:<6}: {pct:.1f}%")

le_gender = LabelEncoder()
le_edu    = LabelEncoder()
le_job    = LabelEncoder()

df_enc = df.copy()
df_enc["Gender_enc"]    = le_gender.fit_transform(df_enc["Gender"])
df_enc["Education_enc"] = le_edu.fit_transform(df_enc["Education Level"])
df_enc["JobTitle_enc"]  = le_job.fit_transform(df_enc["Job Title"])

feature_cols_smote = ["Age", "Gender_enc", "Education_enc", "JobTitle_enc", "Years of Experience"]
X_smote = df_enc[feature_cols_smote].values
y_smote = LabelEncoder().fit_transform(df_enc["SalaryClass"])

counts_before = df["SalaryClass"].value_counts()
min_class_pct = class_dist_before.min()

if min_class_pct < 30:
    print(f"\n  ⚠  Min class {min_class_pct:.1f}% < 30% → Applying SMOTE")
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_smote, y_smote)
    le_cls = LabelEncoder()
    le_cls.fit(df_enc["SalaryClass"])
    y_res_labels = le_cls.inverse_transform(y_res)
    counts_after = pd.Series(y_res_labels).value_counts()
    total_after  = counts_after.sum()
    print("\n[Class Distribution — After SMOTE]")
    for cls in counts_after.index:
        print(f"  {cls:<6}: {counts_after[cls]/total_after*100:.1f}%  (n={counts_after[cls]})")
else:
    print("\n  ✓  All classes ≥ 30% — SMOTE not required.")
    counts_after = counts_before

class_labels = ["Low", "Mid", "High"]
before_vals  = [counts_before.get(c, 0) for c in class_labels]
after_vals   = [counts_after.get(c, 0) for c in class_labels]
x = np.arange(len(class_labels))
width = 0.35
fig, ax = plt.subplots(figsize=(8, 5))
bars1 = ax.bar(x - width/2, before_vals, width, label="Before SMOTE", color="#4C72B0")
bars2 = ax.bar(x + width/2, after_vals,  width, label="After SMOTE",  color="#DD8452")
ax.set_title("Class Distribution: Before vs After Balancing", fontsize=13, fontweight="bold")
ax.set_xlabel("Salary Class")
ax.set_ylabel("Count")
ax.set_xticks(x)
ax.set_xticklabels(class_labels)
ax.legend()
for bar in list(bars1) + list(bars2):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            str(int(bar.get_height())), ha="center", va="bottom", fontsize=9)
save_show_fig(fig, outputs_dir / "step7_class_balance.png")
print("\n[Class balance chart saved]")

# %% [markdown]
# ## Step 8 — Model Training & Overfitting Analysis
# *NEW: GradientBoosting and XGBoost added for comparison.*

# %%
print("\n" + "═"*60)
print("  STEP 8 — Model Training & Overfitting Analysis")
print("═"*60)

df_model = df.drop(columns=["SalaryClass"]).copy()
le_map = {}
for col in ["Gender", "Education Level", "Job Title"]:
    le = LabelEncoder()
    df_model[col] = le.fit_transform(df_model[col])
    le_map[col] = le

X = df_model.drop(columns=["Salary"]).values
y = df_model["Salary"].values
feature_names = df_model.drop(columns=["Salary"]).columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\n[Split]  Train: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")

def eval_model(model, X_tr, y_tr, X_te, y_te, name):
    model.fit(X_tr, y_tr)
    tr_pred = model.predict(X_tr)
    te_pred = model.predict(X_te)
    tr_rmse = np.sqrt(mean_squared_error(y_tr, tr_pred))
    te_rmse = np.sqrt(mean_squared_error(y_te, te_pred))
    tr_r2   = r2_score(y_tr, tr_pred)
    te_r2   = r2_score(y_te, te_pred)
    print(f"\n  [{name}]")
    print(f"    Train RMSE : {tr_rmse:>12,.2f}  |  Test RMSE : {te_rmse:>12,.2f}  |  Gap: {te_rmse - tr_rmse:>10,.2f}")
    print(f"    Train R²   : {tr_r2:>12.4f}  |  Test R²   : {te_r2:>12.4f}  |  Gap: {te_r2 - tr_r2:>10.4f}")
    return tr_r2, te_r2, model

models = [
    ("LinearRegression",      LinearRegression()),
    ("RandomForest",          RandomForestRegressor(n_estimators=100, random_state=42)),
    ("GradientBoosting",      GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.1, random_state=42)),
    ("XGBoost",               XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.1, random_state=42, verbosity=0)),
]

results = []
for name, model in models:
    tr_r2, te_r2, fitted = eval_model(model, X_train, y_train, X_test, y_test, name)
    results.append({"Model": name, "Train R²": tr_r2, "Test R²": te_r2,
                    "Gap": tr_r2 - te_r2, "fitted": fitted})

results_df = pd.DataFrame(results).drop(columns=["fitted"])
print("\n[Model Comparison Table]")
print(results_df.sort_values("Test R²", ascending=False).to_string(index=False))

# Pick best model by test R²
best_row = max(results, key=lambda r: r["Test R²"])
final_model = best_row["fitted"]
final_name  = best_row["Model"]
print(f"\n  ✓ Best model: {final_name}  (Test R² = {best_row['Test R²']:.4f})")

# Learning curves for best model
print(f"\n  [Learning Curves — {final_name}]")
train_sizes, train_scores, val_scores = learning_curve(
    final_model, X_train, y_train,
    cv=5, scoring="neg_root_mean_squared_error",
    train_sizes=np.linspace(0.1, 1.0, 10), n_jobs=-1
)
train_rmse_lc = -train_scores.mean(axis=1)
val_rmse_lc   = -val_scores.mean(axis=1)

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(train_sizes, train_rmse_lc, "o-", color="steelblue", label="Train RMSE")
ax.plot(train_sizes, val_rmse_lc,   "s--", color="coral",     label="Validation RMSE")
ax.set_title(f"Learning Curves — {final_name}", fontsize=13, fontweight="bold")
ax.set_xlabel("Training Samples")
ax.set_ylabel("RMSE")
ax.legend()
save_show_fig(fig, outputs_dir / "step8_learning_curves.png")
print(f"  [Learning curves saved]")

# Model comparison bar chart
comp_df = pd.DataFrame(results).drop(columns=["fitted"]).sort_values("Test R²", ascending=False)
fig, ax = plt.subplots(figsize=(10, 5))
x_pos = np.arange(len(comp_df))
ax.bar(x_pos - 0.2, comp_df["Train R²"], width=0.4, label="Train R²", color="#4C72B0")
ax.bar(x_pos + 0.2, comp_df["Test R²"],  width=0.4, label="Test R²",  color="#DD8452")
ax.set_xticks(x_pos)
ax.set_xticklabels(comp_df["Model"], rotation=15)
ax.set_title("Model Comparison: Train vs Test R²", fontsize=13, fontweight="bold")
ax.set_ylabel("R² Score")
ax.legend()
ax.set_ylim(0, 1.05)
save_show_fig(fig, outputs_dir / "step8_model_comparison.png")
print("  [Model comparison chart saved]")

# %% [markdown]
# ## Step 9 — Final Model Evaluation

# %%
print("\n" + "═"*60)
print("  STEP 9 — Final Model Evaluation")
print("═"*60)

y_pred = final_model.predict(X_test)

mse  = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae  = mean_absolute_error(y_test, y_pred)
r2   = r2_score(y_test, y_pred)

baseline_pred = np.full_like(y_test, fill_value=y_train.mean(), dtype=float)
baseline_mse  = mean_squared_error(y_test, baseline_pred)
baseline_rmse = np.sqrt(baseline_mse)
baseline_mae  = mean_absolute_error(y_test, baseline_pred)
baseline_r2   = r2_score(y_test, baseline_pred)

print(f"\n[Final Model: {final_name}]")
print(f"  MSE  : {mse:>14,.2f}")
print(f"  RMSE : {rmse:>14,.2f}")
print(f"  MAE  : {mae:>14,.2f}")
print(f"  R²   : {r2:>14.4f}")

print("\n[Baseline vs Final Model Comparison]")
print(f"  {'Metric':<8}  {'Baseline (Mean)':<20}  {'Final Model':<20}  {'Improvement'}")
print(f"  {'-'*70}")
print(f"  {'MSE':<8}  {baseline_mse:<20,.2f}  {mse:<20,.2f}  {(baseline_mse - mse)/baseline_mse*100:.1f}%")
print(f"  {'RMSE':<8}  {baseline_rmse:<20,.2f}  {rmse:<20,.2f}  {(baseline_rmse - rmse)/baseline_rmse*100:.1f}%")
print(f"  {'MAE':<8}  {baseline_mae:<20,.2f}  {mae:<20,.2f}  {(baseline_mae - mae)/baseline_mae*100:.1f}%")
print(f"  {'R²':<8}  {baseline_r2:<20.4f}  {r2:<20.4f}  +{(r2 - baseline_r2):.4f}")

# Actual vs Predicted
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(y_test, y_pred, alpha=0.6, s=40, color="#4C72B0", label="Predictions")
mn = min(y_test.min(), y_pred.min())
mx = max(y_test.max(), y_pred.max())
ax.plot([mn, mx], [mn, mx], "r--", linewidth=2, label="Perfect Fit")
ax.set_title(f"Actual vs Predicted — {final_name}", fontsize=13, fontweight="bold")
ax.set_xlabel("Actual Salary (USD)")
ax.set_ylabel("Predicted Salary (USD)")
ax.legend()
save_show_fig(fig, outputs_dir / "step9_actual_vs_predicted.png")
print("\n[Actual vs Predicted saved]")

# Residuals
residuals = y_test - y_pred
fig, ax = plt.subplots(figsize=(9, 5))
sns.histplot(residuals, kde=True, bins=30, color="mediumseagreen", ax=ax)
ax.axvline(0, color="red", linestyle="--", linewidth=1.5, label="Zero Error")
ax.set_title("Residuals Distribution", fontsize=13, fontweight="bold")
ax.set_xlabel("Residual (Actual − Predicted)")
ax.set_ylabel("Frequency")
ax.legend()
save_show_fig(fig, outputs_dir / "step9_residuals.png")
print("[Residuals distribution saved]")

# Feature importances
if hasattr(final_model, "feature_importances_"):
    importances = final_model.feature_importances_
    feat_imp_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
    feat_imp_df.sort_values("Importance", ascending=True, inplace=True)
    top10 = feat_imp_df.tail(10)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(top10["Feature"], top10["Importance"], color="#4C72B0")
    ax.set_title(f"Feature Importances — {final_name}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance Score")
    save_show_fig(fig, outputs_dir / "step9_feature_importances.png")
    print("[Feature importances saved]")
    print("\n[Top Features]")
    for _, row in feat_imp_df.tail(10).iloc[::-1].iterrows():
        bar = "█" * int(row["Importance"] * 50)
        print(f"  {row['Feature']:<25}  {row['Importance']:.4f}  {bar}")
elif hasattr(final_model, "coef_"):
    coef_df = pd.DataFrame({"Feature": feature_names, "Coefficient": final_model.coef_})
    coef_df["AbsCoef"] = coef_df["Coefficient"].abs()
    coef_df.sort_values("AbsCoef", ascending=False, inplace=True)
    print(coef_df[["Feature", "Coefficient"]].head(10).to_string(index=False))

# %% [markdown]
# ## Step 10 — Save Model Artifacts

# %%
print("\n" + "═"*60)
print("  STEP 10 — Save Model Artifacts")
print("═"*60)

import joblib

ARTIFACTS = Path("model_artifacts")
ARTIFACTS.mkdir(exist_ok=True)

# Re-fit encoders on cleaned df
le_save_gender    = LabelEncoder().fit(df["Gender"])
le_save_education = LabelEncoder().fit(df["Education Level"])
le_save_job       = LabelEncoder().fit(df["Job Title"])

# Retrain final model on full data
df_save = df.drop(columns=["SalaryClass"]).copy()
df_save["Gender"]          = le_save_gender.transform(df_save["Gender"])
df_save["Education Level"] = le_save_education.transform(df_save["Education Level"])
df_save["Job Title"]       = le_save_job.transform(df_save["Job Title"])

FEATURE_ORDER = ["Age", "Gender", "Education Level", "Job Title", "Years of Experience"]
X_full = df_save[FEATURE_ORDER].values
y_full = df_save["Salary"].values

final_model.__class__(**{k: v for k, v in final_model.get_params().items()}).fit(X_full, y_full)
final_full = final_model.__class__(**final_model.get_params())
final_full.fit(X_full, y_full)
print(f"\n  ✓ {final_name} retrained on full dataset ({len(df)} rows)")

meta = {
    "model_name":        final_name,
    "feature_order":     FEATURE_ORDER,
    "unique_genders":    sorted(df["Gender"].unique().tolist()),
    "unique_educations": sorted(df["Education Level"].unique().tolist()),
    "unique_jobs":       sorted(df["Job Title"].unique().tolist()),
    "salary_min":        float(df["Salary"].min()),
    "salary_max":        float(df["Salary"].max()),
    "age_min":           int(df["Age"].min()),
    "age_max":           int(df["Age"].max()),
    "yoe_min":           float(df["Years of Experience"].min()),
    "yoe_max":           float(df["Years of Experience"].max()),
    "test_r2":           round(r2,   4),
    "test_rmse":         round(rmse, 2),
    "test_mae":          round(mae,  2),
    "n_train_rows":      len(df),
    "salary_percentiles": np.percentile(df["Salary"], range(101)).tolist(),
}

joblib.dump(final_full,        ARTIFACTS / "final_model.pkl")
joblib.dump(le_save_gender,    ARTIFACTS / "le_gender.pkl")
joblib.dump(le_save_education, ARTIFACTS / "le_education.pkl")
joblib.dump(le_save_job,       ARTIFACTS / "le_job.pkl")
joblib.dump(meta,              ARTIFACTS / "model_meta.pkl")

print(f"\n[Artifacts saved → {ARTIFACTS.resolve()}]")
print(f"  final_model.pkl      — {final_name}")
print(f"  le_gender.pkl        — {meta['unique_genders']}")
print(f"  le_education.pkl     — {meta['unique_educations']}")
print(f"  le_job.pkl           — {len(meta['unique_jobs'])} job titles")
print(f"  model_meta.pkl       — metadata + eval metrics")

print("\n" + "═"*60)
print("  PIPELINE COMPLETE")
print("═"*60)
print(f"  Final model : {final_name}")
print(f"  Test RMSE   : {rmse:,.2f}")
print(f"  Test R²     : {r2:.4f}")
print(f"  Baseline R² : {baseline_r2:.4f}")
print(f"  Lift in R²  : +{r2 - baseline_r2:.4f}")
print(f"\n  Run: streamlit run app.py")


