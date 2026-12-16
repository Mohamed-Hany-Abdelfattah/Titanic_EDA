# Run: python titanic_eda.py  |  or run cell by cell in VS Code

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


# %% Setup
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "titanic.csv"
FIG_DIR = BASE_DIR / "outputs" / "figures"
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#264653"
TEAL = "#2A9D8F"
CORAL = "#E76F51"
SLATE = "#577590"
MUTED_RED = "#C1666B"

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.edgecolor": "#5A6B73",
    "axes.linewidth": 0.8,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
})


def source_note(fig):
    fig.text(0.01, 0.005, "Source: titanic.csv (n = 891)", fontsize=8, color="#6B7280")


def save_bar(labels, values, title, xlabel, ylabel, filename, color=NAVY, counts=None):
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar([str(x) for x in labels], values, color=color, edgecolor="black", linewidth=0.5)
    for i, (bar, value) in enumerate(zip(bars, values)):
        label = f"{value:.1%}" if ylabel.lower().startswith("survival") else f"{value}"
        if counts is not None:
            label += f"\n(n = {int(counts[i])})"
        ax.annotate(label, (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center", va="bottom", fontsize=10)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(values) * (1.30 if counts is not None else 1.18) if len(values) else 1)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    source_note(fig)
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {filename}")


# %% 1. Import Dataset
df = pd.read_csv(DATA_PATH, encoding="utf-8")
print(f"Dataset shape (rows, columns): {df.shape}")
print("\nFirst 5 rows:")
print(df.head())
print("\nData types:")
print(df.dtypes)
print("\ninfo():")
df.info()


# %% 2. Missing & Duplicates Check
missing_before = df.isna().sum().sort_values(ascending=False)
missing_pct = (missing_before / len(df) * 100).round(1)
print("\nMissing values per column (count and %):")
print(pd.DataFrame({"missing_count": missing_before, "missing_%": missing_pct}).to_string())
duplicates_before = int(df.duplicated().sum())
print(f"\nExact duplicate rows: {duplicates_before}")

# Fig 1: Missing values
missing_plot = missing_before[missing_before > 0]
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(missing_plot.index[::-1], missing_plot.values[::-1], color=MUTED_RED, edgecolor="black", linewidth=0.5)
for i, v in enumerate(missing_plot.values[::-1]):
    ax.annotate(str(v), (v + 12, i), va="center", ha="left", fontsize=10)
ax.set_title("Missing Values per Column (before cleaning)")
ax.set_xlabel("Number of missing values")
ax.set_xlim(0, missing_plot.max() * 1.15)
ax.grid(axis="x", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
source_note(fig)
fig.tight_layout()
fig.savefig(FIG_DIR / "01_missing_values.png", bbox_inches="tight")
plt.close(fig)
print("Saved figure: 01_missing_values.png")


# %% 3. Cleaning Data
df = df.drop_duplicates()

# Cabin: keep flag only, drop column
df["HasCabin"] = df["Cabin"].notna().astype(int)
cabin_missing_by_class = df.groupby("Pclass")["Cabin"].apply(lambda s: s.isna().mean()).round(3)
df = df.drop(columns=["Cabin"])

# Age: median by Pclass & Sex
age_median_group = df.groupby(["Pclass", "Sex"])["Age"].transform("median")
age_median_overall = df["Age"].median()
df["Age"] = df["Age"].fillna(age_median_group).fillna(age_median_overall)

# Embarked: mode
embarked_mode = df["Embarked"].mode()[0]
df["Embarked"] = df["Embarked"].fillna(embarked_mode)

# Fare = 0 anomaly (kept as recorded)
zero_fare = int((df["Fare"] == 0).sum())

# New features
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
df["AgeGroup"] = pd.cut(
    df["Age"], bins=[0, 12, 18, 35, 50, 120],
    labels=["Child (0-12)", "Teen (13-18)", "Adult (19-35)", "Middle (36-50)", "Senior (51+)"],
)

print(f"\nCleaned shape: {df.shape} | Zero fares kept: {zero_fare}")
print("Missing after cleaning:\n", df[["Age", "Embarked", "Sex", "Pclass", "Fare", "Survived"]].isna().sum().to_string())
df.to_csv(OUT_DIR / "cleaned_titanic.csv", index=False)
print("Saved: cleaned_titanic.csv")


# %% 4. Descriptive Statistics & EDA
numeric_df = df.select_dtypes(include="number")
descriptive = numeric_df.describe().round(2)
print("\nDescriptive statistics:")
print(descriptive.to_string())
descriptive.to_csv(OUT_DIR / "descriptive_statistics.csv")

overall_survival = df["Survived"].mean()
print(f"\nOverall survival rate: {overall_survival:.1%}")

survival_by_sex = df.groupby("Sex")["Survived"].agg(["mean", "count", "sum"]).round(3)
survival_by_class = df.groupby("Pclass")["Survived"].agg(["mean", "count", "sum"]).round(3)
survival_by_agegroup = df.groupby("AgeGroup", observed=True)["Survived"].agg(["mean", "count", "sum"]).round(3)
survival_by_embarked = df.groupby("Embarked")["Survived"].agg(["mean", "count", "sum"]).round(3)
survival_sex_class = df.groupby(["Pclass", "Sex"])["Survived"].agg(["mean", "count"]).round(3)
survival_alone = df.groupby("IsAlone")["Survived"].agg(["mean", "count"]).round(3)
survival_cabin = df.groupby("HasCabin")["Survived"].agg(["mean", "count"]).round(3)
share_first_by_port = pd.crosstab(df["Embarked"], df["Pclass"], normalize="index").round(3) * 100

for title, table in [
    ("Survival by Sex", survival_by_sex),
    ("Survival by Class", survival_by_class),
    ("Survival by Age Group", survival_by_agegroup),
    ("Survival by Embarked Port", survival_by_embarked),
    ("Survival by Class x Sex", survival_sex_class),
]:
    print(f"\n{title}:")
    print(table.to_string())
print("\nPassenger mix by port (% per class):")
print(share_first_by_port.to_string())

pd.concat(
    {"by_sex": survival_by_sex, "by_pclass": survival_by_class,
     "by_age_group": survival_by_agegroup, "by_embarked": survival_by_embarked,
     "by_pclass_sex": survival_sex_class, "by_is_alone": survival_alone,
     "by_has_cabin": survival_cabin},
    names=["grouping", "category"],
).to_csv(OUT_DIR / "group_survival_rates.csv")


# %% 5. Correlation Analysis
corr_vars = ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare", "FamilySize"]
correlation = df[corr_vars].corr().round(3)
print("\nCorrelation matrix:")
print(correlation.to_string())
correlation.to_csv(OUT_DIR / "correlation_matrix.csv")

corr_with_survived = correlation["Survived"].drop("Survived").sort_values(key=abs, ascending=False)
print("\nCorrelations with Survived:")
print(corr_with_survived.to_string())


# %% 6. Visualizations

# Fig 2: Survival by Sex
save_bar(list(survival_by_sex.index), list(survival_by_sex["mean"]),
         "Survival Rate by Sex\nFemales survived at nearly 4x the male rate",
         "Sex", "Survival Rate", "02_survival_by_sex.png", color=TEAL,
         counts=list(survival_by_sex["count"]))

# Fig 3: Survival by Class
save_bar([f"Class {i}" for i in survival_by_class.index], list(survival_by_class["mean"]),
         "Survival Rate by Passenger Class\nSurvival drops as class decreases",
         "Passenger Class", "Survival Rate", "03_survival_by_pclass.png", color=NAVY,
         counts=list(survival_by_class["count"]))

# Fig 4: Survival by Class & Sex
pclass_order = sorted(df["Pclass"].unique())
female_rates = [survival_sex_class.loc[(c, "female"), "mean"] for c in pclass_order]
male_rates = [survival_sex_class.loc[(c, "male"), "mean"] for c in pclass_order]
x = list(range(len(pclass_order)))
fig, ax = plt.subplots(figsize=(8, 5))
ax.bar([xi - 0.2 for xi in x], female_rates, width=0.4, label="Female", color=TEAL, edgecolor="black", linewidth=0.5)
ax.bar([xi + 0.2 for xi in x], male_rates, width=0.4, label="Male", color=NAVY, edgecolor="black", linewidth=0.5)
for xi, v in zip([i - 0.2 for i in x], female_rates):
    ax.annotate(f"{v:.1%}", (xi, v), ha="center", va="bottom", fontsize=9)
for xi, v in zip([i + 0.2 for i in x], male_rates):
    ax.annotate(f"{v:.1%}", (xi, v), ha="center", va="bottom", fontsize=9)
ax.set_xticks(x, [f"Class {c}" for c in pclass_order])
ax.set_title("Survival Rate by Class and Sex\n1st-class females 96.8% vs 3rd-class males 13.5%")
ax.set_xlabel("Passenger Class")
ax.set_ylabel("Survival Rate")
ax.set_ylim(0, 1.12)
ax.legend()
ax.grid(axis="y", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
source_note(fig)
fig.tight_layout()
fig.savefig(FIG_DIR / "04_survival_by_class_sex.png", bbox_inches="tight")
plt.close(fig)
print("Saved figure: 04_survival_by_class_sex.png")

# Fig 5: Survival by Age Group
save_bar(list(survival_by_agegroup.index.astype(str)), list(survival_by_agegroup["mean"]),
         "Survival Rate by Age Group\nChildren (0-12) survived the most",
         "Age Group", "Survival Rate", "05_survival_by_age_group.png", color=SLATE,
         counts=list(survival_by_agegroup["count"]))

# Fig 6: Age histogram by survival
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(df.loc[df["Survived"] == 0, "Age"], bins=25, alpha=0.55, label="Did not survive", color=CORAL)
ax.hist(df.loc[df["Survived"] == 1, "Age"], bins=25, alpha=0.55, label="Survived", color=TEAL)
ax.set_title("Age Distribution by Survival Outcome")
ax.set_xlabel("Age (years)")
ax.set_ylabel("Number of Passengers")
ax.legend()
ax.grid(axis="y", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
source_note(fig)
fig.tight_layout()
fig.savefig(FIG_DIR / "06_age_distribution_by_survival.png", bbox_inches="tight")
plt.close(fig)
print("Saved figure: 06_age_distribution_by_survival.png")

# Fig 7: Fare boxplot by survival
fig, ax = plt.subplots(figsize=(8, 5))
fare_groups = [df.loc[df["Survived"] == 0, "Fare"], df.loc[df["Survived"] == 1, "Fare"]]
bp = ax.boxplot(fare_groups, tick_labels=["Did not survive", "Survived"], patch_artist=True,
                medianprops=dict(color="red", linewidth=2))
for patch, face in zip(bp["boxes"], ["#F3C6B8", "#BFE0D9"]):
    patch.set_facecolor(face)
ax.set_title("Ticket Fare Distribution by Survival Outcome")
ax.set_xlabel("Outcome")
ax.set_ylabel("Fare")
ax.grid(axis="y", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
source_note(fig)
fig.tight_layout()
fig.savefig(FIG_DIR / "07_fare_boxplot_by_survival.png", bbox_inches="tight")
plt.close(fig)
print("Saved figure: 07_fare_boxplot_by_survival.png")

# Fig 8: Age vs Fare scatter
fig, ax = plt.subplots(figsize=(8, 5))
for outcome, label, color in [(0, "Did not survive", CORAL), (1, "Survived", TEAL)]:
    sub = df[df["Survived"] == outcome]
    ax.scatter(sub["Age"], sub["Fare"], s=18, alpha=0.55, label=label, color=color)
ax.set_title("Age vs Ticket Fare, by Survival Outcome")
ax.set_xlabel("Age (years)")
ax.set_ylabel("Fare (outliers above 350 not shown)")
ax.set_ylim(0, 350)
ax.legend()
ax.grid(alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
source_note(fig)
fig.tight_layout()
fig.savefig(FIG_DIR / "08_age_vs_fare_scatter.png", bbox_inches="tight")
plt.close(fig)
print("Saved figure: 08_age_vs_fare_scatter.png")

# Fig 9: Correlation heatmap
fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(correlation.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr_vars)), corr_vars, rotation=45, ha="left")
ax.set_yticks(range(len(corr_vars)), corr_vars)
for i in range(len(corr_vars)):
    for j in range(len(corr_vars)):
        ax.text(j, i, f"{correlation.values[i, j]:.2f}", ha="center", va="center", fontsize=9)
ax.set_title("Correlation Matrix (numeric variables)\nStrongest link to survival: Pclass (-0.34)")
fig.colorbar(im, ax=ax, shrink=0.85)
source_note(fig)
fig.tight_layout()
fig.savefig(FIG_DIR / "09_correlation_heatmap.png", bbox_inches="tight")
plt.close(fig)
print("Saved figure: 09_correlation_heatmap.png")


# %% 7. Insights & Report

f_female = survival_by_sex.loc["female", "mean"]
f_male = survival_by_sex.loc["male", "mean"]
f_class1 = survival_by_class.loc[1, "mean"]
f_class3 = survival_by_class.loc[3, "mean"]

print(f"Survival: {overall_survival:.1%} | Female: {f_female:.1%} | Male: {f_male:.1%}")
print(f"Class 1: {f_class1:.1%} | Class 3: {f_class3:.1%}")
print("DONE")
