import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv(r"F:\Capstone Project\house_price.csv")

# Basic info
print(df.head(), "\n")
print(df.dtypes, "\n")
print("Shape:", df.shape)

# Missing values
missing = pd.DataFrame({
    "Missing Values": df.isnull().sum(),
    "Missing %": df.isnull().mean() * 100
}).sort_values("Missing %", ascending=False)

print("\nMissing Value Analysis\n", missing)
print("\n>20% Missing\n", missing[missing["Missing %"] > 20])

# Fill numeric columns (<20% missing) with median
num_cols = df.select_dtypes(np.number).columns
fill_cols = missing.query("`Missing %` < 20").index.intersection(num_cols)
df[fill_cols] = df[fill_cols].fillna(df[fill_cols].median())

# Remove duplicates
print("\nDuplicate Rows:", df.duplicated().sum())
df = df.drop_duplicates()

# Datatype correction
mem_before = df.memory_usage(deep=True).sum()

df["Garage.Yr.Blt"] = pd.to_numeric(df["Garage.Yr.Blt"], errors="coerce")
df["Neighborhood"] = df["Neighborhood"].astype("category")

print("\nMemory Before:", mem_before)
print("Memory After :", df.memory_usage(deep=True).sum())

# Descriptive statistics
print("\nDescriptive Statistics\n", df.describe())

# Skewness
skew_df = df[num_cols].skew().reset_index()
skew_df.columns = ["Column", "Skewness"]

most_skewed = skew_df.loc[skew_df["Skewness"].abs().idxmax()]
print("\nMost Skewed Column\n", most_skewed)

# Outlier analysis
for col in ["SalePrice", "Lot.Area"]:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    outliers = df[(df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)]
    print(f"{col} Outliers: {len(outliers)}")

# Plots
plt.figure(figsize=(10,5))
plt.plot(df.index, df["SalePrice"])
plt.title("Sale Price Trend")
plt.show()

avg_price = df.groupby("Neighborhood")["SalePrice"].mean().nlargest(10)
avg_price.plot.bar(figsize=(10,5), title="Average Sale Price by Neighborhood")
plt.show()

sns.histplot(df[most_skewed["Column"]].dropna(), bins=20)
plt.title(f"Distribution of {most_skewed['Column']}")
plt.show()

sns.scatterplot(data=df, x="Gr.Liv.Area", y="SalePrice")
plt.title("Living Area vs Sale Price")
plt.show()

top_neigh = df.groupby("Neighborhood")["SalePrice"].mean().nlargest(5).index
sns.boxplot(
    data=df[df["Neighborhood"].isin(top_neigh)],
    x="Neighborhood", y="SalePrice"
)
plt.title("Sale Price by Neighborhood")
plt.show()

# Correlations
pearson = df.corr(numeric_only=True)
print("\nPearson Correlation Matrix\n", pearson)

plt.figure(figsize=(14,10))
sns.heatmap(pearson, annot=True, cmap="coolwarm", fmt=".2f")
plt.show()

corr_pairs = pearson.abs().unstack()
corr_pairs = corr_pairs[corr_pairs < 1]

print("\nHighest Correlation Pair:", corr_pairs.idxmax())
print("Correlation Value:", corr_pairs.max())

# Top 2 skewed columns
top2 = skew_df.assign(abs_skew=skew_df["Skewness"].abs()).nlargest(2, "abs_skew")

for col in top2["Column"]:
    print(f"\n{col}")
    print("Mean  :", df[col].mean())
    print("Median:", df[col].median())
    df[col] = df[col].fillna(df[col].median())

# Spearman correlation
spearman = df.corr(method="spearman", numeric_only=True)

diff = (spearman - pearson).abs()
pairs = (
    diff.where(np.triu(np.ones(diff.shape), k=1).astype(bool))
    .stack()
    .reset_index(name="Difference")
)

print("\nTop 3 Pearson vs Spearman Differences")
print(pairs.nlargest(3, "Difference"))

# Grouped aggregation
group_stats = df.groupby("Neighborhood")["SalePrice"].agg(["mean", "std", "count"])

print("\nGrouped Statistics\n", group_stats)
print("\nHighest Mean Group:", group_stats["mean"].idxmax())
print("Highest Std Group :", group_stats["std"].idxmax())
print("Mean Ratio        :", group_stats["mean"].max() / group_stats["mean"].min())

# Save cleaned data
df.to_csv("cleaned_data.csv", index=False)
print("\ncleaned_data.csv created successfully")