"""
Customer Segmentation Project
-----------------------------
Groups customers into segments with K-Means clustering (scikit-learn),
then analyses purchase patterns and visualises each segment.

Run:  python customer_segmentation.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # lets the script save charts without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).parent
DATA_FILE = BASE / "data" / "customers.csv"
IMG_DIR = BASE / "images"
IMG_DIR.mkdir(exist_ok=True)
DATA_FILE.parent.mkdir(exist_ok=True)

FEATURES = ["Age", "Annual_Income_k", "Purchase_Frequency", "Avg_Order_Value", "Recency_Days"]
PALETTE = ["#0f766e", "#e08a1e", "#3b6fb6", "#b4467a", "#7a8b3c", "#6b5b95"]


# ---------------------------------------------------------------
# 1. Data: create a realistic sample dataset if none exists.
#    Replace data/customers.csv with your own file to use real data
#    (keep the same column names).
# ---------------------------------------------------------------
def make_sample_data(n=600, seed=42):
    rng = np.random.default_rng(seed)
    # name: (share, age, income k, orders/yr, avg order value, recency days, category weights)
    groups = {
        "vip":      (0.20, (38, 7), (95, 15), (30, 5), (140, 25), (15, 8),
                     {"Electronics": .35, "Fashion": .30, "Home": .20, "Grocery": .05, "Beauty": .10}),
        "budget":   (0.30, (27, 5), (35, 8), (26, 6), (28, 8), (25, 12),
                     {"Electronics": .05, "Fashion": .30, "Home": .10, "Grocery": .45, "Beauty": .10}),
        "premium":  (0.20, (50, 7), (88, 14), (6, 2), (170, 30), (110, 40),
                     {"Electronics": .30, "Fashion": .20, "Home": .35, "Grocery": .02, "Beauty": .13}),
        "atrisk":   (0.30, (42, 12), (55, 15), (5, 2), (35, 12), (190, 60),
                     {"Electronics": .10, "Fashion": .20, "Home": .20, "Grocery": .35, "Beauty": .15}),
    }
    rows = []
    for share, age, inc, freq, aov, rec, cats in groups.values():
        k = int(n * share)
        cat = rng.choice(list(cats), size=k, p=list(cats.values()))
        for i in range(k):
            rows.append([
                int(np.clip(rng.normal(*age), 18, 75)),
                round(float(np.clip(rng.normal(*inc), 15, 160)), 1),
                int(np.clip(rng.normal(*freq), 1, 60)),
                round(float(np.clip(rng.normal(*aov), 8, 300)), 2),
                int(np.clip(rng.normal(*rec), 1, 365)),
                cat[i],
                rng.choice(["Female", "Male"]),
            ])
    df = pd.DataFrame(rows, columns=["Age", "Annual_Income_k", "Purchase_Frequency",
                                     "Avg_Order_Value", "Recency_Days", "Preferred_Category", "Gender"])
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    df.insert(0, "CustomerID", [f"C{1000 + i}" for i in range(len(df))])
    df["Annual_Spend"] = (df["Purchase_Frequency"] * df["Avg_Order_Value"]).round(2)
    return df


if not DATA_FILE.exists():
    make_sample_data().to_csv(DATA_FILE, index=False)
    print(f"Created sample data: {DATA_FILE}")

df = pd.read_csv(DATA_FILE)
if "Annual_Spend" not in df:
    df["Annual_Spend"] = df["Purchase_Frequency"] * df["Avg_Order_Value"]
print(f"Loaded {len(df)} customers\n")

# ---------------------------------------------------------------
# 2. Prepare data: scale features so no single column dominates
# ---------------------------------------------------------------
X = StandardScaler().fit_transform(df[FEATURES])

# ---------------------------------------------------------------
# 3. Choose the number of clusters (elbow + silhouette score)
# ---------------------------------------------------------------
ks = range(2, 9)
inertia, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(X, km.labels_))

best_k = list(ks)[int(np.argmax(sil))]
print("Silhouette scores:", {k: round(s, 3) for k, s in zip(ks, sil)})
print(f"Best number of clusters (highest silhouette): {best_k}\n")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(list(ks), inertia, marker="o", color=PALETTE[0])
ax[0].set(title="Elbow method", xlabel="Number of clusters (k)", ylabel="Inertia")
ax[1].plot(list(ks), sil, marker="o", color=PALETTE[1])
ax[1].axvline(best_k, ls="--", color="grey")
ax[1].set(title="Silhouette score (higher is better)", xlabel="Number of clusters (k)", ylabel="Score")
plt.tight_layout()
plt.savefig(IMG_DIR / "1_choose_k.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# 4. Final clustering
# ---------------------------------------------------------------
km = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit(X)
df["Cluster"] = km.labels_

# Name each segment from its average behaviour (z-scores of cluster centres)
centres = pd.DataFrame(km.cluster_centers_, columns=FEATURES)


def name_segment(c):
    if c["Annual_Income_k"] > 0 and c["Purchase_Frequency"] > 0:
        return "VIP Loyalists"
    if c["Purchase_Frequency"] > 0:
        return "Budget Frequent Buyers"
    if c["Annual_Income_k"] > 0 and c["Avg_Order_Value"] > 0:
        return "Premium Occasional Shoppers"
    return "At-Risk / Inactive"


names, used = {}, {}
for i, row in centres.iterrows():
    n = name_segment(row)
    used[n] = used.get(n, 0) + 1
    names[i] = n if used[n] == 1 else f"{n} {used[n]}"
df["Segment"] = df["Cluster"].map(names)
order = df.groupby("Segment")["Annual_Spend"].sum().sort_values(ascending=False).index.tolist()
color = {s: PALETTE[i % len(PALETTE)] for i, s in enumerate(order)}

# ---------------------------------------------------------------
# 5. Segment profile (key characteristics)
# ---------------------------------------------------------------
profile = df.groupby("Segment").agg(
    Customers=("CustomerID", "count"),
    Avg_Age=("Age", "mean"),
    Avg_Income_k=("Annual_Income_k", "mean"),
    Avg_Orders_per_Year=("Purchase_Frequency", "mean"),
    Avg_Order_Value=("Avg_Order_Value", "mean"),
    Avg_Days_Since_Last_Purchase=("Recency_Days", "mean"),
    Total_Annual_Spend=("Annual_Spend", "sum"),
).round(1).loc[order]
profile["Share_of_Customers_%"] = (profile["Customers"] / len(df) * 100).round(1)
profile["Share_of_Revenue_%"] = (profile["Total_Annual_Spend"] / profile["Total_Annual_Spend"].sum() * 100).round(1)
top_cat = df.groupby("Segment")["Preferred_Category"].agg(lambda s: s.value_counts().index[0])
profile["Top_Category"] = top_cat
print(profile.T.to_string(), "\n")

profile.to_csv(BASE / "segment_summary.csv")
df.to_csv(BASE / "customers_segmented.csv", index=False)

# ---------------------------------------------------------------
# 6. Visualisations
# ---------------------------------------------------------------
# 6a. All customers on a 2D map (PCA squeezes 5 features into 2 axes)
pca = PCA(n_components=2, random_state=42)
pts = pca.fit_transform(X)
plt.figure(figsize=(8, 6))
for s in order:
    m = (df["Segment"] == s).values
    plt.scatter(pts[m, 0], pts[m, 1], s=18, alpha=.75, color=color[s], label=f"{s} ({m.sum()})")
plt.title("Customer segments (PCA view)")
plt.xlabel(f"Component 1 ({pca.explained_variance_ratio_[0]:.0%} of variation)")
plt.ylabel(f"Component 2 ({pca.explained_variance_ratio_[1]:.0%} of variation)")
plt.legend(loc="lower left", fontsize=8)
plt.tight_layout()
plt.savefig(IMG_DIR / "2_segments_map.png", dpi=150)
plt.close()

# 6b. Income vs frequency, the two most useful business axes
plt.figure(figsize=(8, 6))
for s in order:
    d = df[df["Segment"] == s]
    plt.scatter(d["Annual_Income_k"], d["Purchase_Frequency"], s=18, alpha=.7, color=color[s], label=s)
plt.xlabel("Annual income (thousands)")
plt.ylabel("Orders per year")
plt.title("Income vs purchase frequency")
plt.legend()
plt.tight_layout()
plt.savefig(IMG_DIR / "3_income_vs_frequency.png", dpi=150)
plt.close()

# 6c. Segment size vs revenue share
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].pie(profile["Customers"], labels=profile.index, autopct="%1.0f%%",
          colors=[color[s] for s in profile.index], startangle=90)
ax[0].set_title("Share of customers")
ax[1].pie(profile["Total_Annual_Spend"], labels=profile.index, autopct="%1.0f%%",
          colors=[color[s] for s in profile.index], startangle=90)
ax[1].set_title("Share of revenue")
plt.tight_layout()
plt.savefig(IMG_DIR / "4_size_vs_revenue.png", dpi=150)
plt.close()

# 6d. Average behaviour per segment
metrics = {"Avg_Income_k": "Income (k)", "Avg_Orders_per_Year": "Orders / year",
           "Avg_Order_Value": "Order value", "Avg_Days_Since_Last_Purchase": "Days since last buy"}
fig, axes = plt.subplots(1, 4, figsize=(15, 4))
for ax, (col, title) in zip(axes, metrics.items()):
    ax.bar(range(len(profile)), profile[col], color=[color[s] for s in profile.index])
    ax.set_xticks(range(len(profile)))
    ax.set_xticklabels([s.replace(" ", "\n", 1) for s in profile.index], fontsize=7)
    ax.set_title(title)
plt.tight_layout()
plt.savefig(IMG_DIR / "5_segment_profiles.png", dpi=150)
plt.close()

# 6e. What each segment buys (purchase preferences)
pref = pd.crosstab(df["Segment"], df["Preferred_Category"], normalize="index").loc[order] * 100
pref.plot(kind="barh", stacked=True, figsize=(9, 4.5), colormap="tab20c")
plt.xlabel("% of customers in segment")
plt.title("Preferred category by segment")
plt.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
plt.tight_layout()
plt.savefig(IMG_DIR / "6_category_preferences.png", dpi=150)
plt.close()

print("Done. Charts saved in /images, tables saved as segment_summary.csv and customers_segmented.csv")
