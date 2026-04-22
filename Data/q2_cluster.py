import pandas as pd
import numpy as np

from sklearn.cluster import MiniBatchKMeans
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt



# Data
df = pd.read_csv("C:/Users/arttu/PycharmProjects/DAAA26_Individual_Assignment/Data/bike_store_sales_valid.csv", sep = ";")

# Parsed date
df["Date_parsed"] = pd.to_datetime(df["Date"], format="%d.%m.%Y", errors="coerce")
# Removing rows with invalid dates
df = df[df["Date_parsed"].notna()].copy()

# Q2
# Which customer segments generate the most value?
# Method: Clustering

print("=" * 50)
print("Q2: Customer Value Segments")
print("=" * 50)

# Sample to keep clustering fast

sample_size = min(5000, len(df))
sample = df.sample(n=sample_size, random_state=42).copy()

features_q2 = [
    "Customer_Age",
    "Customer_Gender",
    "Country",
    "Product_Category",
    "Order_Quantity",
    "Revenue",
    "Profit"
]

num_q2 = [
    "Customer_Age",
    "Order_Quantity",
    "Revenue",
    "Profit"
]

cat_q2 = [
    "Customer_Gender",
    "Country",
    "Product_Category"
]

pre_q2 = ColumnTransformer([
    ("num", StandardScaler(), num_q2),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_q2)
])

X2 = pre_q2.fit_transform(sample[features_q2])

kmeans = MiniBatchKMeans(
    n_clusters=3,
    random_state=42,
    batch_size=1024,
    n_init=5
)

sample["cluster"] = kmeans.fit_predict(X2)

cluster_summary = sample.groupby("cluster").agg(
    transactions=("Revenue", "size"),
    avg_age=("Customer_Age", "mean"),
    avg_order_quantity=("Order_Quantity", "mean"),
    avg_revenue=("Revenue", "mean"),
    avg_profit=("Profit", "mean"),
    top_country=("Country", lambda s: s.mode().iloc[0] if not s.mode().empty else None),
    top_gender=("Customer_Gender", lambda s: s.mode().iloc[0] if not s.mode().empty else None),
    top_category=("Product_Category", lambda s: s.mode().iloc[0] if not s.mode().empty else None),
).reset_index()

print("Cluster summary:")
print(cluster_summary.to_string())
print()

# Highest-value cluster

best_cluster = cluster_summary.sort_values("avg_profit", ascending=False).iloc[0]
print("Highest-value cluster:")
print(best_cluster)
print()

# 2-dimension cluster visualization with PCA

pca = PCA(n_components=2, random_state=42)
X2_pca = pca.fit_transform(X2.toarray() if hasattr(X2, "toarray") else X2)

plot_df = pd.DataFrame({
    "PC1": X2_pca[:, 0],
    "PC2": X2_pca[:, 1],
    "cluster": sample["cluster"]
})

plt.figure(figsize=(10, 6))
for cluster_id in sorted(plot_df["cluster"].unique()):
    cluster_data = plot_df[plot_df["cluster"] == cluster_id]
    plt.scatter(
        cluster_data["PC1"],
        cluster_data["PC2"],
        label=f"Cluster {cluster_id}",
        alpha=0.6
    )

plt.title("Q2 Customer Value Segments (PCA Visualization)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend()
plt.tight_layout()
plt.show()

# Average revenue and profit by clusters bar chart

x = np.arange(len(cluster_summary))
width = 0.35

plt.figure(figsize=(10, 6))
plt.bar(x - width / 2, cluster_summary["avg_revenue"], width, label="Average Revenue")
plt.bar(x + width / 2, cluster_summary["avg_profit"], width, label="Average Profit")
plt.title("Average Revenue and Profit by Cluster")
plt.xlabel("Cluster")
plt.ylabel("Value")
plt.xticks(x, [f"Cluster {c}" for c in cluster_summary["cluster"]])
plt.legend()
plt.tight_layout()
plt.show()

# CLuster size visualization

plt.figure(figsize=(8, 6))
plt.bar(
    [f"Cluster {c}" for c in cluster_summary["cluster"]],
    cluster_summary["transactions"]
)
plt.title("Cluster Size")
plt.xlabel("Cluster")
plt.ylabel("Number of Transactions")
plt.tight_layout()
plt.show()
