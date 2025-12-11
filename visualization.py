import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler


df = pd.read_csv("../data/product_sales.csv")

# Impute missing names
df["product_name"] = df["product_name"].fillna(df["product_name"].mode()[0])

numeric_cols = ["price", "cost", "units_sold", "promotion_frequency", "shelf_level", "profit"]

scaler = StandardScaler()
X = scaler.fit_transform(df[numeric_cols])


# K-means functions 

def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2))

def initialize_centroids(X, k):
    np.random.seed(42)
    idxs = np.random.choice(len(X), size=k, replace=False)
    return X[idxs]

def assign_clusters(X, centroids):
    clusters = []
    for point in X:
        distances = [euclidean_distance(point, c) for c in centroids]
        clusters.append(np.argmin(distances))
    return np.array(clusters)

def update_centroids(X, clusters, k):
    new_centroids = []
    for i in range(k):
        pts = X[clusters == i]
        if len(pts) > 0:
            new_centroids.append(pts.mean(axis=0))
        else:
            new_centroids.append(X[np.random.randint(0, len(X))])
    return np.array(new_centroids)

def kmeans(X, k, max_iters=100):
    centroids = initialize_centroids(X, k)
    for _ in range(max_iters):
        clusters = assign_clusters(X, centroids)
        new_centroids = update_centroids(X, clusters, k)
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids
    return clusters, centroids

def compute_wcss(X, clusters, centroids):
    wcss = 0
    for i in range(len(X)):
        wcss += euclidean_distance(X[i], centroids[clusters[i]])**2
    return wcss



# ELBOW CURVE

wcss_vals = []
k_values = range(2, 9)

for k in k_values:
    clusters, centroids = kmeans(X, k)
    wcss_vals.append(compute_wcss(X, clusters, centroids))

plt.figure(figsize=(8, 5))
plt.plot(k_values, wcss_vals, marker='o')
plt.title("Elbow Curve: K vs WCSS")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("WCSS")
plt.grid(True)
plt.savefig("../results/elbow_curve.png", dpi=300)
plt.close()



# CLUSTER SCATTER PLOT (price vs units_sold)

k = 4
clusters, centroids = kmeans(X, k)

df["cluster"] = clusters

plt.figure(figsize=(8, 6))
scatter = plt.scatter(
    df["price"], 
    df["units_sold"], 
    c=df["cluster"], 
    cmap="viridis"
)

plt.colorbar(scatter, label="Cluster")
plt.title("K-means Clusters (Price vs Units Sold)")
plt.xlabel("Price")
plt.ylabel("Units Sold")

# Optional: plot centroids in original feature scale
centroids_original = scaler.inverse_transform(centroids)
plt.scatter(
    centroids_original[:, numeric_cols.index("price")],
    centroids_original[:, numeric_cols.index("units_sold")],
    c="red", 
    s=200, 
    marker="X",
    label="Centroids"
)

plt.legend()
plt.savefig("../results/cluster_scatter.png", dpi=300)
plt.close()

print("Visualization complete. Plots saved in /results/")
