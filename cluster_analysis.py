import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("../data/product_sales.csv")

# Impute missing product names
mode_name = df["product_name"].mode()[0]
df["product_name"] = df["product_name"].fillna(mode_name)

# Select numerical features
numeric_cols = ["price", "cost", "units_sold", "promotion_frequency", "shelf_level", "profit"]

# Scale numerical features for K-means
scaler = StandardScaler()
X = scaler.fit_transform(df[numeric_cols])



# K-means core functions

def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2))


def initialize_centroids(X, k):
    np.random.seed(42)
    random_idxs = np.random.choice(len(X), size=k, replace=False)
    return X[random_idxs]


def assign_clusters(X, centroids):
    clusters = []
    for point in X:
        distances = [euclidean_distance(point, c) for c in centroids]
        clusters.append(np.argmin(distances))
    return np.array(clusters)


def update_centroids(X, clusters, k):
    new_centroids = []
    for i in range(k):
        cluster_points = X[clusters == i]

        if len(cluster_points) > 0:
            new_centroids.append(cluster_points.mean(axis=0))   # correct mean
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


# Run K-means for optimal k = 4

k = 4
print(f"\nRunning K-means with k = {k}...\n")

clusters, centroids = kmeans(X, k)

# Add cluster labels to original dataframe
df_clusters = df.copy()
df_clusters["cluster"] = clusters


# Compute Cluster Sizes
print("CLUSTER SIZES:")
cluster_sizes = df_clusters["cluster"].value_counts().sort_index()
print(cluster_sizes)



# Compute Cluster Feature Means
cluster_stats = df_clusters.groupby("cluster")[numeric_cols].mean()
print("\nCLUSTER STATISTICS (AVERAGES):")
print(cluster_stats)


# Save cluster stats to CSV (optional)
cluster_stats.to_csv("../results/cluster_statistics.csv", index=True)
df_clusters.to_csv("../results/data_with_clusters.csv", index=False)

print("\nCluster analysis complete. Files saved in /results/")
