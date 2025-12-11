import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


# Load and preprocess data
df = pd.read_csv("../data/product_sales.csv")

# Impute missing product names
mode_name = df["product_name"].mode()[0]
df["product_name"] = df["product_name"].fillna(mode_name)

# Select numerical features
numeric_cols = ["price", "cost", "units_sold", "promotion_frequency", "shelf_level", "profit"]

# Standardize for K-means
scaler = StandardScaler()
X = scaler.fit_transform(df[numeric_cols])


# -------------------------------
# K-means helper functions
# -------------------------------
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
            # FIXED: Mean across rows, not columns
            new_centroids.append(cluster_points.mean(axis=0))
        else:
            # Reinitialize empty cluster centroid
            new_centroids.append(X[np.random.randint(0, len(X))])
    
    return np.array(new_centroids)


def kmeans(X, k, max_iters=100):
    centroids = initialize_centroids(X, k)

    for _ in range(max_iters):
        clusters = assign_clusters(X, centroids)
        new_centroids = update_centroids(X, clusters, k)

        # Stop when converged
        if np.allclose(centroids, new_centroids):
            break

        centroids = new_centroids
    
    return clusters, centroids


def compute_wcss(X, clusters, centroids):
    wcss = 0
    for i in range(len(X)):
        centroid = centroids[clusters[i]]
        wcss += euclidean_distance(X[i], centroid) ** 2
    return wcss



# Run elbow method
wcss_values = []

for k in range(2, 9):
    clusters, centroids = kmeans(X, k)
    wcss = compute_wcss(X, clusters, centroids)
    wcss_values.append(wcss)
    print(f"k = {k}, WCSS = {wcss}")
