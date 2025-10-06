from sklearn.cluster import KMeans
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
import geopy.distance
import numpy as np

data = pd.read_csv('incidents_2025.csv')
incidents = data.loc[:,["latitude","longitude"]].to_numpy()
weights  = data.loc[:,["priority"]].to_numpy().flatten()
# print(incidents)
# print(weights)

# sc.KMeans.fit

kmeans = KMeans(n_clusters=10, init='k-means++', n_init=1, max_iter=300).fit(X=incidents, sample_weight=weights)
labels = kmeans.labels_
centroids = kmeans.cluster_centers_
print("Centroids: ")
print(centroids)
# Plot the original points, colored by their cluster
# plt.scatter(incidents[:, 0], incidents[:, 1], c=labels, cmap='viridis', s=50, label='Data Points')

# # Plot the centroids
# plt.scatter(centroids[:, 0], centroids[:, 1], marker='X', s=200, c='red', edgecolor='black', label='Centroids')

# # Add labels and a title
# plt.title('K-Means Clustering: Points and Centroids')
# plt.xlabel('X-coordinate')
# plt.ylabel('Y-coordinate')
# plt.legend()
# plt.grid(True)
# plt.show()
# Calculate distances from each point to closest centroid
nearest_distances = np.array([geopy.distance.distance(incidents[i], centroids[labels[i]]).m for i in range(len(incidents))])
#sorted = np.sort(nearest_distances)
#print(sorted)
nearest_distances_weighted = [nearest_distances[i]*weights[i] for i in range(len(nearest_distances))]
nearest_distances_weighted_sum = sum(nearest_distances_weighted)
average_distance = nearest_distances_weighted_sum/sum(weights)
print(average_distance)