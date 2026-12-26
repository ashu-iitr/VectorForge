import random
import numpy as np
import matplotlib.pyplot as plt


class Kmeans:

    def __init__(self , n_clusters = 2 , max_iters = 100):
        self.n_clusters = n_clusters
        self.max_iters = max_iters
        self.centroids = None

    def fit_predict(self,X):

        random_index = random.sample(range(X.shape[0]),self.n_clusters)
        self.centroids = X[random_index]

        for i in range(self.max_iters):
           
            cluster_group = self.assign_clusters(X)
            old_centroids = self.centroids
            self.centroids = self.move_centroid(X , cluster_group)

            #check finish
            if (old_centroids == self.centroids).all():
                break

        cluster_group = self.assign_clusters(X) 
        return cluster_group
    

    def assign_clusters(self,X):
        cluster_group = []
        distances = []

        for row in X:
            for centroid in self.centroids:
                distances.append(np.dot(row-centroid,row-centroid))
            min_distance = min(distances)
            index_position = distances.index(min_distance)
            cluster_group.append(index_position)
            distances.clear()

        return np.array(cluster_group)

    def move_centroid(self, X, cluster_group):

        new_centroids = []

        for cluster_id in range(self.n_clusters):

            if np.any(cluster_group == cluster_id):

                new_centroid = X[cluster_group == cluster_id].mean(axis=0)

            else:
                new_centroid = self.centroids[cluster_id]

            new_centroids.append(new_centroid)

        return np.array(new_centroids)
        
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal([0, 0], 0.5, (50, 2)),
                   rng.normal([10, 10], 0.5, (50, 2)),
                   rng.normal([0, 10], 0.5, (50, 2))])
    labels = Kmeans(n_clusters=3, max_iters=100).fit_predict(X)

    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title("K-Means Clustering")
    plt.show()