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
        

        X = np.asarray(X , dtype=float)    
        scores = -2 * (X @ self.centroids.T) + (self.centroids ** 2).sum(axis=1)
        return np.argmin(scores, axis=1)
           

        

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

