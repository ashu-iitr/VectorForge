import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from kmeans import Kmeans

X = np.random.rand(500, 8)
km = Kmeans(n_clusters=5)
km.centroids = X[np.random.choice(500, 5, replace=False)]

new = km.assign_clusters(X)
print(new.shape)                      # (500,) aana chahiye
# print(np.array_equal(new, km.assign_clusters_old(X)))   # True