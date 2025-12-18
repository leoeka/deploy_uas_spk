# kmeans.py
import random
import math

class KMeansNative:
    def __init__(self, n_clusters=3, max_iter=100):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.centroids = []

    def hitung_euclidean(self, p1, p2):
        return math.sqrt(sum((p1[i] - p2[i]) ** 2 for i in range(len(p1))))

    def fit(self, data):
        self.centroids = random.sample(data, self.n_clusters)

        for _ in range(self.max_iter):
            clusters = [[] for _ in range(self.n_clusters)]

            for point in data:
                jarak = [self.hitung_euclidean(point, c) for c in self.centroids]
                idx = jarak.index(min(jarak))
                clusters[idx].append(point)

            new_centroids = []
            for i, cluster in enumerate(clusters):
                if cluster:
                    new_centroids.append(
                        [sum(col)/len(col) for col in zip(*cluster)]
                    )
                else:
                    new_centroids.append(self.centroids[i])

            if new_centroids == self.centroids:
                break

            self.centroids = new_centroids

    def predict(self, data):
        labels = []
        for point in data:
            jarak = [self.hitung_euclidean(point, c) for c in self.centroids]
            labels.append(jarak.index(min(jarak)))
        return labels
