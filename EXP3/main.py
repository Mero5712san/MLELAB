import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from scipy.stats import mode
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.datasets import load_iris

iris = load_iris()
x = iris.data 
y = iris.target 

scalar = StandardScaler()
xscale = scalar.fit_transform(x)

pca = PCA(n_components=2)
xpca = pca.fit_transform(xscale)


def map_clusters(actual, predicted):
    new = np.zeros_like(predicted)
    for cluster in np.unique(predicted):
        mask = predicted == cluster
        values = np.array(actual[mask])
        mode_result = mode(values, keepdims=True)
        new[mask] = mode_result.mode[0]
    return new


kmean = KMeans(n_clusters=3, random_state=42, n_init=10)
kpred = kmean.fit_predict(xscale)
klab = map_clusters(y, kpred)

gmm = GaussianMixture(n_components=3, random_state=42)
gpred = gmm.fit_predict(xscale)
glab = map_clusters(y, gpred)

print("KMeans \nAccuracy : ", accuracy_score(y, klab) * 100)
print("Confusion Matrix : \n", confusion_matrix(y, klab))

print("\nGMM \nAccuracy : ", accuracy_score(y, glab) * 100)
print("Confusion Matrix : \n", confusion_matrix(y, glab))

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.title("KMeans Clustering")
plt.scatter(xpca[:, 0], xpca[:, 1], c=kpred, cmap="viridis", s=100, edgecolor="k")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")

plt.subplot(1, 2, 2)
plt.title("Gaussian Mixture Model Clustering")
plt.scatter(xpca[:, 0], xpca[:, 1], c=gpred, cmap="viridis", s=100, edgecolor="k")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")

plt.show()
