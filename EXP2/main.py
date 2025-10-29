import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("data.csv")

# Features and labels
X = data.drop("Label", axis=1)
y = data["Label"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Train SVM
svm = SVC(kernel="linear")
svm.fit(X_train, y_train)

# Predict
y_pred = svm.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# ---- Visualization ----
# Reduce dimensions to 2D with PCA for plotting
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

# Plot decision boundary
plt.figure(figsize=(8, 6))

# Plot points
for label, color in zip(["Healthy", "Diseased"], ["green", "red"]):
    plt.scatter(
        X_pca[y == label, 0], X_pca[y == label, 1], label=label, c=color, alpha=0.7
    )

plt.title("SVM Classification of Plant Health (PCA 2D Projection)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend()
plt.show()
