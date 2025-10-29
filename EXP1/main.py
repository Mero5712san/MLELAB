import pandas as pd
import matplotlib.pyplot as plt

# Load CSV file
data = pd.read_csv("data.csv")

# Extract features and labels
X = data.iloc[:, :-1].values
y = data.iloc[:, -1].values
feature_names = data.columns[:-1]


# Find-S Algorithm
def find_s(X, y, target="Mobile"):
    hypothesis = ["0"] * len(X[0])

    for i, val in enumerate(y):
        if val == target:  # Only look at positive examples
            if hypothesis == ["0"] * len(X[0]):
                hypothesis = list(X[i])
            else:
                for j in range(len(hypothesis)):
                    if hypothesis[j] != X[i][j]:
                        hypothesis[j] = "?"
    return hypothesis


# Run the algorithm
hyp_mobile = find_s(X, y, target="Mobile")
hyp_laptop = find_s(X, y, target="Laptop")

print("Final Hypothesis for Mobile buyers:", hyp_mobile)
print("Final Hypothesis for Laptop buyers:", hyp_laptop)


# ---- Visualization ----
def visualize_hypothesis(hypothesis, target):
    plt.figure(figsize=(8, 4))
    colors = ["lightgreen" if h != "?" else "lightcoral" for h in hypothesis]
    plt.bar(feature_names, [1] * len(hypothesis), color=colors)
    for i, h in enumerate(hypothesis):
        plt.text(i, 1.02, h, ha="center", fontsize=10, fontweight="bold")
    plt.title(f"Find-S Hypothesis for {target}")
    plt.ylim(0, 1.2)
    plt.show()


# Visualize hypotheses
visualize_hypothesis(hyp_mobile, "Mobile")
visualize_hypothesis(hyp_laptop, "Laptop")
