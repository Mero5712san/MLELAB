import numpy as np
import matplotlib.pyplot as plt

data = np.loadtxt("xor.csv", delimiter=",", skiprows=1)
X = data[:, 0:2]
y = data[:, 2].reshape(-1, 1)


def sigma(x):
    return 1 / (1 + np.exp(-x))


def sigmadir(x):
    return x * (1 - x)


np.random.seed(1)
w1 = np.random.randn(2, 3)
w2 = np.random.randn(3, 1)
b1 = np.zeros((1, 3))
b2 = np.zeros((1, 1))

lr = 0.1

loss = []
acc = []

for i in range(10000):
    h = sigma(np.dot(X, w1) + b1)
    o = sigma(np.dot(h, w2) + b2)

    err = y - o
    l = np.mean(np.abs(err))
    loss.append(l)

    pred = (o > 0.5).astype(int)
    a = np.mean(pred == y)
    acc.append(a)

    out = err * sigmadir(o)
    hide = np.dot(out, w2.T) * sigmadir(h)

    w2 += np.dot(h.T, out) * lr
    b2 += np.sum(out, axis=0, keepdims=True) * lr
    w1 += np.dot(X.T, hide) * lr
    b1 += np.sum(hide, axis=0, keepdims=True) * lr

    if i % 1000 == 0:
        print(f"Loss at {i} iterations: {l}")

print("Prdedicted values : ", np.round(o, 2))
print("Predicted Class : ", (o > 0.5).astype(int))
print("Actuall Class : ", y.astype(int))
print(f"Accuraccy :  {np.mean(pred == y) * 100:.2f} %")


plt.figure(figsize=(10, 6))
plt.plot(loss)
plt.yscale("log")
plt.title("Loss over iterations")
plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.grid(True)
plt.show()

plt.figure(figsize=(10, 6))
plt.plot(acc)
plt.yscale("log")
plt.title("accuracy over iterations")
plt.xlabel("Iterations")
plt.ylabel("Accuracy")
plt.grid(True)
plt.show()
