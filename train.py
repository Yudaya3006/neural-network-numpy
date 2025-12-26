from data_utils import load_mnist
from model import NeuralNetwork
import matplotlib.pyplot as plt
import numpy as np

X_train, X_test, y_train, y_test = load_mnist()

nn = NeuralNetwork(layer_sizes=[64, 128, 64, 10], lr=0.5)

losses = []
accs = []

for epoch in range(500):
    out = nn.forward(X_train)

    loss = -np.mean(y_train * np.log(out + 1e-8))
    losses.append(loss)

    nn.backward(X_train, y_train)

    acc = nn.accuracy(X_test, y_test)
    accs.append(acc)

    if epoch % 10 == 0:
        print(f"Epoch {epoch} | Loss={loss:.4f} | Test Acc={acc:.4f}")

plt.plot(losses)
plt.title("Loss Curve")
plt.show()

plt.plot(accs)
plt.title("Accuracy Curve")
plt.show()
