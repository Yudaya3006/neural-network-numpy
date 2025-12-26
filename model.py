import numpy as np

def relu(x):
    return np.maximum(0, x)

def relu_deriv(x):
    return (x > 0).astype(float)

class NeuralNetwork:
    def __init__(self, layer_sizes, lr=0.1):
        self.lr = lr
        
        # He initialization
        self.W1 = np.random.randn(layer_sizes[0], layer_sizes[1]) * np.sqrt(2 / layer_sizes[0])
        self.b1 = np.zeros((1, layer_sizes[1]))

        self.W2 = np.random.randn(layer_sizes[1], layer_sizes[2]) * np.sqrt(2 / layer_sizes[1])
        self.b2 = np.zeros((1, layer_sizes[2]))

        self.W3 = np.random.randn(layer_sizes[2], layer_sizes[3]) * np.sqrt(1 / layer_sizes[2])
        self.b3 = np.zeros((1, layer_sizes[3]))

    def forward(self, X):
        self.Z1 = X @ self.W1 + self.b1
        self.A1 = relu(self.Z1)

        self.Z2 = self.A1 @ self.W2 + self.b2
        self.A2 = relu(self.Z2)

        self.Z3 = self.A2 @ self.W3 + self.b3
        
        # numerically stable softmax
        shift = self.Z3 - np.max(self.Z3, axis=1, keepdims=True)
        exp = np.exp(shift)
        self.A3 = exp / np.sum(exp, axis=1, keepdims=True)

        return self.A3

    def backward(self, X, y):
        m = len(X)

        dZ3 = self.A3 - y
        dW3 = (self.A2.T @ dZ3) / m
        db3 = np.sum(dZ3, axis=0, keepdims=True) / m

        dA2 = dZ3 @ self.W3.T
        dZ2 = dA2 * relu_deriv(self.Z2)
        dW2 = (self.A1.T @ dZ2) / m
        db2 = np.sum(dZ2, axis=0, keepdims=True) / m

        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * relu_deriv(self.Z1)
        dW1 = (X.T @ dZ1) / m
        db1 = np.sum(dZ1, axis=0, keepdims=True) / m

        self.W3 -= self.lr * dW3
        self.b3 -= self.lr * db3
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    def accuracy(self, X, y):
        preds = np.argmax(self.forward(X), axis=1)
        truth = np.argmax(y, axis=1)
        return np.mean(preds == truth)
