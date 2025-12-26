import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

def load_mnist():
    digits = load_digits()
    X = digits.data
    y = digits.target.reshape(-1, 1)

    # normalize
    X = X / 16.0

    # one-hot encode
    enc = OneHotEncoder(sparse_output=False)
    y_onehot = enc.fit_transform(y)

    return train_test_split(X, y_onehot, test_size=0.2, random_state=42)
