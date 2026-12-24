"""Logistic regression - built from scratch - a probabilistic
binary classifier: instead of predicting a class directly, it
predicts the *probability* of the positive class via the sigmoid
function, trained by gradient descent on the log-loss.

## The sigmoid and the log-loss gradient

`sigmoid(z) = 1 / (1 + exp(-z))` squashes any real number into
`(0, 1)`, read as a probability. The model predicts
`p = sigmoid(w.x + b)`, and training minimizes the average
log-loss `-mean(y*log(p) + (1-y)*log(1-p))` over labels `y` in
`{0, 1}`. Differentiating that loss with respect to the weights
gives a gradient with exactly the same *shape* as ordinary linear
regression's MSE gradient - `mean((p - y) * x)` for each weight,
`mean(p - y)` for the bias - even though the loss function itself
looks nothing like MSE; the sigmoid and the log-loss were chosen
together precisely so their derivatives cancel out to this clean
form.

## A numerically stable sigmoid

`exp(-z)` overflows for very negative `z`, and `exp(z)` for very
positive `z`, in naive implementations. Computing the sigmoid one
way for `z >= 0` and an algebraically equivalent way for `z < 0`
(`exp(z) / (1 + exp(z))`) keeps every exponent's argument
non-positive, avoiding overflow for any input the gradient descent
loop might produce.
"""

from __future__ import annotations

import math

__all__ = ["LogisticRegression"]


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


class LogisticRegression:
    def __init__(self, learning_rate: float = 0.1, iterations: int = 1000):
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.weights: list = []
        self.bias: float = 0.0
        self.loss_history: list = []

    def fit(self, X: list, y: list) -> "LogisticRegression":
        if len(X) != len(y):
            raise ValueError("X and y must have the same number of rows")
        if not X:
            raise ValueError("cannot fit on an empty dataset")
        if any(label not in (0, 1) for label in y):
            raise ValueError("labels must be 0 or 1")

        n_samples = len(X)
        n_features = len(X[0])
        self.weights = [0.0] * n_features
        self.bias = 0.0
        self.loss_history = []

        for _iteration in range(self.iterations):
            predictions = [_sigmoid(sum(w * xi for w, xi in zip(self.weights, row)) + self.bias) for row in X]

            grad_w = [0.0] * n_features
            grad_b = 0.0
            total_loss = 0.0
            for row, label, p in zip(X, y, predictions):
                error = p - label
                for j in range(n_features):
                    grad_w[j] += error * row[j]
                grad_b += error

                epsilon = 1e-15
                clipped_p = min(max(p, epsilon), 1 - epsilon)
                total_loss += -(label * math.log(clipped_p) + (1 - label) * math.log(1 - clipped_p))

            for j in range(n_features):
                self.weights[j] -= self.learning_rate * grad_w[j] / n_samples
            self.bias -= self.learning_rate * grad_b / n_samples
            self.loss_history.append(total_loss / n_samples)

        return self

    def predict_proba(self, X: list) -> list:
        return [_sigmoid(sum(w * xi for w, xi in zip(self.weights, row)) + self.bias) for row in X]

    def predict(self, X: list) -> list:
        return [1 if p >= 0.5 else 0 for p in self.predict_proba(X)]
