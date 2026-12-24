# logistic-regression-classifier

Logistic regression - built entirely from scratch - a
probabilistic binary classifier that predicts the *probability* of
the positive class via the sigmoid function, trained by gradient
descent on the log-loss.

## Decisions worth knowing

- **The sigmoid and the log-loss gradient**: `p = sigmoid(w.x+b)`
  where `sigmoid(z) = 1/(1+exp(-z))`. Minimizing the average
  log-loss `-mean(y*log(p) + (1-y)*log(1-p))` gives a gradient with
  exactly the same shape as linear regression's MSE gradient -
  `mean((p-y)*x)` per weight, `mean(p-y)` for the bias - even
  though the two loss functions look nothing alike; sigmoid and
  log-loss are chosen together precisely so their derivatives
  cancel to this clean form.
- **A numerically stable sigmoid**: computed one way for `z >= 0`
  and an algebraically equivalent way for `z < 0`
  (`exp(z)/(1+exp(z))`), keeping every exponent's argument
  non-positive so it never overflows, whatever value gradient
  descent produces for `z`.

## Usage

```python
from logistic_regression_classifier import LogisticRegression

model = LogisticRegression(learning_rate=0.1, iterations=2000).fit(X_train, y_train)  # y in {0, 1}
model.predict_proba(X_test)   # probabilities in (0, 1)
model.predict(X_test)         # 0/1 labels, thresholded at 0.5
```

## Tests

`pytest` (8 tests, including a loss-decrease check and a
probability-direction check) plus an end-to-end demo: a customer-
churn-prediction scenario and a 15-trial randomized cluster
cross-check.

- `test_classifies_many_random_clusters_correctly` is the
  strongest available correctness check - across many random
  cluster placements, gradient descent on the log-loss must
  reliably find a boundary that perfectly separates two clusters.

## Known limitations

- No automatic feature scaling - the same practical sensitivity to
  unscaled or far-from-origin features documented in this
  mission's other gradient-based learners.
- Linear decision boundary only (the sigmoid is applied to a
  linear combination of the raw features) - cannot separate
  classes that aren't linearly separable without the caller adding
  derived (e.g. polynomial) features first.
