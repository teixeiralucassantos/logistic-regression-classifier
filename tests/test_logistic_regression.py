import random

import pytest

from logistic_regression_classifier import LogisticRegression


class TestFitValidation:
    def test_rejects_an_empty_dataset(self):
        with pytest.raises(ValueError):
            LogisticRegression().fit([], [])

    def test_rejects_mismatched_x_and_y_lengths(self):
        with pytest.raises(ValueError):
            LogisticRegression().fit([[1], [2]], [1])

    def test_rejects_labels_that_are_not_zero_or_one(self):
        with pytest.raises(ValueError):
            LogisticRegression().fit([[1], [2]], [2, 1])


class TestBasicClassification:
    def test_classifies_a_simple_one_dimensional_dataset(self):
        X = [[-3], [-2], [-1], [1], [2], [3]]
        y = [0, 0, 0, 1, 1, 1]
        model = LogisticRegression(learning_rate=0.5, iterations=2000).fit(X, y)
        assert model.predict(X) == y

    def test_loss_decreases_from_start_to_end_of_training(self):
        X = [[-3], [-2], [-1], [1], [2], [3]]
        y = [0, 0, 0, 1, 1, 1]
        model = LogisticRegression(learning_rate=0.5, iterations=2000).fit(X, y)
        assert model.loss_history[-1] < model.loss_history[0]

    def test_predicted_probabilities_point_the_right_direction(self):
        X = [[-3], [-2], [-1], [1], [2], [3]]
        y = [0, 0, 0, 1, 1, 1]
        model = LogisticRegression(learning_rate=0.5, iterations=2000).fit(X, y)
        proba = model.predict_proba([[10], [-10]])
        assert proba[0] > 0.9
        assert proba[1] < 0.1

    def test_predict_proba_values_are_valid_probabilities(self):
        X = [[-3], [-2], [-1], [1], [2], [3]]
        y = [0, 0, 0, 1, 1, 1]
        model = LogisticRegression(learning_rate=0.5, iterations=500).fit(X, y)
        assert all(0 <= p <= 1 for p in model.predict_proba(X))


class TestRandomStressOnWellSeparatedClusters:
    def test_classifies_many_random_clusters_correctly(self):
        """The core correctness property: gradient descent on the
        log-loss must reliably find a boundary that perfectly
        separates two well-separated clusters, across many random
        cluster placements."""
        rng = random.Random(0)
        for _trial in range(15):
            cx, cy = rng.uniform(-50, 50), rng.uniform(-50, 50)
            dx, dy = rng.uniform(-50, 50), rng.uniform(-50, 50)
            while (dx - cx) ** 2 + (dy - cy) ** 2 < 900:
                dx, dy = rng.uniform(-50, 50), rng.uniform(-50, 50)

            X_train, y_train = [], []
            for _ in range(20):
                X_train.append([cx + rng.uniform(-3, 3), cy + rng.uniform(-3, 3)])
                y_train.append(0)
                X_train.append([dx + rng.uniform(-3, 3), dy + rng.uniform(-3, 3)])
                y_train.append(1)

            model = LogisticRegression(learning_rate=0.01, iterations=2000).fit(X_train, y_train)
            assert model.predict(X_train) == y_train
