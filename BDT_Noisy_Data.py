import os
import csv
import numpy as np
from scipy.stats import norm
from sklearn.metrics import accuracy_score
from scipy.io import loadmat


class BayesianDecisionTree:
    def __init__(self, max_depth=16, min_samples_split=10):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None

    def _calculate_gini(self, y):
        m = len(y)
        if m == 0:
            return 0
        class_counts = np.bincount(y)
        probabilities = class_counts / m
        return 1 - np.sum(probabilities**2)

    def _calculate_weights(self, y, gini_left, gini_right, left_mask, right_mask):
        m_left = np.sum(left_mask)
        m_right = np.sum(right_mask)
        total = m_left + m_right
        gini_reduction = self._calculate_gini(y) - (
            (m_left / total) * gini_left + (m_right / total) * gini_right
        )
        return gini_reduction

    def _split(self, X, y):
        n_samples, n_features = X.shape
        best_feature = None
        best_threshold = None
        best_params = None
        max_weight = float("-inf")

        for feature in range(n_features):
            thresholds = np.unique(X[:, feature])
            weights = []
            valid_thresholds = []

            for threshold in thresholds:
                left_mask = X[:, feature] <= threshold
                right_mask = ~left_mask

                if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
                    continue

                gini_left = self._calculate_gini(y[left_mask])
                gini_right = self._calculate_gini(y[right_mask])
                weight = self._calculate_weights(y, gini_left, gini_right, left_mask, right_mask)

                weights.append(weight)
                valid_thresholds.append(threshold)

            if len(weights) > 0:
                weights = np.array(weights)
                weights = np.maximum(weights, 0)
                total_weight = np.sum(weights)

                valid_thresholds = np.array(valid_thresholds)
                if total_weight > 0:
                    probabilities = weights / total_weight
                    mean = np.sum(probabilities * valid_thresholds)
                    variance = np.sum(probabilities * (valid_thresholds - mean) ** 2)
                    std_dev = np.sqrt(variance)
                else:
                    mean = np.mean(valid_thresholds)
                    std_dev = np.std(valid_thresholds)

                if np.max(weights) > max_weight:
                    max_weight = np.max(weights)
                    best_feature = feature
                    best_threshold = mean
                    best_params = (mean, std_dev)

        return best_feature, best_threshold, best_params

    def _build_tree(self, X, y, depth):
        if (
            depth >= self.max_depth
            or len(y) < self.min_samples_split
            or len(np.unique(y)) == 1
        ):
            return {"type": "leaf", "class": np.bincount(y).argmax()}

        feature, threshold, params = self._split(X, y)
        if feature is None:
            return {"type": "leaf", "class": np.bincount(y).argmax()}

        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask

        return {
            "type": "node",
            "feature": feature,
            "threshold_dist": norm(loc=params[0], scale=params[1] if params[1] > 0 else 1e-6),
            "left": self._build_tree(X[left_mask], y[left_mask], depth + 1),
            "right": self._build_tree(X[right_mask], y[right_mask], depth + 1),
        }

    def fit(self, X, y):
        self.tree = self._build_tree(X, y, depth=0)

    def _predict_sample(self, x, node):
        if node["type"] == "leaf":
            return node["class"]

        threshold = node["threshold_dist"].mean()  # Use the mean of the threshold distribution
        if x[node["feature"]] <= threshold:
            return self._predict_sample(x, node["left"])
        else:
            return self._predict_sample(x, node["right"])

    def predict(self, X, n_samples=10, noise=0):
        predictions = []
        for _ in range(n_samples):
            X_noisy = X + np.random.normal(0, noise, X.shape)  # Add noise to dataset
            X_noisy = np.clip(X_noisy, 0, 1)  # Ensure values remain in valid range
            sample_preds = [self._predict_sample(x, self.tree) for x in X_noisy]
            predictions.append(sample_preds)
        predictions = np.array(predictions)
        return np.apply_along_axis(lambda x: np.bincount(x).argmax(), axis=0, arr=predictions)


if __name__ == "__main__":
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(current_dir, "MNIST_normalized.mat")
    csv_path = os.path.join(current_dir, "bdt_noise_sampling_sweep.csv")

    # Load dataset
    data = loadmat(data_path)

    # Extract data
    X_train = data['trainInputs']      # e.g. (features, n_train)
    y_train = data['trainLabels'].flatten().astype(np.int64)
    X_test  = data['testInputs']       # e.g. (features, n_test)
    y_test  = data['testLabels'].flatten().astype(np.int64)

    # (features, samples) -> (samples, features)
    X_train = X_train.T
    X_test  = X_test.T

    # Train Bayesian Decision Tree
    bdt = BayesianDecisionTree(max_depth=16, min_samples_split=10)
    bdt.fit(X_train, y_train)

    # noise 0.0~0.5；n_samples 10~100
    noise_levels = np.round(np.arange(0.0, 0.51, 0.1), 2)
    sample_counts = list(range(10, 101, 10))

    
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["noise", "n_samples", "accuracy"])

        
        for sigma in noise_levels:
            for n_s in sample_counts:
                y_pred = bdt.predict(X_test, n_samples=n_s, noise=float(sigma))
                acc = accuracy_score(y_test, y_pred)
                writer.writerow([float(sigma), int(n_s), float(acc)])
                print(f"Noise: {sigma:.2f}, n_samples: {n_s}, Test Accuracy: {acc:.6f}")

    print(f"save complete -> {csv_path}")
