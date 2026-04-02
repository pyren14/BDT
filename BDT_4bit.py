# bdt_int4_sampling_vote.py
import os
import csv
import numpy as np
from scipy.stats import norm
from sklearn.metrics import accuracy_score
from scipy.io import loadmat

# ===== 4-bit 均匀量化到整数 [0..15] =====
def quantize_4bit_to_int(x, vmin=0.0, vmax=1.0):
    x = np.asarray(x, dtype=np.float64)
    levels = 16
    if vmax <= vmin:
        q = np.zeros_like(x, dtype=np.int16)
    else:
        q = np.round((x - vmin) / (vmax - vmin) * (levels - 1))
        q = np.clip(q, 0, levels - 1).astype(np.int16)
    return q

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

    # ====== INT4 单样本递归推理 ======
    def _predict_sample_int4(self, x_int, node, vmin=0.0, vmax=1.0):
        if node["type"] == "leaf":
            return node["class"]
        # 这里每次从分布中采样一个阈值，再量化
        thr_sample = node["threshold_dist"].rvs()
        thr_q = int(quantize_4bit_to_int(thr_sample, vmin, vmax))
        f = node["feature"]
        return self._predict_sample_int4(x_int, node["left"] if x_int[f] <= thr_q else node["right"], vmin, vmax)

    # ====== INT4 推理：固定 n_samples=100，采样+投票 ======
    def predict_int4(self, X, noise=0.0, n_samples=100, vmin=0.0, vmax=1.0):
        all_preds = []
        for _ in range(int(n_samples)):
            # 输入加噪声并裁剪
            Xn = X + (np.random.normal(0, float(noise), X.shape) if noise > 0 else 0.0)
            Xn = np.clip(Xn, vmin, vmax)
            # 输入量化到 0..15
            Xq = quantize_4bit_to_int(Xn, vmin, vmax).astype(np.int16)

            preds = np.empty(Xq.shape[0], dtype=np.int64)
            for i in range(Xq.shape[0]):
                preds[i] = self._predict_sample_int4(Xq[i], self.tree, vmin, vmax)
            all_preds.append(preds)

        all_preds = np.stack(all_preds, axis=0)  # (n_samples, N)
        voted = np.apply_along_axis(lambda x: np.bincount(x).argmax(), axis=0, arr=all_preds)
        return voted


if __name__ == "__main__":
    # 固定到脚本所在目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(current_dir, "MNIST_normalized.mat")
    csv_path = os.path.join(current_dir, "bdt_noise_int4.csv")

    # 载入数据
    data = loadmat(data_path)
    X_train = data['trainInputs']      # (features, n_train)
    y_train = data['trainLabels'].flatten().astype(np.int64)
    X_test  = data['testInputs']       # (features, n_test)
    y_test  = data['testLabels'].flatten().astype(np.int64)

    # 转置到 (samples, features)
    X_train = X_train.T
    X_test  = X_test.T

    # 训练（干净数据）
    bdt = BayesianDecisionTree(max_depth=16, min_samples_split=10)
    bdt.fit(X_train, y_train)

    # 固定 n_samples=100，扫描不同噪声
    noise_levels = np.round(np.arange(0.0, 0.51, 0.1), 2)
    fixed_samples = 100

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["noise", "n_samples", "accuracy"])
        for sigma in noise_levels:
            y_pred = bdt.predict_int4(X_test, noise=float(sigma), n_samples=fixed_samples, vmin=0.0, vmax=1.0)
            acc = accuracy_score(y_test, y_pred)
            writer.writerow([float(sigma), int(fixed_samples), float(acc)])
            print(f"Noise: {sigma:.2f}, n_samples: {fixed_samples}, Test Accuracy (INT4 sampled thresholds): {acc:.6f}")

    print(f"保存完成 -> {csv_path}")
