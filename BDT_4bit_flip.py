# bdt_int4_fault_injection_transient.py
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
    def __init__(self, max_depth=16, min_samples_split=10, vmin=0.0, vmax=1.0):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.vmin = vmin
        self.vmax = vmax
        self.tree = None
        self._node_id = 0
        self.internal_node_ids = []

    @staticmethod
    def _to_2d(X):
        X = np.asarray(X)
        return X if X.ndim == 2 else X.reshape(X.shape[0], -1)

    def _next_id(self):
        nid = self._node_id
        self._node_id += 1
        return nid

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
        X = self._to_2d(X)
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
                weights = np.maximum(np.array(weights), 0)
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
        X = self._to_2d(X)
        if (
            depth >= self.max_depth
            or len(y) < self.min_samples_split
            or len(np.unique(y)) == 1
        ):
            return {"type": "leaf", "class": np.bincount(y).argmax(), "id": self._next_id()}

        feature, threshold, params = self._split(X, y)
        if feature is None:
            return {"type": "leaf", "class": np.bincount(y).argmax(), "id": self._next_id()}

        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask

        node = {
            "type": "node",
            "id": self._next_id(),
            "feature": feature,
            "threshold_dist": norm(loc=params[0], scale=params[1] if params[1] > 0 else 1e-6),
            "left": self._build_tree(X[left_mask], y[left_mask], depth + 1),
            "right": self._build_tree(X[right_mask], y[right_mask], depth + 1),
        }
        self.internal_node_ids.append(node["id"])
        return node

    def fit(self, X, y):
        self._node_id = 0
        self.internal_node_ids = []
        X2 = self._to_2d(X)
        self.tree = self._build_tree(X2, y, depth=0)

    # ===== INT4 单样本递归推理（瞬时故障；位在使用时随机）=====
    def _predict_sample_int4_transient(self, x_int, node, chosen_nodes, rng):
        """
        chosen_nodes: set of node ids selected to flip in THIS sampling run.
        对于 chosen 中的每个节点：在“原始量化阈值” thr_q 的基础上，现场随机选一个 bit (0..3) 翻转一次。
        """
        if node["type"] == "leaf":
            return node["class"]

        # 采样阈值 -> 量化到 0..15（原始量化值）
        thr_sample = node["threshold_dist"].rvs()
        thr_q = int(quantize_4bit_to_int(thr_sample, self.vmin, self.vmax))

        # 若该节点被选中，在 thr_q 基础上“临时”随机翻转 1 bit
        if node["id"] in chosen_nodes:
            bit = int(rng.integers(0, 4))  # 0..3
            thr_q = thr_q ^ (1 << bit)     # 不会越界，仍在 0..15

        f = node["feature"]
        return self._predict_sample_int4_transient(
            x_int,
            node["left"] if x_int[f] <= thr_q else node["right"],
            chosen_nodes,
            rng
        )

    def predict_int4_with_transient_faults(self, X, error_rate=0.0, n_samples=100, seed=None):
        """
        瞬时故障：每一次采样都会重新随机选择约 error_rate 百分比的内部节点；
        对这些节点，在“该次采样中每次使用阈值时”都基于原始量化值随机翻转 1 bit（位号每次现抽，不沿用）。
        输入无噪声；n_samples 次之后多数投票。
        """
        rng = np.random.default_rng(seed)
        X2 = self._to_2d(X)
        Xq = quantize_4bit_to_int(X2, self.vmin, self.vmax).astype(np.int16)  # 输入固定量化

        internal = self.internal_node_ids
        num_internal = len(internal)
        k = int(round(error_rate * num_internal))  # 每次采样翻转的节点数

        all_preds = []
        for _ in range(int(n_samples)):
            # 本次采样：随机选择将发生翻转的内部节点集合（集合只决定“是否翻转”，位在用时随机）
            chosen = set(rng.choice(internal, size=min(k, num_internal), replace=False)) if k > 0 and num_internal > 0 else set()

            preds = np.empty(Xq.shape[0], dtype=np.int64)
            for i in range(Xq.shape[0]):
                preds[i] = self._predict_sample_int4_transient(Xq[i], self.tree, chosen, rng)
            all_preds.append(preds)

        all_preds = np.stack(all_preds, axis=0)  # (n_samples, N)
        voted = np.apply_along_axis(lambda x: np.bincount(x).argmax(), axis=0, arr=all_preds)
        return voted


# ================= 主程序（保持读取与转置不变） =================
if __name__ == "__main__":
    # 固定到脚本所在目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(current_dir, "MNIST_normalized.mat")
    csv_path  = os.path.join(current_dir, "bdt_int4_flip.csv")

    data = loadmat(data_path)
    X_train = data["trainInputs"]      # (features, n_train)
    y_train = data["trainLabels"].flatten().astype(np.int64)
    X_test  = data["testInputs"]       # (features, n_test)
    y_test  = data["testLabels"].flatten().astype(np.int64)

    # (features, samples) -> (samples, features)
    X_train = X_train.T
    X_test  = X_test.T

    # 训练（无输入噪声）
    bdt = BayesianDecisionTree(max_depth=16, min_samples_split=10, vmin=0.0, vmax=1.0)
    bdt.fit(X_train, y_train)

    # 扫描 error rate：0%..10%，步长 1%，每个 error rate 用 n_samples=100 次采样 + 投票
    error_rates = [i / 10.0 for i in range(0, 6)]  # [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    fixed_samples = 100

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["error_rate", "n_samples", "accuracy"])
        for er in error_rates:
            y_pred = bdt.predict_int4_with_transient_faults(X_test, error_rate=er, n_samples=fixed_samples)
            acc = accuracy_score(y_test, y_pred)
            writer.writerow([er, fixed_samples, float(acc)])
            print(f"Error rate: {er*100:>4.0f}%, n_samples: {fixed_samples}, Accuracy: {acc:.6f}")

    print(f"保存完成 -> {csv_path}")
