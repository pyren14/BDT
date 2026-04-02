# quantized_dt_iris_int4.py
import os
import csv
import numpy as np
from sklearn.tree import DecisionTreeClassifier, _tree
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

class StandardDecisionTree:
    def __init__(self, max_depth=16, min_samples_split=10):
        self.tree = DecisionTreeClassifier(max_depth=max_depth, min_samples_split=min_samples_split)
        self.export_int = None  # 保存量化后的树参数

    def fit(self, X, y):
        self.tree.fit(X, y)

    def export_as_4bit_integer_model(self, feature_min=0.0, feature_max=1.0, thresh_min=0.0, thresh_max=1.0):
        """把训练好的树量化到 4-bit 整数域，便于硬件推理。"""
        if not hasattr(self.tree, "tree_"):
            raise RuntimeError("Model not fitted yet.")
        sk = self.tree.tree_

        feature = sk.feature.copy()
        left    = sk.children_left.copy()
        right   = sk.children_right.copy()
        thresh  = sk.threshold.copy()

        # 阈值量化到 0..15
        thresh_q = quantize_4bit_to_int(thresh, thresh_min, thresh_max)

        # 叶子分布 -> 概率 -> 0..15
        values = sk.value.copy()  # [node_count, 1, n_classes]
        if values.ndim == 3 and values.shape[1] == 1:
            values = values[:, 0, :]  # [node_count, n_classes]
        sums = values.sum(axis=-1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            probs = np.divide(values, sums, out=np.zeros_like(values, dtype=np.float64), where=(sums != 0))
        leaf_probs_q = quantize_4bit_to_int(probs, 0.0, 1.0)

        is_leaf = (feature == _tree.TREE_UNDEFINED)
        classes = self.tree.classes_.astype(np.int64)  # 保存原始标签映射

        self.export_int = {
            "feature": feature.astype(np.int32),
            "thresh_q": thresh_q.astype(np.int16),
            "left": left.astype(np.int32),
            "right": right.astype(np.int32),
            "leaf_probs_q": leaf_probs_q.astype(np.int16),
            "is_leaf": is_leaf.astype(np.bool_),
            "classes": classes,
        }

    def predict_quantized_4bit_integer(self, X, feature_min=0.0, feature_max=1.0):
        """纯整数域推理：输入、阈值、叶子均为 0..15，整数比较、不反量化。"""
        if self.export_int is None:
            self.export_as_4bit_integer_model(feature_min, feature_max, feature_min, feature_max)

        ei = self.export_int
        feat_idx = ei["feature"]; thresh_q = ei["thresh_q"]
        left     = ei["left"];    right    = ei["right"]
        leaf_q   = ei["leaf_probs_q"];     is_leaf = ei["is_leaf"]
        classes  = ei["classes"]

        Xq = quantize_4bit_to_int(X, feature_min, feature_max)  # (n, d) -> int16
        y_pred = np.empty(Xq.shape[0], dtype=np.int64)

        for i in range(Xq.shape[0]):
            node = 0
            while not is_leaf[node]:
                f = feat_idx[node]
                node = left[node] if Xq[i, f] <= thresh_q[node] else right[node]
            cls_idx = int(np.argmax(leaf_q[node]))   # 索引 -> 原始标签
            y_pred[i] = int(classes[cls_idx])
        return y_pred


if __name__ == "__main__":
    # === 固定到脚本所在目录 ===
    current_dir = os.path.dirname(os.path.abspath(__file__))
    mat_path = os.path.join(current_dir, "MNIST_normalized.mat")
    out_csv  = os.path.join(current_dir, "results.csv")

    if not os.path.exists(mat_path):
        raise FileNotFoundError(f"未找到 {mat_path}，请将 iris_normalized.mat 放在当前目录。")

    # === 读取（键名 & 形状）===
    data = loadmat(mat_path)
    X_train = data["trainInputs"].T.astype(np.float64)    # (features, n_train) -> (n_train, features)
    y_train = data["trainLabels"].astype(np.int64).squeeze()
    X_test  = data["testInputs"].T.astype(np.float64)     # (features, n_test) -> (n_test, features)
    y_test  = data["testLabels"].astype(np.int64).squeeze()

    # ---- 用干净训练集训练一次（不加噪声）----
    std_dt = StandardDecisionTree(max_depth=16, min_samples_split=10)
    std_dt.fit(X_train, y_train)
    std_dt.export_as_4bit_integer_model(feature_min=0.0, feature_max=1.0,
                                        thresh_min=0.0,  thresh_max=1.0)

    # ---- 只在推理阶段加噪声 ----
    noise_levels = np.round(np.arange(0.0, 0.51, 0.1), 2)

    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sigma", "accuracy"])

        for sigma in noise_levels:
            # 仅对测试集加噪并裁剪到 [0,1]
            X_test_noisy = np.clip(X_test + np.random.normal(0, float(sigma), X_test.shape), 0.0, 1.0)

            # 4-bit 整数推理
            y_pred = std_dt.predict_quantized_4bit_integer(X_test_noisy, feature_min=0.0, feature_max=1.0)

            acc = accuracy_score(y_test, y_pred)
            writer.writerow([f"{sigma:.2f}", f"{acc:.6f}"])
            print(f"Sigma: {sigma:.2f}, Test Accuracy (4-bit integer, noise-on-inference): {acc:.6f}")

    print(f"结果已保存到 {out_csv}")
