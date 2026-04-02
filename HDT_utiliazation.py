# plain_dt_mnist_paths.py
import os
import numpy as np
from sklearn.tree import DecisionTreeClassifier, _tree
from scipy.io import loadmat

def extract_paths(tree_):
    """
    Return a list of paths; each path is a list of node indices from root to leaf (inclusive).
    """
    children_left = tree_.children_left
    children_right = tree_.children_right

    paths = []
    stack = [(0, [0])]  # (node_id, path_so_far)

    while stack:
        node, path = stack.pop()
        left = children_left[node]
        right = children_right[node]
        if left == _tree.TREE_LEAF and right == _tree.TREE_LEAF:
            paths.append(path)
        else:
            if right != _tree.TREE_LEAF:
                stack.append((right, path + [right]))
            if left != _tree.TREE_LEAF:
                stack.append((left, path + [left]))
    return paths

def map_paths_to_matrix(paths, M):
    """
    Given paths (list of lists of node ids) and M (#levels), build MxN matrix:
    - rows: levels [0..M-1]
    - cols: paths [0..N-1]
    Cell value = node id at that level along that path, or -1 if no node at that level.
    """
    N = len(paths)
    mat = np.full((M, N), -1, dtype=np.int32)
    for j, p in enumerate(paths):
        L = min(len(p), M)  # len(p) should be <= M by construction, but guard anyway
        mat[:L, j] = np.array(p[:L], dtype=np.int32)
    return mat

def utilization_rate(matrix):
    """
    Utilization = fraction of non -1 entries.
    """
    total = matrix.size
    used = np.count_nonzero(matrix != -1)
    return used / total if total > 0 else 0.0

if __name__ == "__main__":
    # === Fixed to script directory ===
    current_dir = os.path.dirname(os.path.abspath(__file__))
    mat_path = os.path.join(current_dir, "MNIST_normalized.mat")
    out_npy  = os.path.join(current_dir, "tree_path_matrix.npy")

    if not os.path.exists(mat_path):
        raise FileNotFoundError(f"未找到 {mat_path}，请将 MNIST_normalized.mat 放在当前目录。")

    # === Load data (keys & shapes) ===
    data = loadmat(mat_path)
    X_train = data["trainInputs"].T.astype(np.float64)    # (features, n_train) -> (n_train, features)
    y_train = data["trainLabels"].astype(np.int64).squeeze()
    X_test  = data["testInputs"].T.astype(np.float64)     # (features, n_test) -> (n_test, features)
    y_test  = data["testLabels"].astype(np.int64).squeeze()

    # ---- Train a plain decision tree (NO noise, NO quantization) ----
    # Limit the depth to 12 as requested.
    clf = DecisionTreeClassifier(max_depth=16, min_samples_split=10, random_state=0)
    clf.fit(X_train, y_train)

    # ---- Build MxN mapping ----
    skt = clf.tree_
    # sklearn's 'max_depth' here is the maximum depth (root depth=0). Levels = max_depth + 1
    max_depth_reached = skt.max_depth
    M = max_depth_reached + 1
    paths = extract_paths(skt)
    N = len(paths)

    matrix = map_paths_to_matrix(paths, M)
    util = utilization_rate(matrix)

    # Save the matrix (optional)
    np.save(out_npy, matrix)

    # Report
    print(f"Tree depth (levels M): {M}  (max_depth={max_depth_reached})")
    print(f"Number of paths (N): {N}")
    print(f"Array shape: {matrix.shape}")
    print(f"Utilization rate: {util:.6f}")
    print(f"Path matrix saved to: {out_npy}")
