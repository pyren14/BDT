import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from scipy.io import loadmat


# 普通决策树模型
class StandardDecisionTree:
    def __init__(self, max_depth=16, min_samples_split=10):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = DecisionTreeClassifier(max_depth=self.max_depth, min_samples_split=self.min_samples_split)

    def fit(self, X, y):
        self.tree.fit(X, y)

    def predict(self, X):
        return self.tree.predict(X)


if __name__ == "__main__":
    # Load dataset
    data = loadmat("MNIST_normalized.mat")

    # Extract data
    X_train = data['trainInputs']  # Shape: (129, 9737)
    y_train = data['trainLabels'].flatten().astype(np.int64)  # Flatten and convert to int64
    X_test = data['testInputs']  # Shape: (129, 4173)
    y_test = data['testLabels'].flatten().astype(np.int64)  # Flatten and convert to int64

    # Transpose data: inputs are (features, samples), but should be (samples, features)
    X_train = X_train.T  # Shape: (9737, 129)
    X_test = X_test.T  # Shape: (4173, 129)

    # Train Standard Decision Tree
    std_dt = StandardDecisionTree(max_depth=16, min_samples_split=10)

    # Evaluate accuracy for different noise levels
    accuracies = []
    for sigma in np.arange(0, 0.31, 0.05):
        # add noise to dataset
        X_train_noisy = X_train + np.random.normal(0, sigma, X_train.shape)  # Add noise to dataset
        X_test_noisy = X_test + np.random.normal(0, sigma, X_test.shape)  # Add noise to dataset

        # Clip values to ensure they stay in the valid range
        X_train_noisy = np.clip(X_train_noisy, 0, 1)
        X_test_noisy = np.clip(X_test_noisy, 0, 1)

        # Train the decision tree on noisy data
        std_dt.fit(X_train_noisy, y_train)

        # Predict on noisy test set
        y_pred = std_dt.predict(X_test_noisy)

        # Calculate accuracy
        accuracy = accuracy_score(y_test, y_pred)
        accuracies.append(accuracy)
        print(f"Sigma: {sigma:.2f}, Test Accuracy: {accuracy:.4f}")

    print("Accuracies:", accuracies)
