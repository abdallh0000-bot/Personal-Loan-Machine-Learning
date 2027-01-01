"""Personal Loan Acceptance project: course methods implemented with NumPy."""

import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_PATH = os.path.join("data", "Bank_Personal_Loan_Modelling.csv")
OUTPUT_DIR = "outputs"
RANDOM_SEED = 42
TARGET = "Personal Loan"
FEATURES = [
    "Age", "Experience", "Income", "Family", "CCAvg", "Education",
    "Mortgage", "Securities Account", "CD Account", "Online", "CreditCard"
]
NUMERIC_FEATURES = ["Age", "Experience", "Income", "Family", "CCAvg", "Mortgage"]
NUMERIC_INDICES = [FEATURES.index(name) for name in NUMERIC_FEATURES]

os.makedirs(OUTPUT_DIR, exist_ok=True)


def sigmoid(z):
    z = np.clip(z, -35, 35)
    return 1.0 / (1.0 + np.exp(-z))


def stratified_train_test_indices(y, test_fraction=0.20, seed=RANDOM_SEED):
    """Create an 80/20 stratified split without using test data for fitting."""
    rng = np.random.default_rng(seed)
    train_parts, test_parts = [], []
    for label in np.unique(y):
        indices = np.where(y == label)[0]
        indices = rng.permutation(indices)
        n_test = int(round(len(indices) * test_fraction))
        test_parts.append(indices[:n_test])
        train_parts.append(indices[n_test:])
    train_idx = np.concatenate(train_parts)
    test_idx = np.concatenate(test_parts)
    return rng.permutation(train_idx), rng.permutation(test_idx)


def make_stratified_folds(y, n_splits=5, seed=RANDOM_SEED):
    """Return validation indices for each stratified fold."""
    rng = np.random.default_rng(seed)
    class_parts = []
    for label in np.unique(y):
        indices = rng.permutation(np.where(y == label)[0])
        class_parts.append(np.array_split(indices, n_splits))
    folds = []
    for fold_number in range(n_splits):
        valid_idx = np.concatenate([parts[fold_number] for parts in class_parts])
        folds.append(rng.permutation(valid_idx))
    return folds


def standardize_fit(X):
    """Calculate scaling values for the six numeric features only."""
    numeric_values = X[:, NUMERIC_INDICES]
    mean = numeric_values.mean(axis=0)
    std = numeric_values.std(axis=0)
    std[std == 0] = 1.0
    return mean, std


def standardize_apply(X, mean, std):
    """Scale numeric columns and leave education and binary columns unchanged."""
    X_result = X.copy()
    X_result[:, NUMERIC_INDICES] = (X_result[:, NUMERIC_INDICES] - mean) / std
    return X_result


def fit_logistic_regression(X, y, learning_rate=0.1, iterations=1000):
    """Logistic regression trained with the course gradient-descent update."""
    X_bias = np.column_stack((np.ones(len(X)), X))
    theta = np.zeros(X_bias.shape[1])
    m = len(y)
    for _ in range(iterations):
        probabilities = sigmoid(X_bias @ theta)
        gradient = (X_bias.T @ (probabilities - y)) / m
        theta = theta - learning_rate * gradient
    return theta


def predict_logistic_regression(X, theta):
    X_bias = np.column_stack((np.ones(len(X)), X))
    return sigmoid(X_bias @ theta)


def fit_neural_network(X, y, hidden_units=5, learning_rate=0.1,
                       iterations=500, seed=RANDOM_SEED):
    """One-hidden-layer sigmoid network trained by batch backpropagation."""
    rng = np.random.default_rng(seed)
    X_bias = np.column_stack((np.ones(len(X)), X))
    y_col = y.reshape(-1, 1)
    input_units = X.shape[1]

    # Bias is included as the first column in each weight matrix.
    theta1 = rng.normal(0.0, 0.10, size=(input_units + 1, hidden_units))
    theta2 = rng.normal(0.0, 0.10, size=(hidden_units + 1, 1))
    m = len(y)

    for _ in range(iterations):
        # Forward propagation
        z2 = X_bias @ theta1
        a2 = sigmoid(z2)
        a2_bias = np.column_stack((np.ones(m), a2))
        z3 = a2_bias @ theta2
        a3 = sigmoid(z3)

        # Backpropagation
        delta3 = a3 - y_col
        delta2 = (delta3 @ theta2[1:, :].T) * a2 * (1.0 - a2)
        grad_theta2 = (a2_bias.T @ delta3) / m
        grad_theta1 = (X_bias.T @ delta2) / m

        # Simultaneous weight update
        theta1 = theta1 - learning_rate * grad_theta1
        theta2 = theta2 - learning_rate * grad_theta2

    return theta1, theta2


def predict_neural_network(X, weights):
    theta1, theta2 = weights
    X_bias = np.column_stack((np.ones(len(X)), X))
    a2 = sigmoid(X_bias @ theta1)
    a2_bias = np.column_stack((np.ones(len(X)), a2))
    return sigmoid(a2_bias @ theta2).ravel()


def fit_kmeans(X, k=2, max_iterations=100, seed=RANDOM_SEED):
    """K-Means: assign to nearest centroid and update each centroid by its mean."""
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(X), size=k, replace=False)
    centroids = X[chosen].copy()
    labels = np.zeros(len(X), dtype=int)

    for _ in range(max_iterations):
        distances = np.sqrt(((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2))
        new_labels = np.argmin(distances, axis=1)
        if np.array_equal(new_labels, labels) and _ > 0:
            break
        labels = new_labels
        new_centroids = centroids.copy()
        for cluster in range(k):
            members = X[labels == cluster]
            if len(members) > 0:
                new_centroids[cluster] = members.mean(axis=0)
            else:
                # Keep the old centroid if a cluster temporarily has no members.
                new_centroids[cluster] = centroids[cluster]
        centroids = new_centroids
    return centroids, labels


def predict_kmeans(X, centroids):
    distances = np.sqrt(((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2))
    return np.argmin(distances, axis=1)


def classification_metrics(y_true, probabilities, threshold=0.5):
    y_pred = (probabilities >= threshold).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "Accuracy": accuracy, "Precision": precision,
        "Recall": recall, "F1": f1
    }


def roc_points_and_auc(y_true, scores):
    order = np.argsort(-scores)
    sorted_scores = scores[order]
    sorted_y = y_true[order]
    positive_total = np.sum(y_true == 1)
    negative_total = np.sum(y_true == 0)
    cumulative_tp = np.cumsum(sorted_y == 1)
    cumulative_fp = np.cumsum(sorted_y == 0)
    last_of_ties = np.r_[np.where(np.diff(sorted_scores) != 0)[0], len(scores) - 1]
    tpr = np.r_[0.0, cumulative_tp[last_of_ties] / positive_total]
    fpr = np.r_[0.0, cumulative_fp[last_of_ties] / negative_total]
    auc_value = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2.0))
    return fpr, tpr, auc_value


def choose_logistic_settings(X, y, folds):
    settings = [(0.05, 500), (0.05, 1000), (0.05, 1500),
                (0.10, 500), (0.10, 1000), (0.10, 1500),
                (0.20, 500), (0.20, 1000), (0.20, 1500),
                (0.30, 500), (0.30, 1000), (0.30, 1500)]
    records = []
    all_indices = np.arange(len(y))
    for learning_rate, iterations in settings:
        fold_scores = []
        for fold_number, valid_idx in enumerate(folds):
            train_idx = np.setdiff1d(all_indices, valid_idx, assume_unique=False)
            mean, std = standardize_fit(X[train_idx])
            X_train = standardize_apply(X[train_idx], mean, std)
            X_valid = standardize_apply(X[valid_idx], mean, std)
            theta = fit_logistic_regression(X_train, y[train_idx], learning_rate, iterations)
            probabilities = predict_logistic_regression(X_valid, theta)
            fold_scores.append(classification_metrics(y[valid_idx], probabilities)["F1"])
        records.append({"learning_rate": learning_rate, "iterations": iterations,
                        "mean_cv_f1": float(np.mean(fold_scores)),
                        "fold_f1": [float(v) for v in fold_scores]})
    best = max(records, key=lambda row: row["mean_cv_f1"])
    return best, records


def choose_neural_network_settings(X, y, folds):
    settings = [(hidden, learning_rate, iterations)
                for hidden in (5, 10)
                for learning_rate in (0.10, 0.20, 0.30)
                for iterations in (500, 1000, 1500)]
    records = []
    all_indices = np.arange(len(y))
    for hidden_units, learning_rate, iterations in settings:
        fold_scores = []
        for fold_number, valid_idx in enumerate(folds):
            train_idx = np.setdiff1d(all_indices, valid_idx, assume_unique=False)
            mean, std = standardize_fit(X[train_idx])
            X_train = standardize_apply(X[train_idx], mean, std)
            X_valid = standardize_apply(X[valid_idx], mean, std)
            weights = fit_neural_network(
                X_train, y[train_idx], hidden_units, learning_rate,
                iterations, seed=RANDOM_SEED + fold_number
            )
            probabilities = predict_neural_network(X_valid, weights)
            fold_scores.append(classification_metrics(y[valid_idx], probabilities)["F1"])
        records.append({"hidden_units": hidden_units, "learning_rate": learning_rate,
                        "iterations": iterations,
                        "mean_cv_f1": float(np.mean(fold_scores)),
                        "fold_f1": [float(v) for v in fold_scores]})
    best = max(records, key=lambda row: row["mean_cv_f1"])
    return best, records


def main():
    df = pd.read_csv(DATA_PATH)
    print("Dataset shape:", df.shape)
    print("Missing values:", int(df.isna().sum().sum()))
    print("Target counts:", df[TARGET].value_counts().sort_index().to_dict())
    print("Negative Experience values:", int((df["Experience"] < 0).sum()))

    X_all = df[FEATURES].to_numpy(dtype=float)
    y_all = df[TARGET].to_numpy(dtype=int)
    train_idx, test_idx = stratified_train_test_indices(y_all)
    X_train_raw, X_test_raw = X_all[train_idx], X_all[test_idx]
    y_train, y_test = y_all[train_idx], y_all[test_idx]
    print("Train shape:", X_train_raw.shape, "Test shape:", X_test_raw.shape)
    print("Train target counts:", pd.Series(y_train).value_counts().sort_index().to_dict())

    # Five-fold cross-validation uses only the training set.
    folds = make_stratified_folds(y_train, n_splits=5, seed=RANDOM_SEED)
    best_logistic, logistic_cv = choose_logistic_settings(X_train_raw, y_train, folds)
    best_nn, nn_cv = choose_neural_network_settings(X_train_raw, y_train, folds)
    print("Best logistic settings:", best_logistic)
    print("Best neural network settings:", best_nn)

    # Fit preprocessing on the full training set only, then evaluate test once.
    mean, std = standardize_fit(X_train_raw)
    X_train = standardize_apply(X_train_raw, mean, std)

    logistic_theta = fit_logistic_regression(
        X_train, y_train, best_logistic["learning_rate"], best_logistic["iterations"]
    )
    nn_weights = fit_neural_network(
        X_train, y_train, best_nn["hidden_units"], best_nn["learning_rate"],
        best_nn["iterations"], seed=RANDOM_SEED
    )

    # Only after model fitting, transform and evaluate the held-out test set.
    X_test = standardize_apply(X_test_raw, mean, std)
    logistic_prob = predict_logistic_regression(X_test, logistic_theta)
    nn_prob = predict_neural_network(X_test, nn_weights)

    baseline_prob = np.zeros(len(y_test), dtype=float)
    model_probabilities = {
        "Majority baseline": baseline_prob,
        "Logistic Regression": logistic_prob,
        "Neural Network": nn_prob
    }
    print("Test target counts (final evaluation):", pd.Series(y_test).value_counts().sort_index().to_dict())
    results = {}
    roc_data = {}
    for model_name, probabilities in model_probabilities.items():
        metrics = classification_metrics(y_test, probabilities)
        fpr, tpr, auc_value = roc_points_and_auc(y_test, probabilities)
        metrics["AUC"] = auc_value
        results[model_name] = metrics
        roc_data[model_name] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": auc_value}

    # K-Means is fitted without using the target labels.
    centroids, train_clusters = fit_kmeans(X_train, k=2, seed=RANDOM_SEED)
    test_clusters = predict_kmeans(X_test, centroids)
    cluster_results = []
    for cluster_id in range(2):
        mask = test_clusters == cluster_id
        cluster_results.append({
            "cluster": int(cluster_id),
            "test_customers": int(mask.sum()),
            "accepted": int(y_test[mask].sum()),
            "acceptance_rate": float(y_test[mask].mean()) if mask.sum() else 0.0
        })

    # Save result tables for the report and reproducibility.
    result_frame = pd.DataFrame(results).T
    result_frame.to_csv(os.path.join(OUTPUT_DIR, "test_results.csv"), index_label="Model")
    pd.DataFrame(logistic_cv).to_csv(os.path.join(OUTPUT_DIR, "logistic_cv_results.csv"), index=False)
    pd.DataFrame(nn_cv).to_csv(os.path.join(OUTPUT_DIR, "neural_network_cv_results.csv"), index=False)

    output = {
        "random_seed": RANDOM_SEED,
        "train_size": int(len(train_idx)),
        "test_size": int(len(test_idx)),
        "features": FEATURES,
        "numeric_features_scaled": NUMERIC_FEATURES,
        "features_left_unscaled": [name for name in FEATURES if name not in NUMERIC_FEATURES],
        "logistic_best_settings": best_logistic,
        "neural_network_best_settings": best_nn,
        "test_metrics": results,
        "roc": roc_data,
        "kmeans": {"k": 2, "test_clusters": cluster_results}
    }
    with open(os.path.join(OUTPUT_DIR, "results.json"), "w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    # Plot 1: class balance in the original dataset.
    counts = df[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.bar(["Declined (0)", "Accepted (1)"], [counts.get(0, 0), counts.get(1, 0)])
    ax.set_ylabel("Number of customers")
    ax.set_title("Personal loan campaign responses")
    for i, value in enumerate([counts.get(0, 0), counts.get(1, 0)]):
        ax.text(i, value + 35, f"{value:,}", ha="center")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "figure1_class_balance.png"), dpi=180)
    plt.close(fig)

    # Plot 2: annual income by campaign response.
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    income_declined = df.loc[df[TARGET] == 0, "Income"].to_numpy()
    income_accepted = df.loc[df[TARGET] == 1, "Income"].to_numpy()
    ax.boxplot([income_declined, income_accepted], tick_labels=["Declined", "Accepted"], showfliers=True)
    ax.set_ylabel("Annual income (thousands of US dollars)")
    ax.set_title("Annual income by campaign response")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "figure2_income_by_target.png"), dpi=180)
    plt.close(fig)

    # Plot 3: ROC curves.
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    for model_name, data in roc_data.items():
        ax.plot(data["fpr"], data["tpr"], label=f"{model_name} (AUC={data['auc']:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", label="Random classifier")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC curves on the held-out test set")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "figure3_roc_curves.png"), dpi=180)
    plt.close(fig)

    # Plot 4: acceptance rate in each K-Means test cluster.
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    labels = [f"Cluster {row['cluster']}\n(n={row['test_customers']})" for row in cluster_results]
    rates = [row["acceptance_rate"] * 100 for row in cluster_results]
    ax.bar(labels, rates)
    ax.set_ylabel("Acceptance rate (%)")
    ax.set_title("Acceptance rates by K-Means cluster (test set)")
    for i, value in enumerate(rates):
        ax.text(i, value + 0.3, f"{value:.1f}%", ha="center")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "figure4_cluster_acceptance.png"), dpi=180)
    plt.close(fig)

    print("\nTEST RESULTS")
    print(result_frame.round(4).to_string())
    print("\nK-MEANS TEST CLUSTERS")
    print(pd.DataFrame(cluster_results).to_string(index=False))
    print("\nSaved outputs to", OUTPUT_DIR)


if __name__ == "__main__":
    main()
