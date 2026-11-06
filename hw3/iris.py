from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

HERE = Path(__file__).resolve().parent
SPECIES = ("Iris-setosa", "Iris-versicolor", "Iris-virginica")


def load_iris() -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Read Iris, split each species 40/10, and scale using the training set."""
    rows = np.loadtxt(HERE / "iris.data", delimiter=",", dtype=str)
    X = rows[:, :4].astype(float)
    y = np.array([SPECIES.index(name) for name in rows[:, 4]])
    rng = np.random.default_rng(42)
    train_indices = []
    test_indices = []

    for label in range(len(SPECIES)):
        indices = rng.permutation(np.flatnonzero(y == label))
        train_indices.extend(indices[:40])
        test_indices.extend(indices[40:])

    X_train, X_test = X[train_indices], X[test_indices]
    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    X_train, X_test = (X_train - mean) / std, (X_test - mean) / std

    # A column of ones lets the model learn a bias for each class.
    X_train = np.column_stack((X_train, np.ones(len(X_train))))
    X_test = np.column_stack((X_test, np.ones(len(X_test))))
    return X_train, y[train_indices], X_test, y[test_indices]


def softmax(X: NDArray, weights: NDArray) -> tuple[NDArray, NDArray]:
    """Return class probabilities and their logs for each sample."""
    scores = X @ weights
    # Subtract the largest score in each row before exponentiating.
    scores -= scores.max(axis=1, keepdims=True)
    log_probs = scores - np.log(np.exp(scores).sum(axis=1, keepdims=True))
    return np.exp(log_probs), log_probs


def train(X: NDArray, y: NDArray, learning_rate: float, batch_size: int,
          epochs: int, initial_weights: NDArray | None = None) -> tuple[NDArray, list[float]]:
    """Fit softmax regression with gradient descent.

    Args:
        X: Training features with a column of ones for the bias.
        y: Integer species labels.
        learning_rate: Step size for each weight update.
        batch_size: Number of examples per update.
        epochs: Number of passes through the training set.
        initial_weights: Starting weights for the warm-start experiment.

    Returns:
        Final weights and the full training loss after each epoch.
    """
    weights = np.zeros((X.shape[1], len(SPECIES)))
    if initial_weights is not None:
        weights = initial_weights.copy()
    rng = np.random.default_rng(123)
    history = []

    for _ in range(epochs):
        order = rng.permutation(len(y))
        for start in range(0, len(y), batch_size):
            batch = order[start:start + batch_size]
            X_batch, y_batch = X[batch], y[batch]
            probs, _ = softmax(X_batch, weights)

            # Subtract 1 in the true class column to get P - Y.
            probs[np.arange(len(batch)), y_batch] -= 1
            gradient = X_batch.T @ probs / len(batch)
            weights -= learning_rate * gradient

        # Measure every run on the same full training set after each pass.
        _, log_probs = softmax(X, weights)
        history.append(float(-log_probs[np.arange(len(y)), y].mean()))

    return weights, history


def compare(epochs: int = 100) -> None:
    """Run all batch sizes and rates, print the results, and save loss curves."""
    X_train, y_train, X_test, y_test = load_iris()
    batch_sizes = (1, 8, 32, len(y_train))
    rates = (0.001, 0.03, 0.30, 3.00, 10.00)
    loss_target = 0.25
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    print(f"Batch | Rate  | Final loss | First epoch <= {loss_target} (updates) | Test accuracy")

    for batch_size, axis in zip(batch_sizes, axes.flat):
        updates_per_epoch = (len(y_train) + batch_size - 1) // batch_size
        for rate in rates:
            weights, history = train(X_train, y_train, rate, batch_size, epochs)
            predictions = (X_test @ weights).argmax(axis=1)
            accuracy = 100 * (predictions == y_test).mean()
            reached = "--"
            for epoch, loss in enumerate(history, 1):
                if loss <= loss_target:
                    reached = f"{epoch} ({epoch * updates_per_epoch})"
                    break
            print(f"{batch_size:5} | {rate:6.3f} | {history[-1]:10.4f} | "
                  f"{reached:29} | {accuracy:6.2f}%")
            axis.plot(range(1, epochs + 1), history, label=str(rate))

        axis.axhline(loss_target, color="gray", linestyle="--", linewidth=1)
        axis.set_title(f"Batch size {batch_size}")
        axis.set_yscale("log")
        axis.grid(alpha=0.2)

    axes[0, 0].legend(title="Learning rate")
    figure.supxlabel("Epoch (one pass through the training set)")
    figure.supylabel("Training cross-entropy")
    figure.tight_layout()
    path = HERE / "figures" / "iris_convergence.png"
    path.parent.mkdir(exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def compare_warm_start() -> None:
    """Start full-batch runs from the same already trained weights."""
    X_train, y_train, _, _ = load_iris()
    batch_size = len(y_train)

    # Fit a low-loss starting point using only the training flowers.
    start, warmup = train(X_train, y_train, 1.0, batch_size, epochs=5000)
    print(f"\nFull-batch warm start | starting loss {warmup[-1]:.5f}")
    print("Rate | Peak loss (step) | Loss at step 50")
    figure, (overview, zoom) = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True)
    colors = ("#0072b2", "#008460", "#8c4e9a", "#c64600")

    for rate, color in zip((3.0, 10.0, 30.0, 60.0), colors):
        _, history = train(X_train, y_train, rate, batch_size, epochs=50,
                           initial_weights=start)
        peak_step = int(np.argmax(history)) + 1
        print(f"{rate:4.1f} | {history[peak_step - 1]:9.5f} ({peak_step:2}) | "
              f"{history[-1]:.5f}")
        losses = [warmup[-1]] + history
        overview.plot(range(51), losses, color=color, label=str(rate), linewidth=2)
        if rate < 60:
            zoom.plot(range(51), losses, color=color, linewidth=2)

    overview.set_title("All learning rates (log scale)")
    overview.set_yscale("log")
    zoom.set_title("Near the starting loss (rates 3, 10, 30)")
    zoom.set_ylim(0.0495, 0.051)
    for axis in (overview, zoom):
        axis.axhline(warmup[-1], color="gray", linestyle="--", linewidth=1,
                     label="Starting loss")
        axis.set_xlim(0, 50)
        axis.set_xlabel("Updates after warm start")
        axis.grid(alpha=0.2)
    overview.set_ylabel("Training cross-entropy")
    handles, labels = overview.get_legend_handles_labels()
    figure.legend(handles, labels, title="Learning rate", ncol=5, loc="upper center")
    figure.tight_layout(rect=(0, 0, 1, 0.84))
    path = HERE / "figures" / "iris_warm_start.png"
    path.parent.mkdir(exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    compare(epochs=100)
    compare_warm_start()
