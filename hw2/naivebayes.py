from pathlib import Path
import sys
import numpy as np

# to use dataset script from last time
sys.path.append(str(Path(__file__).resolve().parent.parent))

import hw1.dataset as dataset


def mle_estimation(X_curr, eps: float = 1e-3):
    avg = np.mean(X_curr, axis=0)
    # Add eps (variance smoothing) so constant background pixels don't have 0 variance
    variance = np.var(X_curr, axis=0) + eps
    return avg, variance


def log_gaussian_nb(X, avgs, variances):
    """
    Computes log P(X | y=k) for all samples and classes simultaneously.
    X:         shape (N, D)
    avgs:      shape (K, D)
    variances: shape (K, D)
    Returns:   shape (N, K)
    """
    # Broadcast (N, 1, D) against (1, K, D) -> (N, K, D), then sum over features D
    X_expanded = X[:, None, :]          # (N, 1, D)
    avgs_expanded = avgs[None, :, :]    # (1, K, D)
    vars_expanded = variances[None, :, :]  # (1, K, D)

    log_prob_per_pixel = -0.5 * (
        np.log(2 * np.pi * vars_expanded)
        + ((X_expanded - avgs_expanded) ** 2) / vars_expanded
    )
    return np.sum(log_prob_per_pixel, axis=-1)  # (N, K)


def naive_bayes(verbose: bool = True):
    (X_train, y_train), (X_val, y_val) = dataset.load_mnist_ez()

    num_classes = 10
    D = X_train.shape[1]

    priors = np.zeros(num_classes)
    avgs = np.zeros((num_classes, D))
    variances = np.zeros((num_classes, D))

    for i in range(num_classes):
        priors[i] = np.mean(y_train == i)
        X_curr = X_train[y_train == i]
        avgs[i], variances[i] = mle_estimation(X_curr)

    # Log-posterior: log P(x | y=k) + log P(y=k)
    log_likelihoods = log_gaussian_nb(X_val, avgs, variances)  # (N, 10)
    log_posteriors = log_likelihoods + np.log(priors)          # (N, 10)

    preds = np.argmax(log_posteriors, axis=1)
    acc = np.mean(preds == y_val)

    if verbose:
        print(f"Validation Accuracy: {acc:.4f}")

    return (avgs, variances, priors), acc


if __name__ == '__main__':
    params, acc = naive_bayes()
    print(f"Best accuracy achieved: {acc:.4f}")