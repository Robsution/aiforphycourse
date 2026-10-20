from pathlib import Path
import sys
from _collections_abc import Sequence
import numpy as np
from numpy.typing import NDArray

# to use dataset script from last time
sys.path.append(str(Path(__file__).resolve().parent.parent))

import hw1.dataset as dataset


def svd(X: np.ndarray, k_values: Sequence[int] = (10, 50, 100),
        verbose: bool = True) -> tuple[dict[int, NDArray[np.float64]], dict[int, float], NDArray[np.float64]]:
    """Performs Singular Value Decomposition on CIFAR-10 image matrix and reconstructs images using top-k singular values.

    Args:
        X (np.ndarray): flattened input image matrix of shape (N, 3072)
        k_values (Sequence[int], optional): numbers of largest singular values to retain. Defaults to (10, 50, 100).
        verbose (bool, optional): whether the function prints reconstruction metrics for each k. Defaults to True.

    Returns:
        tuple[dict[int, NDArray[np.float64]], dict[int, float], NDArray[np.float64]]: tuple containing:
            - dictionary mapping each k to its reconstructed image matrix of shape (N, 3072)
            - dictionary mapping each k to its Mean Squared Error (MSE)
            - 1D array of all singular values
    """
    if len(k_values) == 0:
        raise RuntimeError("Must provide at least one k value for SVD reconstruction")

    # convert uint8 pixel values to float64 for numerical stability
    X_float = X.astype(np.float64)

    # compute reduced SVD once: X = U @ diag(S) @ Vt
    # U: (N, D), S: (D,), Vt: (D, D) where D = min(N, 3072)
    if verbose:
        print(f"Computing SVD on matrix of shape {X_float.shape}...")
    U, S, Vt = np.linalg.svd(X_float, full_matrices=False)

    reconstructions: dict[int, NDArray[np.float64]] = {}
    mse_scores: dict[int, float] = {}
    total_variance = np.sum(S ** 2)

    # reconstruct dataset for each k and measure quality
    for k in k_values:
        if k <= 0 or k > S.shape[0]:
            raise ValueError(f"k={k} is out of bounds for rank {S.shape[0]}")

        # retain only the top k singular values and vectors
        X_recon = (U[:, :k] * S[:k]) @ Vt[:k, :]

        # clip reconstructed pixels to valid [0, 255] image range
        X_recon_clipped = np.clip(X_recon, 0.0, 255.0)
        reconstructions[k] = X_recon_clipped

        # calculate Mean Squared Error and explained energy
        mse = float(np.mean((X_float - X_recon_clipped) ** 2))
        explained_var = float(np.sum(S[:k] ** 2) / total_variance)
        mse_scores[k] = mse

        if verbose:
            print(f"k: {k:4d} \t MSE: {mse:8.2f} \t Variance Retained: {explained_var:.4f}")

    if verbose:
        best_k = min(mse_scores, key=mse_scores.get)
        print(f"SVD Complete. Lowest MSE achieved at k={best_k}: {mse_scores[best_k]:.2f}")

    return reconstructions, mse_scores, S


def svd_ez(k_values: Sequence[int] = (10, 50, 100), n_samples: int | None = 10000,
           verbose: bool = True) -> tuple[NDArray[np.float64], dict[int, NDArray[np.float64]], dict[int, float], NDArray[np.float64]]:
    """Loads CIFAR-10 data and runs SVD reconstruction.

    Args:
        k_values (Sequence[int], optional): numbers of singular values to retain. Defaults to (10, 50, 100).
        n_samples (int | None, optional): number of images to decompose (10000 keeps RAM and runtime low;
        pass None to use all training images). Defaults to 10000.
        verbose (bool, optional): whether to print progress. Defaults to True.

    Returns:
        tuple[NDArray[np.float64], dict[int, NDArray[np.float64]], dict[int, float], NDArray[np.float64]]:
            original X subset, reconstructions dict, MSE dict, and singular values array
    """
    train, _ = dataset.unpickle_ez()
    X_train = train[b'data']

    if n_samples is not None:
        X_train = X_train[:n_samples]

    reconstructions, mse_scores, S = svd(X_train, k_values, verbose)
    return X_train, reconstructions, mse_scores, S


if __name__ == '__main__':
    k_list = [10, 50, 100]
    _, _, mses, _ = svd_ez(k_values=k_list)
    best_k = min(mses, key=mses.get)
    print(f"Best reconstruction MSE achieved at k={best_k}: {mses[best_k]:.4f}")