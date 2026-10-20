from pathlib import Path
import sys
from _collections_abc import Sequence
import matplotlib.pyplot as plt
import numpy as np

# to use dataset script from last time
sys.path.append(str(Path(__file__).resolve().parent / "figures"))

import hw1.dataset as dataset
from svd import svd_ez
from naivebayes import naive_bayes, log_gaussian_nb, mle_estimation


def _to_mnist_img(flat_vec: np.ndarray) -> np.ndarray:
    """Reshapes a flat MNIST vector into (28, 28), stripping a bias column if present."""
    if flat_vec.shape[-1] == 785:
        flat_vec = flat_vec[..., 1:] if np.all(flat_vec[..., 0] == 1) else flat_vec[..., :784]
    return flat_vec.reshape(28, 28)


def plot_nb_distributions(avgs: np.ndarray, variances: np.ndarray,
                          save_path: str | Path = "nb_distributions.png") -> None:
    """Plots the learned Gaussian mean and variance templates for each MNIST digit class."""
    num_classes = avgs.shape[0]
    fig, axes = plt.subplots(2, num_classes, figsize=(1.8 * num_classes, 3.8))

    for k in range(num_classes):
        # Row 0: Learned Mean (mu_k)
        ax_mean = axes[0, k]
        ax_mean.imshow(_to_mnist_img(avgs[k]), cmap="gray")
        ax_mean.set_title(f"Class {k}", fontsize=10, fontweight="bold")
        ax_mean.axis("off")

        # Row 1: Learned Variance (sigma^2_k)
        ax_var = axes[1, k]
        ax_var.imshow(_to_mnist_img(variances[k]), cmap="magma")
        ax_var.axis("off")

    axes[0, 0].text(-0.2, 0.5, "Mean ($\mu_k$)", transform=axes[0, 0].transAxes,
                    fontsize=11, fontweight="bold", va="center", ha="right", rotation=90)
    axes[1, 0].text(-0.2, 0.5, "Variance ($\sigma_k^2$)", transform=axes[1, 0].transAxes,
                    fontsize=11, fontweight="bold", va="center", ha="right", rotation=90)

    plt.suptitle("Gaussian Naive Bayes Learned Class Parameters", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved learned distribution templates to {save_path}")


def plot_nb_confusion_matrix(X_val: np.ndarray, y_val: np.ndarray,
                             params: tuple[np.ndarray, np.ndarray, np.ndarray],
                             save_path: str | Path = "nb_confusion_matrix.png") -> None:
    """Computes validation predictions and plots a 10x10 confusion matrix."""
    avgs, variances, priors = params
    num_classes = avgs.shape[0]

    log_posteriors = log_gaussian_nb(X_val, avgs, variances) + np.log(priors)
    preds = np.argmax(log_posteriors, axis=1)

    # build confusion matrix: rows = true label, cols = predicted label
    cm = np.zeros((num_classes, num_classes), dtype=int)
    np.add.at(cm, (y_val.astype(int), preds.astype(int)), 1)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # annotate cells with counts
    thresh = cm.max() / 2.0
    for i in range(num_classes):
        for j in range(num_classes):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color=color, fontsize=8)

    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xlabel("Predicted Digit", fontsize=11)
    ax.set_ylabel("True Digit", fontsize=11)
    acc = np.trace(cm) / np.sum(cm)
    ax.set_title(f"Naive Bayes Confusion Matrix (Val Acc: {acc:.4f})", fontsize=12)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved confusion matrix to {save_path}")


def flat_to_rgb(flat_images: np.ndarray) -> np.ndarray:
    """Reshapes (N, 3072) CIFAR-10 rows into (N, 32, 32, 3) uint8 RGB images."""
    return np.clip(flat_images, 0, 255).astype(np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)


def plot_reconstructions(X_orig: np.ndarray, reconstructions: dict[int, np.ndarray],
                         sample_indices: Sequence[int] = (0, 1, 2, 3, 4),
                         save_path: str | Path = "svd_reconstructions.png") -> None:
    """Plots original CIFAR-10 images alongside reconstructions for varying k."""
    k_values = sorted(reconstructions.keys())
    n_rows = len(sample_indices)
    n_cols = len(k_values) + 1  # +1 for the original image column

    orig_rgb = flat_to_rgb(X_orig[list(sample_indices)])

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.2 * n_cols, 2.2 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    for row_idx, img_idx in enumerate(sample_indices):
        # plot original image in column 0
        ax_orig = axes[row_idx, 0]
        ax_orig.imshow(orig_rgb[row_idx])
        ax_orig.axis("off")
        if row_idx == 0:
            ax_orig.set_title("Original\n(3072 dims)", fontsize=10, fontweight="bold")

        # plot reconstructed images for each k
        for col_idx, k in enumerate(k_values, start=1):
            ax = axes[row_idx, col_idx]
            recon_rgb = flat_to_rgb(reconstructions[k][img_idx : img_idx + 1])[0]
            ax.imshow(recon_rgb)
            ax.axis("off")
            if row_idx == 0:
                ax.set_title(f"k = {k}", fontsize=10)

    plt.suptitle("CIFAR-10 Image Reconstruction Across Singular Value Truncation (k)", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved reconstruction comparison grid to {save_path}")


def plot_metrics(mse_scores: dict[int, float], singular_values: np.ndarray,
                 save_path: str | Path = "svd_metrics.png") -> None:
    """Plots Reconstruction MSE vs. k and Cumulative Explained Variance across all singular values."""
    k_values = sorted(mse_scores.keys())
    mses = [mse_scores[k] for k in k_values]

    # cumulative variance explained by top k singular values
    energy = singular_values ** 2
    cum_variance = np.cumsum(energy) / np.sum(energy)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    # Panel 1: MSE vs k
    ax1.plot(k_values, mses, marker="o", linewidth=2)
    ax1.set_title("Reconstruction Error (MSE) vs. k")
    ax1.set_xlabel("Number of Retained Singular Values (k)")
    ax1.set_ylabel("Mean Squared Error (MSE)")
    ax1.grid(True, linestyle="--", alpha=0.6)

    # Panel 2: Cumulative Variance Retained
    ax2.plot(range(1, len(cum_variance) + 1), cum_variance, linewidth=2, color="tab:orange")
    for k in k_values:
        ax2.scatter(k, cum_variance[k - 1], color="red", zorder=5)
        ax2.annotate(f"k={k}\n({cum_variance[k - 1]*100:.1f}%)",
                     (k, cum_variance[k - 1]),
                     textcoords="offset points", xytext=(5, -18), fontsize=8)
    ax2.set_title("Cumulative Variance Retained vs. k")
    ax2.set_xlabel("Number of Singular Values (k)")
    ax2.set_ylabel("Fraction of Total Variance Explained")
    min_variance = float(np.min(cum_variance))
    max_variance = float(np.max(cum_variance))
    padding = max(0.05 * (max_variance - min_variance), 1e-4)
    ax2.set_ylim(max(0.0, min_variance - padding), max_variance + padding)
    ax2.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved quantitative SVD plots to {save_path}")


if __name__ == '__main__':
    k_list = [5, 10, 25, 50, 100, 250, 500]
    sample_ids = [0, 7, 15, 23, 42]

    X_orig, reconstructions, mse_scores, S = svd_ez(k_values=k_list, n_samples=10000, verbose=True)

    plot_reconstructions(X_orig, reconstructions, sample_indices=sample_ids)
    plot_metrics(mse_scores, S)
    
    # --- Naive Bayes Visualizations ---
    (X_train, y_train), (X_val, y_val) = dataset.load_mnist_ez()
    params, acc = naive_bayes(verbose=True)
    avgs, variances, priors = params

    plot_nb_distributions(avgs, variances)
    plot_nb_confusion_matrix(X_val, y_val, params)