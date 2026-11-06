from math import log10
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from autoencoder import AE_WEIGHTS, NOISE_LEVELS, Autoencoder, add_noise
from cnn import make_model
from dataset import DATA_DIR, HERE, load_split
from training import WEIGHTS


def plot_reconstructions(rows: list[tuple[str, torch.Tensor]]) -> None:
    """Save the same six test images before and after denoising."""
    figure, axes = plt.subplots(len(rows), 6, figsize=(8, len(rows) * 1.15))
    for (label, images), row_axes in zip(rows, axes):
        for image, axis in zip(images, row_axes):
            axis.imshow(image.permute(1, 2, 0).numpy())
            axis.axis("off")
        row_axes[0].text(-0.10, 0.5, label, transform=row_axes[0].transAxes,
                         ha="right", va="center", fontsize=9)
    figure.subplots_adjust(left=0.23, right=0.98, bottom=0.03, top=0.98,
                           wspace=0.07, hspace=0.12)
    path = HERE / "figures" / "denoising_examples.png"
    path.parent.mkdir(exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


@torch.inference_mode()
def evaluate_denoising(data_dir: Path = DATA_DIR) -> None:
    """Measure pixel error, PSNR, and CNN accuracy at each noise strength."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    autoencoder = Autoencoder().to(device, memory_format=torch.channels_last)
    autoencoder.load_state_dict(torch.load(AE_WEIGHTS, map_location=device, weights_only=True))
    autoencoder.eval()
    classifier = make_model().to(device, memory_format=torch.channels_last)
    classifier.load_state_dict(torch.load(WEIGHTS, map_location=device, weights_only=True))
    classifier.eval()

    test_data = load_split("test", data_dir)
    batches = DataLoader(test_data, batch_size=128)
    generator = torch.Generator(device=device).manual_seed(123)
    noisy_error = [0.0] * len(NOISE_LEVELS)
    restored_error = [0.0] * len(NOISE_LEVELS)
    noisy_correct = [0] * len(NOISE_LEVELS)
    restored_correct = [0] * len(NOISE_LEVELS)
    clean_correct = 0
    rows = []

    for batch, (images, labels) in enumerate(batches):
        images = images.to(device, memory_format=torch.channels_last)
        labels = labels.to(device)
        clean = (images + 1) / 2
        clean_correct += (classifier(images).argmax(1) == labels).sum().item()
        if batch == 0:
            rows.append(("Clean", clean[:6].cpu()))

        # Reuse the same random draws across strengths for a fair comparison.
        noise = torch.randn(clean.shape, generator=generator, device=device)
        for index, sigma in enumerate(NOISE_LEVELS):
            noisy = add_noise(clean, sigma, noise)
            restored = autoencoder(noisy)
            noisy_error[index] += (noisy - clean).square().sum().item()
            restored_error[index] += (restored - clean).square().sum().item()

            # The CNN was trained on [-1, 1] pixels.
            noisy_predictions = classifier(2 * noisy - 1).argmax(1)
            restored_predictions = classifier(2 * restored - 1).argmax(1)
            noisy_correct[index] += (noisy_predictions == labels).sum().item()
            restored_correct[index] += (restored_predictions == labels).sum().item()

            if batch == 0 and sigma in (0.10, 0.20, 0.40):
                rows.append((f"Noisy ({sigma:.2f})", noisy[:6].cpu()))
                rows.append((f"Restored ({sigma:.2f})", restored[:6].cpu()))

    count = len(test_data)
    pixels = count * 3 * 32 * 32
    print(f"Clean CNN accuracy: {100 * clean_correct / count:.2f}%")
    print("Sigma | Noisy MSE | Restored MSE | Noisy dB | Restored dB | Noisy acc | Restored acc")
    for index, sigma in enumerate(NOISE_LEVELS):
        mse_in = noisy_error[index] / pixels
        mse_out = restored_error[index] / pixels
        print(f"{sigma:.2f}  | {mse_in:.5f} | {mse_out:.5f} | "
              f"{-10 * log10(mse_in):.2f} | {-10 * log10(mse_out):.2f} | "
              f"{100 * noisy_correct[index] / count:.2f}% | "
              f"{100 * restored_correct[index] / count:.2f}%")

    plot_reconstructions(rows)


if __name__ == "__main__":
    evaluate_denoising()
