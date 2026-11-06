from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import DATA_DIR, HERE, load_split

AE_WEIGHTS = HERE / "autoencoder_weights.pt"
NOISE_LEVELS = (0.05, 0.10, 0.20, 0.30, 0.40)
MAX_TRAIN_SIGMA = 0.40


class Autoencoder(nn.Module):
    """Shrink an RGB image to a small feature map and decode it back to RGB."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1),  # 24 x 16 x 16
            nn.ReLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1),  # 32 x 8 x 8
            nn.ReLU(),
            nn.Conv2d(32, 16, 3, padding=1),  # 16 x 8 x 8 bottleneck
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(16, 32, 3, padding=1),  # 32 x 8 x 8
            nn.ReLU(),
            nn.ConvTranspose2d(32, 24, 4, stride=2, padding=1),  # 24 x 16 x 16
            nn.ReLU(),
            nn.ConvTranspose2d(24, 12, 4, stride=2, padding=1),  # 12 x 32 x 32
            nn.ReLU(),
            nn.Conv2d(12, 3, 3, padding=1),  # 3 x 32 x 32
            nn.Sigmoid(),  # Return pixel values in [0, 1].
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Encode the noisy images and return the reconstructed images."""
        features = self.encoder(images)
        return self.decoder(features)


def add_noise(clean: torch.Tensor, sigma: float | torch.Tensor,
              noise: torch.Tensor | None = None) -> torch.Tensor:
    """Add Gaussian noise and clip the pixels to [0, 1].

    Args:
        clean: Batch of clean images with pixels in [0, 1].
        sigma: One strength for the whole batch, or an (N, 1, 1, 1) tensor.
        noise: Standard normal samples to reuse when comparing strengths.
    """
    if noise is None:
        noise = torch.randn_like(clean)
    return (clean + sigma * noise).clamp(0, 1)


def train_autoencoder(epochs: int = 8, data_dir: Path = DATA_DIR) -> None:
    """Fit one model to noisy inputs paired with their original clean images."""
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    train_data = load_split("train", data_dir)
    batches = DataLoader(train_data, batch_size=128, shuffle=True)
    model = Autoencoder().to(device, memory_format=torch.channels_last)
    loss_function = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    model.train()

    for epoch in range(1, epochs + 1):
        loss_sum = 0.0
        for images, _ in batches:
            # Change the dataset's [-1, 1] pixels back to [0, 1].
            clean = (images.to(device, memory_format=torch.channels_last) + 1) / 2

            # Give each image its own noise strength, freshly drawn each epoch.
            sigma = torch.rand(len(clean), 1, 1, 1, device=device) * MAX_TRAIN_SIGMA
            noisy = add_noise(clean, sigma)

            optimizer.zero_grad()
            restored = model(noisy)
            loss = loss_function(restored, clean)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(clean)

        print(f"Epoch {epoch}/{epochs} | MSE {loss_sum / len(train_data):.5f}",
              flush=True)

    torch.save(model.state_dict(), AE_WEIGHTS)


if __name__ == "__main__":
    train_autoencoder()
