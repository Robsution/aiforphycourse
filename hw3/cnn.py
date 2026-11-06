from torch import nn


def make_model() -> nn.Sequential:
    """Build the CNN for 32 x 32 RGB images."""
    return nn.Sequential(
        # Padding keeps the image size. Pooling halves it.
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),  # 16 x 16 x 16 (channels, height, width)

        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),  # 32 x 8 x 8

        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),  # 64 x 4 x 4

        # Combine the learned features to produce one score per class.
        nn.Flatten(),
        nn.Linear(64 * 4 * 4, 64),
        nn.ReLU(),
        nn.Linear(64, 10),
    )
