import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "cifar-10-python"
CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")


def load_split(split: str, data_dir: Path = DATA_DIR) -> TensorDataset:
    """Load the train or test batches used in hw2 as image and label tensors."""
    if split == "train":
        filenames = [f"data_batch_{i}" for i in range(1, 6)]
    elif split == "test":
        filenames = ["test_batch"]
    else:
        raise ValueError(f"Unknown CIFAR-10 split: {split}")

    batches = []
    for filename in filenames:
        # Read only trusted CIFAR-10 batch files because they use pickle.
        with (data_dir / filename).open("rb") as file:
            batches.append(pickle.load(file, encoding="bytes"))

    # Each flat row stores the red, green, and blue channels in that order.
    pixels = np.concatenate([batch[b"data"] for batch in batches])
    images = torch.from_numpy(pixels).reshape(-1, 3, 32, 32).float()
    images.div_(127.5).sub_(1.0)  # Scale [0, 255] to [-1, 1].
    labels = torch.tensor(np.concatenate([batch[b"labels"] for batch in batches]))
    return TensorDataset(images, labels.long())
