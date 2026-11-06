from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from cnn import make_model
from dataset import DATA_DIR, HERE, load_split

WEIGHTS = HERE / "cnn_weights.pt"
BATCH_SIZE = 128


def train(epochs: int, data_dir: Path = DATA_DIR) -> None:
    """Train the CNN and save its final weights.

    Args:
        epochs: Number of passes through the training set.
        data_dir: Folder containing the CIFAR-10 Python batches.
    """
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    train_data = load_split("train", data_dir)
    batches = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    model = make_model().to(device, memory_format=torch.channels_last)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    print(f"Training on {len(train_data):,} images using {device}.", flush=True)

    model.train()
    for epoch in range(1, epochs + 1):
        loss_sum = 0.0
        correct = 0
        for images, labels in batches:
            images = images.to(device, memory_format=torch.channels_last)
            labels = labels.to(device)

            optimizer.zero_grad()
            scores = model(images)
            loss = loss_function(scores, labels)
            loss.backward()
            optimizer.step()

            # Weight each batch loss by its size so the last batch counts fairly.
            loss_sum += loss.item() * len(labels)
            correct += (scores.argmax(dim=1) == labels).sum().item()

        total = len(train_data)
        print(f"Epoch {epoch}/{epochs} | loss {loss_sum / total:.4f} | "
              f"training accuracy {100 * correct / total:.2f}%", flush=True)

    torch.save(model.state_dict(), WEIGHTS)
    print(f"Saved weights to {WEIGHTS}", flush=True)


if __name__ == "__main__":
    train(epochs=6)
