from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cnn import make_model
from dataset import CLASSES, DATA_DIR, load_split
from training import BATCH_SIZE, WEIGHTS


@torch.inference_mode()
def evaluate(data_dir: Path = DATA_DIR) -> None:
    """Print overall and per-class accuracy for the saved CNN."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    model = make_model().to(device, memory_format=torch.channels_last)
    model.load_state_dict(torch.load(WEIGHTS, map_location=device, weights_only=True))
    model.eval()

    test_data = load_split("test", data_dir)
    batches = DataLoader(test_data, batch_size=BATCH_SIZE)
    correct = [0] * len(CLASSES)
    totals = [0] * len(CLASSES)

    for images, labels in batches:
        images = images.to(device, memory_format=torch.channels_last)
        predictions = model(images).argmax(dim=1).cpu()
        for label, prediction in zip(labels.tolist(), predictions.tolist()):
            totals[label] += 1
            if prediction == label:
                correct[label] += 1

    print(f"Test accuracy: {100 * sum(correct) / sum(totals):.2f}% "
          f"({sum(correct):,}/{sum(totals):,})")
    for name, hits, total in zip(CLASSES, correct, totals):
        print(f"{name:>10}: {100 * hits / total:5.1f}% ({hits}/{total})")


if __name__ == "__main__":
    if not WEIGHTS.exists():
        raise SystemExit("Run training.py first to create cnn_weights.pt.")
    evaluate()
